"""R40 archive and kernel adapters for an isolated R39 serving runtime."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

from . import archive
from .prepare_w16 import (
    MASK_SHA, REPO, REVISION, ROUTER_SHA, SHAPES, TOTAL_EXPERTS, TRUNK,
    assert_hash, validate_permutation,
)


FROZEN_W16 = Path(__file__).resolve().parent / "results" / "w16-inputs-preflight.json"
R40_SUFFIXES = ("_qtip_hyb_r40.json", "_qtip_hyb_r40.slab")


def has_mixed_archive(directory):
    path = Path(directory)
    if not path.is_dir():
        return False
    names = [item.name for item in path.iterdir()]
    if any(name.endswith(R40_SUFFIXES) for name in names):
        return True
    if any(name.endswith("_qtip_hyb.pt") for name in names):
        return False
    manifest = path / "fold_manifest.json"
    try:
        return json.loads(manifest.read_text(encoding="utf-8-sig"))["format"] == archive.FORMAT
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


@dataclass(frozen=True)
class Candidate:
    directory: Path
    row_bytes: int
    promoted: dict[str, int]
    headers: dict[int, str]


def _header_hash(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_archive(directory, frozen_w16=FROZEN_W16):
    """Check every ready marker, file length, common stride and frozen expert order."""
    path = Path(directory).resolve(strict=True)
    reference = json.loads(Path(frozen_w16).read_text(encoding="utf-8-sig"))
    if (reference["source"]["repo"], reference["source"]["revision"], reference["w16_mask"]["sha256"],
            reference["baseline"]["router_sha256"]) != (REPO, REVISION, MASK_SHA, ROUTER_SHA):
        raise ValueError("The W16 snapshot does not match the pinned source, mask and router")
    missing = [layer for layer in TRUNK if not all(item.is_file() for item in archive.layer_paths(path, layer))]
    if missing:
        raise FileNotFoundError(f"Incomplete R40 archive, missing header or slab for layers {missing}: {path}")

    schedule = None
    stride = 0
    rows = 0
    headers = {}
    for layer in TRUNK:
        slab, header = archive.layer_paths(path, layer)
        metadata = json.loads(header.read_text(encoding="utf-8-sig"))
        if metadata["format"] != archive.FORMAT or metadata["layer"] != layer:
            raise ValueError(f"Invalid R40 layer metadata: {header}")
        kept = metadata["kept_ids"]
        baseline_layer = reference["baseline"]["layers"][str(layer)]
        if kept != baseline_layer["kept_ids"]:
            raise ValueError(f"R40 expert IDs/order differ from W16 at layer {layer}")
        order_sha = validate_permutation(kept, frozenset(range(TOTAL_EXPERTS)) - set(kept), layer)
        expected_provenance = {
            "fp8_repo": REPO, "fp8_revision": REVISION, "mask_sha256": MASK_SHA,
            "router_sha256": ROUTER_SHA, "ordered_ids_sha256": baseline_layer["ordered_ids_sha256"],
        }
        if order_sha != baseline_layer["ordered_ids_sha256"] or any(
                metadata["provenance"].get(key) != value for key, value in expected_provenance.items()):
            raise ValueError(f"R40 provenance differs from frozen W16 at layer {layer}")
        _, layer_stride = archive.field_layout(metadata["promoted"])
        if schedule is None:
            schedule, stride = metadata["promoted"], layer_stride
        elif schedule != metadata["promoted"] or stride != layer_stride:
            raise ValueError(f"R40 layers must share the same precision schedule and v6 row stride at layer {layer}")
        if metadata["row_bytes"] != layer_stride or slab.stat().st_size != len(kept) * layer_stride:
            raise ValueError(f"R40 slab length does not agree with the layer header: {slab}")
        headers[layer] = _header_hash(metadata)
        rows += len(kept)

    if rows != 10_174 or schedule is None or not any(schedule.values()):
        raise ValueError("R40 requires 10,174 retained trunk experts and a mixed precision schedule")
    assert_hash(path / "merged_routers_bf16.pt", ROUTER_SHA)
    return Candidate(path, stride, schedule, headers)


class _SlabPreset:
    """R39 descriptors for field addressing, with mixed projections dispatched separately."""

    name = "qtip_hyb_r40_mixed"

    def __init__(self, stock, layout, stride):
        self.expert_row_bytes = stride
        self._fields = {}
        for prefix, name, unbiased in (("g", "gate", True), ("u", "up", True), ("d", "down", False)):
            d_out, d_in = SHAPES[prefix]
            fields = layout[prefix]
            setattr(self, name, stock.QtipProjSpec(name, d_out, d_in, n1=0,
                                                   k_sparse=fields["sp"].shape[0], unbiased=unbiased))
            for key in ("map", "scale", "c2", "sp"):
                field = fields[key]
                self._fields[f"{prefix}_{key}"] = field.offset, field.size
            self._fields[f"{prefix}_c1"] = fields["c2"].offset, 0

    def layout(self):
        return self._fields, self.expert_row_bytes


class MixedArchive:
    def __init__(self, stock, candidate, layer):
        import torch

        header, fields, slab, signs, tables = archive.open_layer(candidate.directory, layer)
        if _header_hash(header) != candidate.headers[layer]:
            raise ValueError(f"R40 layer {layer} changed after archive validation")
        self.layer_id = layer
        self.rule = "R40-mixed"
        self.meta = header["provenance"]
        self.n_experts_total = TOTAL_EXPERTS
        self.perm = torch.tensor(header["kept_ids"], dtype=torch.long)
        self.row_of = torch.full((TOTAL_EXPERTS,), -1, dtype=torch.long)
        self.row_of[self.perm] = torch.arange(self.perm.numel())
        self.missing = torch.nonzero(self.row_of < 0).flatten()
        self.preset = _SlabPreset(stock, fields, candidate.row_bytes)
        self.fields = fields
        self.signs = {p: torch.from_numpy(value.copy()) for p, value in signs.items()}
        self.mixed_luts = tables
        # Stock layout handles need two LUT slots. No stock branch uses the K1 slot here,
        # and mixed projections use the separately prepared K2/K3 buffers.
        self.hyb_luts = {}
        for p, rates in tables.items():
            table = torch.from_numpy(rates.get(2, next(iter(rates.values()))).copy())
            self.hyb_luts[p] = {1: table, 2: table}
        self.expert_slab_u8 = torch.from_numpy(slab)
        self.slab_file = (str(archive.layer_paths(candidate.directory, layer)[0]), 0)


class _KernelDispatch:
    def __init__(self, stock, kernel, native, mixed):
        self.stock, self.kernel, self.native, self.mixed = stock, kernel, native, mixed
        self.fuse_gu = kernel.mixed_fuse_gu() and getattr(native, "fuse_gu", False)

    def gemv(self, rows, slots, layout, x_rot, x_per_pair, out=None):
        if layout in self.mixed:
            spec, lut = self.mixed[layout]
            return self.kernel.dense_gemv(rows, slots, spec, lut, x_rot.float().contiguous(), out=out)
        if self.native is not None:
            return self.native.gemv(rows, slots, layout, x_rot, x_per_pair, out=out)
        return self.stock.qtip_gemv(rows, slots, layout, x_rot, x_per_pair, out=out)

    def gate_up(self, rows, slots, lg, lu, xg_rot, xu_rot, x_orig, x_per_pair):
        if self.native is not None and lg not in self.mixed and lu not in self.mixed:
            return self.native.gate_up(rows, slots, lg, lu, xg_rot, xu_rot, x_orig, x_per_pair)
        if (self.fuse_gu and lg in self.mixed and lu in self.mixed and slots.numel() <= 65535 // 2
                and (lg.d_out, lg.T, lg.k_sparse) == (lu.d_out, lu.T, lu.k_sparse)):
            g, u = self.kernel.dense_gemv_pair(rows, slots,
                                               (*self.mixed[lg], xg_rot.float().contiguous()),
                                               (*self.mixed[lu], xu_rot.float().contiguous()))
            pairs, count = int(slots.numel()), int(lg.k_sparse)
            if pairs and count:
                # Reuse the stock paired sparse arithmetic and record order with the mixed field offsets.
                xf = x_orig.float()
                if xf.dim() != 2 or xf.stride(1) != 1:
                    xf = xf.reshape(-1, xf.shape[-1]).contiguous()
                self.native._sparse2_kernel()(
                    grid=(2 * pairs, 1, 1), block=(min(256, ((count + 31) // 32) * 32), 1, 1),
                    shared_mem=8 * count,
                    args=[rows, int(rows.stride(0)), slots, int(lg.off["sp"]), int(lu.off["sp"]),
                          count, xf, int(xf.stride(0)) if x_per_pair else 0, g, u, int(g.stride(0)), pairs],
                )
            return g, u
        return tuple(
            self.stock.qtip_sparse_add(rows, slots, layout, x_orig, x_per_pair,
                                       self.gemv(rows, slots, layout, x_rot, x_per_pair))
            for layout, x_rot in ((lg, xg_rot), (lu, xu_rot))
        )


def mixed_layer_class(stock):
    from . import serve_kernel

    class MixedQtipLayerRuntime(stock.QtipLayerRuntime):
        grouped_prefill = hasattr(stock.QtipLayerRuntime, "_prefill_dense_weight")

        def __init__(self, arch, device, slab_in_vram=False):
            super().__init__(arch, device, slab_in_vram)
            mixed = {}
            for prefix, layout in self.lay.items():
                spec = serve_kernel.ProjectionLayout.from_archive_fields(arch.fields[prefix], arch.preset.expert_row_bytes)
                if spec.n3:
                    lut = serve_kernel.prepare_luts(arch.mixed_luts[prefix], spec, device)
                    mixed[layout] = spec, lut
            self._mixed_projections = mixed
            self.r39k = _KernelDispatch(stock, serve_kernel, self.r39k, mixed)
            if self.r39k_n2 is not None:
                self.r39k_n2 = _KernelDispatch(stock, serve_kernel, self.r39k_n2, mixed)

        def _prefill_dense_weight(self, rows, slots, layout):
            projection = self._mixed_projections.get(layout)
            if projection is None:
                return super()._prefill_dense_weight(rows, slots, layout)
            from . import serve_prefill

            spec, lut = projection
            return serve_prefill.dense_bf16(rows, slots.contiguous(), spec, lut)

        def dense_core(self, x, rows, slot_of_u, uniq, inv, w, lim):
            """Use grouped prefill when the staged source exposes the projection hook."""
            if self.grouped_prefill:
                return super().dense_core(x, rows, slot_of_u, uniq, inv, w, lim)

            # The first staged runtime retains its bounded GEMV fallback.
            import torch

            n_tok, top_k = inv.shape
            output = torch.empty_like(x)
            batch_size = max(1, self.max_pairs_per_launch // top_k)
            for first in range(0, n_tok, batch_size):
                last = min(first + batch_size, n_tok)
                pair_slots = slot_of_u.index_select(0, inv[first:last].reshape(-1)).to(torch.int32)
                output[first:last] = self.decode_core(
                    x[first:last], rows, pair_slots, w[first:last].reshape(-1), last - first, lim,
                )
            return output

    return MixedQtipLayerRuntime


class MixedBackend:
    def __init__(self, stock, fold_dir, *, load_mtp, max_layers, prune_spec, merged_routers_path, pool_kind,
                 prefix_cache):
        if load_mtp or max_layers not in (None, 45) or prune_spec:
            raise ValueError("R40 serves the complete W16 trunk with MTP disabled and without an extra prune mask")
        if merged_routers_path and Path(merged_routers_path).resolve() != (
                Path(fold_dir).resolve() / "merged_routers_bf16.pt"):
            raise ValueError("R40 requires the W16 router within its validated archive")
        pool = (pool_kind or os.environ.get("R39_POOL", "")
                or ("v6" if os.environ.get("R32_POOL", "") == "6" else "qtip")).strip().lower()
        if pool != "v6":
            raise ValueError("R40 requires the fixed-stride v6 pool (R32_POOL=6)")
        if prefix_cache and any((Path(fold_dir) / name).exists() for name in (
                "exact_prefix_cache_prefix2.pt", "exact_prefix_cache_prefix10.pt")):
            raise ValueError("R40 must start with a cold prefix cache; omit --prefix-cache for this archive")
        self.candidate = validate_archive(fold_dir)
        self.stock = stock
        self.layer_runtime = mixed_layer_class(stock)

    def precompile(self, device):
        from . import serve_kernel

        serve_kernel.precompile(device)
        if self.layer_runtime.grouped_prefill:
            from . import serve_prefill

            serve_prefill.precompile(device)

    def header(self, layer):
        return str(archive.layer_paths(self.candidate.directory, layer)[1])

    def open(self, layer):
        return MixedArchive(self.stock, self.candidate, layer)
