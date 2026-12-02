"""Single-copy, byte-locked expert slabs for the isolated R40 GLM archive."""
from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .prepare_w16 import SHAPES, TOTAL_EXPERTS

FORMAT = "qtip_hyb_r40"
SPARSE = {"g": 64, "u": 64, "d": 256}


@dataclass(frozen=True)
class Field:
    offset: int
    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize


def field_layout(promoted: Mapping[str, int]) -> tuple[dict[str, dict[str, Field]], int]:
    if set(promoted) != set(SHAPES):
        raise ValueError("the precision schedule must cover gate, up, and down")
    layout = {}
    offset = 0
    for p, (height, width) in SHAPES.items():
        n3 = promoted[p]
        if type(n3) is not int or not 0 <= n3 <= height or n3 % 16:
            raise ValueError(f"invalid promoted row count for {p}: {n3}")
        fields = {
            "map": ((height,), "<i2"),
            "scale": ((height,), "<f2"),
            "c2": (((height - n3) // 16, width // 16, 64), "u1"),
            "c3": ((n3 // 16, width // 16, 96), "u1"),
            "sp": ((SPARSE[p], 6), "u1"),
        }
        layout[p] = {}
        for name, (shape, dtype) in fields.items():
            field = Field(offset, shape, np.dtype(dtype))
            layout[p][name] = field
            offset += field.size
            offset += (-offset) % 2
    return layout, offset + (-offset) % 16


def _array(value: Any, shape: tuple[int, ...], dtype: str | np.dtype) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.shape != shape or value.dtype != np.dtype(dtype):
        raise ValueError(f"expected {shape} {dtype}, got {value.shape} {value.dtype}")
    return value


def _header_array(value: Any, shape: tuple[int, ...], dtype: str) -> str:
    return base64.b64encode(_array(value, shape, dtype).tobytes(order="C")).decode("ascii")


def _decode_array(value: str, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    result = np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype)
    return result.reshape(shape)


def layer_paths(directory: Path, layer: int) -> tuple[Path, Path]:
    if not 3 <= layer <= 45:
        raise ValueError(f"invalid GLM routed layer {layer}")
    slab = directory / f"layer_{layer:02d}_qtip_hyb_r40.slab"
    return slab, slab.with_suffix(".json")


def _check_ids(kept_ids: list[int]) -> None:
    if not kept_ids or any(type(i) is not int or not 0 <= i < TOTAL_EXPERTS for i in kept_ids):
        raise ValueError("invalid routed expert IDs")
    if len(set(kept_ids)) != len(kept_ids):
        raise ValueError("duplicate routed expert IDs")


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, separators=(",", ":"))
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def write_layer(
    directory: Path,
    layer: int,
    promoted: Mapping[str, int],
    kept_ids: list[int],
    fields: Mapping[str, Mapping[str, Any]],
    signs: Mapping[str, Any],
    luts: Mapping[str, Mapping[int, Any]],
    provenance: Mapping[str, Any],
    row_block: int = 8,
) -> Path:
    """Write the ordered fields in blocks and publish metadata after the slab."""
    layout, stride = field_layout(promoted)
    _check_ids(kept_ids)
    if row_block < 1:
        raise ValueError("row block must be positive")
    total = len(kept_ids)
    arrays = {}
    for prefix, columns in layout.items():
        arrays[prefix] = {}
        for name, field in columns.items():
            if field.size:
                arrays[prefix][name] = _array(fields[prefix][name], (total, *field.shape), field.dtype)
    metadata = {
        "format": FORMAT, "layer": layer, "row_bytes": stride, "kept_ids": kept_ids,
        "promoted": dict(promoted), "provenance": dict(provenance),
        "signs": {p: _header_array(signs[p], (dim[1],), "i1") for p, dim in SHAPES.items()},
        "luts": {
            p: {
                str(rate): _header_array(luts[p][rate], (512, 2), "<f2")
                for rate in (2, 3) if layout[p][f"c{rate}"].size
            }
            for p in SHAPES
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    slab, header = layer_paths(directory, layer)
    lock = slab.with_suffix(".lock")
    slab_tmp = slab.with_suffix(".slab.tmp")
    header_tmp = header.with_suffix(".json.tmp")
    with lock.open("x"):
        pass
    try:
        installed = False
        slab_temp_created = header_temp_created = False
        try:
            if any(path.exists() for path in (slab, header, slab_tmp, header_tmp)):
                raise FileExistsError(f"archive layer destination already occupied: {layer}")
            digest = hashlib.sha256()
            with slab_tmp.open("xb") as output:
                slab_temp_created = True
                for start in range(0, total, row_block):
                    stop = min(start + row_block, total)
                    rows = np.zeros((stop - start, stride), dtype="u1")
                    for prefix, columns in arrays.items():
                        for name, array in columns.items():
                            field = layout[prefix][name]
                            block = np.ascontiguousarray(array[start:stop]).view("u1")
                            rows[:, field.offset:field.offset + field.size] = block.reshape(stop - start, field.size)
                    data = memoryview(rows)
                    digest.update(data)
                    output.write(data)
                output.flush()
                os.fsync(output.fileno())
            metadata["slab_sha256"] = digest.hexdigest()
            # This path was checked absent while holding the per-layer lock.
            header_temp_created = True
            _write_json(header_tmp, metadata)
            os.replace(slab_tmp, slab)
            installed = True
            os.replace(header_tmp, header)
        except BaseException:
            if installed:
                slab.unlink(missing_ok=True)
            raise
        finally:
            if slab_temp_created:
                slab_tmp.unlink(missing_ok=True)
            if header_temp_created:
                header_tmp.unlink(missing_ok=True)
    finally:
        lock.unlink()
    return header


def open_layer(directory: Path, layer: int, verify_hash: bool = False):
    slab, header = layer_paths(directory, layer)
    metadata = json.loads(header.read_text(encoding="utf-8"))
    if metadata["format"] != FORMAT or metadata["layer"] != layer:
        raise ValueError(f"unsupported R40 archive metadata: {header}")
    layout, stride = field_layout(metadata["promoted"])
    _check_ids(metadata["kept_ids"])
    count = len(metadata["kept_ids"])
    if metadata["row_bytes"] != stride or slab.stat().st_size != count * stride:
        raise ValueError(f"invalid R40 slab size: {slab}")
    if verify_hash:
        with slab.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["slab_sha256"]:
                raise ValueError(f"R40 slab SHA-256 mismatch: {slab}")
    signs = {
        p: _decode_array(metadata["signs"][p], (dim[1],), "i1") for p, dim in SHAPES.items()
    }
    luts = {
        p: {
            k: _decode_array(metadata["luts"][p][str(k)], (512, 2), "<f2")
            for k in (2, 3) if layout[p][f"c{k}"].size
        }
        for p in SHAPES
    }
    if any(not np.all((a == 1) | (a == -1)) for a in signs.values()):
        raise ValueError(f"invalid R40 rotation signs: {header}")
    if any(not np.isfinite(a).all() for tables in luts.values() for a in tables.values()):
        raise ValueError(f"non-finite R40 codebook: {header}")
    mapping = np.memmap(slab, mode="r", shape=(count, stride), dtype="u1")
    if verify_hash:
        for prefix, (height, width) in SHAPES.items():
            columns = layout[prefix]
            row_map = columns["map"]
            scale = columns["scale"]
            sparse = columns["sp"]
            maps = mapping[:, row_map.offset:row_map.offset + row_map.size].view(row_map.dtype)
            scales = mapping[:, scale.offset:scale.offset + scale.size].view(scale.dtype)
            corrections = mapping[:, sparse.offset:sparse.offset + sparse.size].view("<u2").reshape(count, -1, 3)
            if not np.array_equal(np.sort(maps, axis=1), np.broadcast_to(np.arange(height), maps.shape)):
                raise ValueError(f"invalid stored row permutation at layer {layer}, projection {prefix}")
            if not np.isfinite(scales).all() or not np.isfinite(corrections[..., 2].view("<f2")).all():
                raise ValueError(f"non-finite scale or sparse correction at layer {layer}, projection {prefix}")
            if (corrections[..., 0] >= height).any() or (corrections[..., 1] >= width).any():
                raise ValueError(f"sparse correction index out of bounds at layer {layer}, projection {prefix}")
    return metadata, layout, mapping, signs, luts


def verify_released_gu(baseline, metadata, layout, slab, signs, luts) -> None:
    """Compare the two unmodified projections in their actual packed layout."""
    if baseline["perm"].tolist() != metadata["kept_ids"]:
        raise ValueError("gate/up comparison requires the same W16 expert order")
    for prefix in ("g", "u"):
        if metadata["promoted"][prefix] != 0:
            raise ValueError(f"{prefix} unexpectedly contains K3 rows")
        width = SHAPES[prefix][1]
        if not np.array_equal(signs[prefix], _array(baseline["signs"][prefix], (width,), "i1")):
            raise ValueError(f"released {prefix} rotation signs changed")
        expected_lut = _array(baseline["hyb_luts"][prefix][2], (512, 2), "<f2")
        if luts[prefix][2].tobytes() != expected_lut.tobytes():
            raise ValueError(f"released {prefix} K2 codebook changed")
        for name in ("map", "scale", "c2", "sp"):
            field = layout[prefix][name]
            expected = _array(baseline["fields"][prefix][name], (len(slab), *field.shape), field.dtype)
            packed = np.ascontiguousarray(expected).view("u1").reshape(len(slab), field.size)
            actual = slab[:, field.offset:field.offset + field.size]
            if not np.array_equal(actual, packed):
                raise ValueError(f"released {prefix} {name} bytes changed")

