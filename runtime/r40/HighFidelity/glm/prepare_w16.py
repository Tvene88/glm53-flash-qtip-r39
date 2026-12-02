"""Verify and record the immutable W16 inputs for the higher-fidelity pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

REPO = "dealignai/GLM-5.3-Flash-UNCENSORED-FP8"
REVISION = "d5822b068da8ddb301665b48c58718e6e18a2c3a"
INDEX_SHA = "3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05"
MASK_SHA = "65e10badcecd1a797bdead9b3cae771f2dffde2a11dd9edfbc87a6b996cca140"
ROUTER_SHA = "ec4dc5a68d6a8a22577aac287b662908ed1a668889a799f4576f2caf489f4a77"
PACKAGE = Path(__file__).resolve().parents[2]
PILOT_LAYERS = (27, 4, 13, 40)
TRUNK = range(3, 45)
MTP_LAYER = 45
TOTAL_EXPERTS = 288
SHAPES = {"g": (2048, 4096), "u": (2048, 4096), "d": (4096, 2048)}
PROMOTIONS = {
    "down-only": {"g": 0, "u": 0, "d": 1536},
    "balanced": {"g": 256, "u": 256, "d": 512},
    "down-only-small": {"g": 0, "u": 0, "d": 768},
    "full-down-light-gate-up": {"g": 128, "u": 128, "d": 4096},
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assert_hash(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_mask(path: Path) -> dict[int, frozenset[int]]:
    assert_hash(path, MASK_SHA)
    rows = json.loads(path.read_text(encoding="utf-8"))["layers"]
    mask = {}
    for layer in TRUNK:
        ids = rows[str(layer)]
        if len(set(ids)) != len(ids) or not set(ids).issubset(range(TOTAL_EXPERTS)):
            raise ValueError(f"invalid pruning IDs for W16 layer {layer}")
        mask[layer] = frozenset(ids)
    if len(rows) != len(mask) or sum(map(len, mask.values())) != 1_922:
        raise ValueError("W16 mask does not account for all 1,922 pruned trunk experts")
    return mask


def validate_permutation(perm: list[int], pruned: frozenset[int], layer: int) -> str:
    kept = set(range(TOTAL_EXPERTS)) - pruned
    if len(perm) != len(kept) or set(perm) != kept:
        raise ValueError(f"layer {layer}: archive expert IDs differ from the W16 pruning mask")
    return hashlib.sha256(struct.pack(f"<{len(perm)}h", *perm)).hexdigest()


def read_w16(root: Path, mask: dict[int, frozenset[int]]) -> dict[str, Any]:
    import torch

    router = root / "merged_routers_bf16.pt"
    assert_hash(router, ROUTER_SHA)
    layers = {}
    for layer in (*TRUNK, MTP_LAYER):
        path = root / f"layer_{layer:02d}_qtip_hyb.pt"
        archive = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if archive.get("format") != "qtip_hyb_r39" or archive.get("rule") != "A":
            raise ValueError(f"{path} is not a W16 Rule A archive")
        if archive.get("layer_id") != layer or archive.get("n_experts_total") != TOTAL_EXPERTS:
            raise ValueError(f"layer metadata is invalid in {path}")
        perm = archive["perm"].tolist()
        order_hash = validate_permutation(perm, mask.get(layer, frozenset()), layer)
        for prefix, (rows, cols) in SHAPES.items():
            field = archive["fields"][prefix]
            if tuple(field["map"].shape) != (len(perm), rows) or tuple(field["c2"].shape) != (
                len(perm), rows // 16, cols // 16, 64
            ):
                raise ValueError(f"unexpected W16 projection shape in {path}, {prefix}")
        layers[str(layer)] = {
            "path": str(path), "bytes": path.stat().st_size, "kept_ids": perm,
            "ordered_ids_sha256": order_hash,
        }
    if sum(len(layers[str(layer)]["kept_ids"]) for layer in TRUNK) != 10_174:
        raise ValueError("wrong number of W16 trunk experts")
    return {"router": str(router), "router_sha256": ROUTER_SHA, "layers": layers}


def range_layer(path: Path, layer: int) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "present": False}
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError(f"invalid FP8 shard header at {path}")
        header = json.loads(stream.read(size))
    metadata = header.pop("__metadata__", {})
    if (metadata.get("source"), metadata.get("source_revision"), metadata.get("layer")) != (
        REPO, REVISION, str(layer)
    ):
        raise ValueError(f"source provenance mismatch in {path}")
    expected = {}
    for expert in range(TOTAL_EXPERTS):
        for short, name in (("g", "gate_proj"), ("u", "up_proj"), ("d", "down_proj")):
            height, width = SHAPES[short]
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{name}.weight"
            expected[prefix] = ("F8_E4M3", [height, width], height * width)
            expected[prefix + "_scale_inv"] = ("F32", [height // 128, width // 128], height * width // 4096)
    if set(header) != set(expected):
        raise ValueError(f"routed source tensor names differ from the FP8 layout in {path}")
    cursor = 0
    for name, tensor in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = tensor["data_offsets"]
        dtype, shape, payload_bytes = expected[name]
        if start != cursor or end - start != payload_bytes or (tensor["dtype"], tensor["shape"]) != (dtype, shape):
            raise ValueError(f"unexpected dtype, shape or byte extent for {name} in {path}")
        cursor = end
    if path.stat().st_size != 8 + size + cursor:
        raise ValueError(f"incorrect payload size in {path}")
    return {"path": str(path), "present": True, "tensors": len(header), "bytes": path.stat().st_size}


def build_report(models: Path, range_source: Path, capture_dir: Path | None = None) -> dict[str, Any]:
    mask_file = PACKAGE / "release_r39/github/configs/masks/hyb_W16_75GB.json"
    mask = read_mask(mask_file)
    index = models / "GLM-5.3-Flash-UNCENSORED-FP8/model.safetensors.index.json"
    assert_hash(index, INDEX_SHA)
    baseline = read_w16(models / "GLM53-APEX-FOLD-R39-HYB-W16", mask)
    layers = {}
    for layer in PILOT_LAYERS:
        captures = {}
        for split in ("ct", "qb"):
            path = (capture_dir or models / "r33_capture") / f"L{layer:02d}_{split}.pt"
            captures[split] = {"path": str(path), "present": path.is_file()}
        layers[str(layer)] = {
            "source": range_layer(range_source / f"layer_{layer:02d}_experts.safetensors", layer),
            "captures": captures,
        }
    return {
        "source": {"repo": REPO, "revision": REVISION, "index_sha256": INDEX_SHA},
        "w16_mask": {"path": str(mask_file), "sha256": MASK_SHA},
        "baseline": baseline,
        "arms": PROMOTIONS,
        "pilot_order": PILOT_LAYERS,
        "pilot_inputs": layers,
        "gates": {"paired_kl_improvement_nats": 0.010, "minimum_decode_fraction": 0.90},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("C:/models"))
    parser.add_argument("--range-source", type=Path, default=Path("C:/models/GLM53-R40-pilot-source"))
    parser.add_argument("--capture-dir", type=Path, help="read an isolated activation capture directory")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.models, args.range_source, args.capture_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    for layer, inputs in report["pilot_inputs"].items():
        missing = [name for name, value in inputs["captures"].items() if not value["present"]]
        if not inputs["source"]["present"]:
            missing.append("FP8 source")
        print(f"Layer {layer}: " + (", ".join(missing) + " missing" if missing else "inputs present"))


if __name__ == "__main__":
    main()

