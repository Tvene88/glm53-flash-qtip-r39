"""Launch the approved R4.0 standalone serving profile from a model snapshot."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "HighFidelity" / "glm" / "runtime-r40-v2" / "glm53_fold_generate.py"
BACKBONE_FILES = (
    "chat_template.jinja", "config.json", "generation_config.json",
    "model.safetensors.index.json", "processor_config.json",
    "tokenizer_config.json", "tokenizer.json",
)


def check_snapshot(model_dir, backbone, vocab_keep):
    from HighFidelity.glm.mixed_runtime import validate_archive

    if not vocab_keep.is_file():
        raise FileNotFoundError(f"Missing vocabulary keep list: {vocab_keep}")
    for name in BACKBONE_FILES:
        if not (backbone / name).is_file():
            raise FileNotFoundError(f"Missing backbone file: {backbone / name}")
    index = json.loads((backbone / "model.safetensors.index.json").read_text(encoding="utf-8-sig"))
    shards = set(index["weight_map"].values())
    if not shards:
        raise ValueError("The backbone index lists no weight shards")
    for name in sorted(shards):
        if Path(name).name != name or not (backbone / name).is_file():
            raise FileNotFoundError(f"Missing or invalid backbone shard: {name}")
    candidate = validate_archive(model_dir)
    if candidate.row_bytes != 7_506_176 or candidate.promoted != {"g": 128, "u": 128, "d": 4096}:
        raise ValueError("The model snapshot has a different precision schedule from R4.0 88.9 GB")
    return len(candidate.headers), len(shards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Hugging Face R4.0 snapshot directory")
    parser.add_argument("--backbone-dir", type=Path, help="Override the snapshot's GLM53-backbone-r34h directory")
    parser.add_argument("--vocab-keep", type=Path, help="Override the snapshot's r34_vocab_keep.json")
    parser.add_argument("--port", type=int, default=8088, help="Loopback port (default 8088)")
    parser.add_argument("--check", action="store_true", help="Check the model layout and exit without using CUDA")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in the range 1..65535")

    model_dir = args.model_dir.resolve()
    backbone = (args.backbone_dir or model_dir / "GLM53-backbone-r34h").resolve()
    vocab_keep = (args.vocab_keep or model_dir / "r34_vocab_keep.json").resolve()
    try:
        layers, shards = check_snapshot(model_dir, backbone, vocab_keep)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Validated {layers} R4.0 expert slabs and found {shards} shared backbone shards.", flush=True)
    if args.check:
        return 0

    profile = json.loads((ROOT / "profile.json").read_text(encoding="utf-8"))
    command = [
        sys.executable, "-B", str(ENTRY),
        "--fold-dir", str(model_dir), "--backbone-dir", str(backbone),
        "--vocab-keep", str(vocab_keep), "--port", str(args.port),
        *profile["arguments"],
    ]
    return subprocess.run(command, cwd=ROOT, env={**os.environ, **profile["environment"]}, check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
