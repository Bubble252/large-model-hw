"""Merge the v3 SFT set with the A arm's 180 original replay rows."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(rows, name):
    seen = set()
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "assistant":
            raise ValueError(f"{name} row {index}: 最后一条必须是 assistant")
        key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        if key in seen:
            raise ValueError(f"{name} row {index}: messages 重复")
        seen.add(key)
    return seen


def build(v3_path, replay_path, validation_path, output_dir, seed=6006):
    v3 = read_rows(v3_path)
    replay = read_rows(replay_path)
    validation = read_rows(validation_path)
    v3_keys = validate(v3, "v3")
    replay_keys = validate(replay, "replay")
    validate(validation, "validation")
    overlap = v3_keys & replay_keys
    if overlap:
        raise ValueError(f"v3 与 replay 有 {len(overlap)} 条完全相同样本")
    rows = v3 + replay
    random.Random(seed).shuffle(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.jsonl"
    train_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (output / "validation.jsonl").write_bytes(Path(validation_path).read_bytes())
    manifest = {
        "name": output.name,
        "rows": len(rows),
        "v3_rows": len(v3),
        "replay_rows": len(replay),
        "validation_rows": len(validation),
        "seed": seed,
        "exact_overlap": 0,
        "sources": {
            "v3": {"path": str(v3_path), "sha256": sha256(v3_path)},
            "replay": {"path": str(replay_path), "sha256": sha256(replay_path)},
            "validation": {"path": str(validation_path), "sha256": sha256(validation_path)},
        },
        "train_sha256": sha256(train_path),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6006)
    args = parser.parse_args()
    print(json.dumps(build(args.v3, args.replay, args.validation, args.output_dir, args.seed), ensure_ascii=False))


if __name__ == "__main__":
    main()
