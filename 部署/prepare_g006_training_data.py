"""Derive balanced stage-one data and a 20% English replay stage-two mix."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay_count(chinese_count):
    if chinese_count < 0:
        raise ValueError("chinese_count must be non-negative")
    return math.ceil(chinese_count * 0.20)


def allocate_proportionally(counts, quota):
    if quota < 0 or quota > sum(counts.values()):
        raise ValueError("quota exceeds available records")
    if quota == 0:
        return {key: 0 for key in sorted(counts)}
    total = sum(counts.values())
    allocation = {key: quota * count // total for key, count in counts.items()}
    remaining = quota - sum(allocation.values())
    order = sorted(counts, key=lambda key: (-(quota * counts[key] % total), str(key)))
    for key in order[:remaining]:
        allocation[key] += 1
    return {key: allocation[key] for key in sorted(allocation)}


def _stable_key(record, seed, namespace):
    audit = record["audit"]
    value = f"{seed}|{namespace}|{audit['id']}|{audit['messages_sha256']}"
    return digest(value.encode())


def stratified_select(records, quota, seed, namespace, stratum_field="evidence_type"):
    if quota > len(records):
        raise ValueError("quota exceeds available records")
    buckets = defaultdict(list)
    for record in records:
        buckets[record["audit"].get(stratum_field, "unknown")].append(record)
    allocation = allocate_proportionally(
        {key: len(bucket) for key, bucket in buckets.items()}, quota
    )
    selected = []
    for key, bucket in buckets.items():
        bucket.sort(key=lambda row: _stable_key(row, seed, f"{namespace}|{key}"))
        selected.extend(bucket[:allocation[key]])
    return sorted(selected, key=lambda row: _stable_key(row, seed, namespace))


def select_balanced(records, one_quota=600, two_quota=1000, seed=6006):
    fixed = [record for record in records if record["audit"].get("source", "FinQA") != "TAT-QA"]
    tat = [record for record in records if record["audit"].get("source") == "TAT-QA"]
    complex_rows = [record for record in tat if record["audit"]["steps"] >= 3]
    two_rows = [record for record in tat if record["audit"]["steps"] == 2]
    one_rows = [record for record in tat if record["audit"]["steps"] == 1]
    selected = fixed + complex_rows
    selected += stratified_select(one_rows, one_quota, seed, "tat-one")
    selected += stratified_select(two_rows, two_quota, seed, "tat-two")
    hashes = [record["audit"]["messages_sha256"] for record in selected]
    if len(hashes) != len(set(hashes)):
        raise ValueError("balanced selection contains duplicate messages")
    return sorted(selected, key=lambda row: _stable_key(row, seed, "balanced-order"))


def replay_step_quotas(total):
    weights = {"complex": 16, "two": 12, "one": 10}
    return allocate_proportionally(weights, total)


def select_replay(records, chinese_count, seed=6006):
    finqa = [record for record in records if record["audit"].get("source", "FinQA") == "FinQA"]
    buckets = {
        "complex": [record for record in finqa if record["audit"]["steps"] >= 3],
        "two": [record for record in finqa if record["audit"]["steps"] == 2],
        "one": [record for record in finqa if record["audit"]["steps"] == 1],
    }
    quotas = replay_step_quotas(replay_count(chinese_count))
    selected = []
    for key in ("complex", "two", "one"):
        selected.extend(stratified_select(
            buckets[key], quotas[key], seed, f"replay-{key}", "display_mapping"
        ))
    return sorted(selected, key=lambda row: _stable_key(row, seed, "replay-order"))


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def paired(messages_path, audit_path):
    messages = read_jsonl(messages_path)
    audit = read_jsonl(audit_path)
    if len(messages) != len(audit):
        raise ValueError("message and audit lengths differ")
    return [{"item": item, "audit": row} for item, row in zip(messages, audit)]


def summarize(audits):
    return {
        "rows": len(audits),
        "groups": len({row.get("group") for row in audits if row.get("group")}),
        "sources": dict(Counter(row.get("source", "FinQA") for row in audits)),
        "steps": dict(sorted(Counter(min(row.get("steps", 0), 5) for row in audits).items())),
        "evidence_types": dict(Counter(row.get("evidence_type", "table+text") for row in audits)),
    }


def _message_hash(item):
    return digest(json.dumps(item["messages"], ensure_ascii=False).encode())


def build(args):
    full = Path(args.full_dir)
    chinese = Path(args.chinese_dir)
    output = Path(args.output)
    records = paired(full / "train.jsonl", full / "train_audit.jsonl")
    balanced = select_balanced(records, args.tat_one, args.tat_two, args.seed)
    validation = paired(full / "validation.jsonl", full / "validation_audit.jsonl")

    train_groups = {record["audit"]["group"] for record in balanced}
    validation_groups = {record["audit"]["group"] for record in validation}
    if train_groups & validation_groups:
        raise ValueError("balanced train and validation groups overlap")

    chinese_rows = read_jsonl(chinese / "train.jsonl")
    chinese_manifest = json.loads((chinese / "manifest.json").read_text())
    chinese_ids = chinese_manifest["train"]["ids"]
    if len(chinese_rows) != len(chinese_ids):
        raise ValueError("Chinese messages and IDs differ")
    replay = select_replay(balanced, len(chinese_rows), args.seed)
    chinese_records = []
    for item, identifier in zip(chinese_rows, chinese_ids):
        chinese_records.append({
            "item": item,
            "audit": {
                "id": identifier,
                "source": "ChineseWorkbench",
                "source_split": "train",
                "messages_sha256": _message_hash(item),
            },
        })
    stage_two = chinese_records + replay
    stage_two.sort(key=lambda row: _stable_key(row, args.seed, "stage-two-order"))

    write_jsonl(output / "finqa/train.jsonl", [record["item"] for record in balanced])
    write_jsonl(output / "finqa/train_audit.jsonl", [record["audit"] for record in balanced])
    write_jsonl(output / "finqa/validation.jsonl", [record["item"] for record in validation])
    write_jsonl(output / "finqa/validation_audit.jsonl", [record["audit"] for record in validation])
    write_jsonl(output / "replay/train.jsonl", [record["item"] for record in replay])
    write_jsonl(output / "replay/train_audit.jsonl", [record["audit"] for record in replay])
    write_jsonl(output / "chinese/train.jsonl", [record["item"] for record in stage_two])
    write_jsonl(output / "chinese/train_audit.jsonl", [record["audit"] for record in stage_two])
    write_jsonl(output / "chinese/validation.jsonl", read_jsonl(chinese / "validation.jsonl"))

    outputs = sorted(output.glob("*/*.jsonl"))
    replay_quotas = replay_step_quotas(len(replay))
    manifest = {
        "seed": args.seed,
        "selection": {
            "finqa": "all",
            "convfinqa": "all",
            "tatqa_complex": "all",
            "tatqa_two": args.tat_two,
            "tatqa_one": args.tat_one,
        },
        "stage_one": summarize([record["audit"] for record in balanced]),
        "stage_one_validation": summarize([record["audit"] for record in validation]),
        "stage_two": {
            "rows": len(stage_two),
            "chinese": len(chinese_records),
            "replay": len(replay),
            "replay_over_chinese": len(replay) / len(chinese_records),
            "replay_step_quotas": replay_quotas,
            "replay_ids": [record["audit"]["id"] for record in replay],
        },
        "parents_sha256": {
            "v2_full_manifest": digest((full / "manifest.json").read_bytes()),
            "chinese_manifest": digest((chinese / "manifest.json").read_bytes()),
        },
        "builder_sha256": digest(Path(__file__).read_bytes()),
        "outputs_sha256": {str(path.relative_to(output)): digest(path.read_bytes()) for path in outputs},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", required=True)
    parser.add_argument("--chinese-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=6006)
    parser.add_argument("--tat-one", type=int, default=600)
    parser.add_argument("--tat-two", type=int, default=1000)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
