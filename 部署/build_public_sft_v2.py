"""Build audited ConvFinQA and TAT-QA plan data beside the frozen G006 v1."""
import argparse
import ast
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import zipfile

try:
    from 部署 import build_finqa_sft as base
except ModuleNotFoundError:
    import build_finqa_sft as base


OPS = {
    ast.Add: "add",
    ast.Sub: "subtract",
    ast.Mult: "multiply",
    ast.Div: "divide",
}


class Reject(ValueError):
    pass


def normalize_conv_group(identifier):
    conversation_id = identifier.rsplit("_", 1)[0]
    company, year = conversation_id.split("/")[:2]
    company = re.sub(r"^(?:Single|Double)_", "", company)
    return f"{company}/{year}"


def conv_turn_payload(row):
    annotation = row["annotation"]
    if annotation.get("cur_type") != "program_turn":
        raise Reject("not_program_turn")
    program = annotation.get("cur_program")
    if not program or "(" not in program:
        raise Reject("empty_program")
    dialogue = annotation.get("cur_dial") or []
    turn_index = annotation.get("turn_ind")
    answers = annotation.get("exe_ans_list") or []
    if not dialogue or turn_index is None or turn_index != len(dialogue) - 1:
        raise Reject("invalid_dialogue_history")
    if len(answers) < turn_index:
        raise Reject("missing_dialogue_answers")
    history = [
        {"question": question, "answer": answers[i]}
        for i, question in enumerate(dialogue[:-1])
    ]
    return {
        "id": row["id"],
        "group": normalize_conv_group(row["id"]),
        "question": dialogue[-1],
        "history": history,
        "program": program,
        "gold_inds": annotation.get("gold_ind") or {},
        "exe_ans": annotation.get("exe_ans"),
        "turn_index": turn_index,
    }


def parse_tat_derivation(expression, positions, known_facts=()):
    expression = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expression.strip())
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError as exc:
        raise Reject("invalid_derivation") from exc
    facts = set()
    for fact in known_facts:
        try:
            facts.add(base.decimal(fact))
        except (InvalidOperation, ValueError):
            continue

    steps = []

    def operand(value):
        if isinstance(value, ast.Constant) and isinstance(value.value, (int, float)):
            number = Decimal(str(value.value))
        elif isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
            number = -Decimal(str(value.operand.value))
        else:
            raise Reject("unsupported_derivation_node")
        addresses = sorted(set(positions.get(number, ())))
        if len(addresses) > 1:
            raise Reject("ambiguous_operand")
        if addresses:
            return addresses[0]
        if number in facts:
            raise Reject("missing_operand")
        return "const_" + format(number, "f")

    def visit(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left = visit(node.left)
            right = visit(node.right)
            steps.append({"op": OPS[type(node.op)], "left": left, "right": right})
            return f"#{len(steps) - 1}"
        if isinstance(node, ast.BinOp):
            raise Reject("unsupported_derivation_operator")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant):
                return operand(node)
            value = visit(node.operand)
            steps.append({"op": "multiply", "left": "const_-1", "right": value})
            return f"#{len(steps) - 1}"
        return operand(node)

    result = visit(tree)
    if not steps:
        raise Reject("no_arithmetic_steps")
    return steps, result


def assign_rows(rows, validation_groups):
    train, validation = [], []
    for row in rows:
        group = row.get("group", row.get("audit", {}).get("group"))
        if group is None:
            raise ValueError("row has no group key")
        (validation if group in validation_groups else train).append(row)
    return train, validation


def _validation_holdout_groups(rows, excluded_groups, fraction=0.1):
    available = {row["audit"]["group"] for row in rows} - set(excluded_groups)
    ranked = sorted(available, key=lambda group: base.digest(group.encode()))
    count = max(1, int(len(ranked) * fraction + 0.999)) if ranked else 0
    return set(ranked[:count])


def dedupe_entries(entries, blocked_hashes=()):
    seen = set(blocked_hashes)
    kept = []
    rejected = 0
    for entry in entries:
        message_hash = entry["audit"]["messages_sha256"]
        if message_hash in seen:
            rejected += 1
            continue
        seen.add(message_hash)
        kept.append(entry)
    return kept, rejected


def _messages(item):
    return item["messages"]


def _conv_record(row, official):
    payload = conv_turn_payload(row)
    qa = {
        "question": payload["question"],
        "program": payload["program"],
        "gold_inds": payload["gold_inds"],
        "exe_ans": payload["exe_ans"],
        "answer": str(payload["exe_ans"]),
    }
    finqa_row = {**row, "qa": qa}
    item, audit = base.convert(finqa_row, official)
    user = json.loads(_messages(item)[1]["content"])
    user["dialogue_history"] = payload["history"]
    _messages(item)[1]["content"] = json.dumps(user, ensure_ascii=False)
    audit.update({
        "source": "ConvFinQA",
        "source_split": "train_turn",
        "group": payload["group"],
        "turn_index": payload["turn_index"],
        "context_sha256": base.digest(json.dumps(
            [row["table"], row["pre_text"], row["post_text"]]
        ).encode()),
    })
    audit["messages_sha256"] = base.digest(json.dumps(item["messages"], ensure_ascii=False).encode())
    return item, audit


def _tat_source_positions(document, question):
    cells = document["table"]["table"]
    paragraphs = {str(p["order"]): p["text"] for p in document["paragraphs"]}
    sources = {f"text_{int(order) - 1}": text for order, text in paragraphs.items()}
    for row_index, row in enumerate(cells):
        for col_index, cell in enumerate(row):
            sources[f"table_{row_index}.{col_index}"] = str(cell)

    positions = {}
    mapping = question.get("mapping") or {}
    for row_index, col_index in mapping.get("table", []):
        address = f"table_{row_index}.{col_index}"
        if row_index >= len(cells) or col_index >= len(cells[row_index]):
            raise Reject("invalid_table_mapping")
        for token in base.literals(str(cells[row_index][col_index])):
            positions.setdefault(base.decimal(token), []).append(f"{address}@{token}")
    for order, spans in (mapping.get("paragraph") or {}).items():
        text = paragraphs.get(str(order))
        if text is None:
            raise Reject("invalid_paragraph_mapping")
        address = f"text_{int(order) - 1}"
        for start, end in spans:
            if start < 0 or end <= start or end > len(text):
                raise Reject("invalid_paragraph_span")
            for token in base.literals(text[start:end]):
                positions.setdefault(base.decimal(token), []).append(f"{address}@{token}")
    if not mapping:
        for address, text in sources.items():
            for token in base.literals(text):
                positions.setdefault(base.decimal(token), []).append(f"{address}@{token}")
    return sources, positions


def _tat_record(document, question, source_split):
    if question.get("answer_type") != "arithmetic":
        raise Reject("not_arithmetic")
    sources, positions = _tat_source_positions(document, question)
    steps, result_ref = parse_tat_derivation(
        question.get("derivation", ""), positions, question.get("facts", ())
    )
    value = base.execute(steps, sources)
    if result_ref != f"#{len(steps) - 1}" or not isinstance(value, Decimal):
        raise Reject("invalid_final_result")
    try:
        expected = Decimal(str(question["answer"]))
    except (InvalidOperation, KeyError, TypeError) as exc:
        raise Reject("invalid_answer") from exc
    tolerance = Decimal(5).scaleb(expected.as_tuple().exponent - 1)
    scale = str(question.get("scale", "")).lower()
    scored = value * 100 if scale == "percent" else value
    if abs(scored - expected) > tolerance:
        raise Reject("execution_mismatch")

    table = document["table"]["table"]
    paragraphs = [p["text"] for p in document["paragraphs"]]
    data = {
        "question": question["question"],
        "table": table,
        "text": {f"text_{i}": text for i, text in enumerate(paragraphs) if text.strip()},
    }
    messages = [
        {"role": "system", "content": base.SYSTEM},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps({"steps": steps}, ensure_ascii=False)},
    ]
    group = "TAT-QA/" + document["table"]["uid"]
    context_text = json.dumps([table, paragraphs], ensure_ascii=False)
    audit = {
        "id": question["uid"],
        "group": group,
        "source": "TAT-QA",
        "source_split": source_split,
        "program": question["derivation"],
        "steps": len(steps),
        "execution": str(value),
        "reference": str(question["answer"]),
        "scale": scale,
        "display_mapping": "fraction_to_percent" if scale == "percent" else "as_printed",
        "gold_sources": sorted({step[key].split("@")[0] for step in steps for key in ("left", "right") if "@" in step[key]}),
        "context_sha256": base.digest(context_text.encode()),
        "messages_sha256": base.digest(json.dumps(messages, ensure_ascii=False).encode()),
        "evidence_type": question.get("answer_from", "unknown"),
        "operation_types": sorted({step["op"] for step in steps}),
    }
    return {"messages": messages}, audit


def _load_json(path):
    return json.loads(Path(path).read_text())


def _norm(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _public_text_blob(cases):
    parts = []
    for case in cases:
        parts.append(case.get("question", ""))
        parts.extend(case.get("evidence", []))
    return "\n".join(_norm(part) for part in parts if part)


def _tat_public_overlap(document, public_blob):
    units = [p["text"] for p in document["paragraphs"]]
    units.extend(" ".join(map(str, row)) for row in document["table"]["table"])
    return any(len(normalized := _norm(unit)) >= 100 and normalized in public_blob for unit in units)


def _write_jsonl(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    v1 = Path(args.v1_dir)
    v1_train = _read_jsonl(v1 / "train.jsonl")
    v1_train_audit = _read_jsonl(v1 / "train_audit.jsonl")
    v1_validation = _read_jsonl(v1 / "validation.jsonl")
    v1_validation_audit = _read_jsonl(v1 / "validation_audit.jsonl")
    v1_train_groups = {row["group"] for row in v1_train_audit}
    v1_validation_groups = {row["group"] for row in v1_validation_audit}
    v1_ids = {row["id"] for row in v1_train_audit + v1_validation_audit}

    public_cases = _load_json(args.public_cases)
    excluded_public_groups = base.public_groups(public_cases)
    public_blob = _public_text_blob(public_cases)
    finqa_root = Path(args.finqa_audit)
    finqa_eval_rows = []
    for split in ("dev", "test", "private_test"):
        finqa_eval_rows.extend(_load_json(finqa_root / f"{split}.json"))
    finqa_eval_groups = {base.group(row) for row in finqa_eval_rows}
    finqa_page_hashes = {base.digest(json.dumps(
        [row["table"], row["pre_text"], row["post_text"]]
    ).encode()) for row in finqa_eval_rows}

    official = runpy.run_path(args.finqa_evaluate)
    rejected = Counter()
    conv_train, conv_dev = [], []
    with zipfile.ZipFile(args.conv_zip) as archive:
        conv_paths = {
            "train": "data/train_turn.json",
            "dev": "data/dev_turn.json",
        }
        for split, member in conv_paths.items():
            rows = json.loads(archive.read(member))
            destination = conv_train if split == "train" else conv_dev
            for row in rows:
                annotation = row["annotation"]
                if (annotation.get("turn_ind") or 0) == 0:
                    rejected[f"ConvFinQA/{split}:first_turn_duplicate"] += 1
                    continue
                try:
                    item, audit = _conv_record(row, official)
                    audit["source_split"] = f"{split}_turn"
                    group = audit["group"]
                    row_id = row["id"].rsplit("_", 1)[0]
                    prefix, year, *_ = row_id.split("/")
                    normalized_id = f"{re.sub(r'^(?:Single|Double)_', '', prefix)}/{year}/" + "/".join(row_id.split("/")[2:])
                    if group in finqa_eval_groups or group in excluded_public_groups:
                        raise Reject("evaluation_report")
                    page_hash = audit["context_sha256"]
                    if page_hash in finqa_page_hashes:
                        raise Reject("evaluation_page")
                    if normalized_id in v1_ids:
                        raise Reject("v1_source_id")
                    if split == "train" and group in v1_validation_groups:
                        raise Reject("v1_validation_group")
                    if split == "dev" and group in v1_train_groups | v1_validation_groups:
                        raise Reject("v1_group_overlap")
                    destination.append({"item": item, "audit": audit})
                    if args.pilot and len(destination) >= args.pilot:
                        break
                except (Reject, base.Reject, InvalidOperation, ArithmeticError, KeyError, ValueError) as exc:
                    rejected[f"ConvFinQA/{split}:{exc if isinstance(exc, (Reject, base.Reject)) else 'conversion_error'}"] += 1
    conv_validation_groups = {entry["audit"]["group"] for entry in conv_dev}
    kept_conv_train = []
    for entry in conv_train:
        if entry["audit"]["group"] in conv_validation_groups:
            rejected["ConvFinQA/train:dev_group_overlap"] += 1
        else:
            kept_conv_train.append(entry)
    conv_train = kept_conv_train
    if len(conv_dev) < 50 or not any(entry["audit"]["steps"] >= 3 for entry in conv_dev):
        holdout = _validation_holdout_groups(
            conv_train, v1_train_groups | v1_validation_groups | conv_validation_groups
        )
        conv_train, heldout_rows = assign_rows(conv_train, holdout)
        for entry in heldout_rows:
            entry["audit"]["source_split"] = "train_group_holdout"
        conv_dev.extend(heldout_rows)

    tat_train_raw = _load_json(args.tat_train)
    tat_dev_raw = _load_json(args.tat_dev)
    tat_train, tat_dev = [], []
    tat_dev_groups = {"TAT-QA/" + document["table"]["uid"] for document in tat_dev_raw}
    for split, documents, destination in (("train", tat_train_raw, tat_train), ("dev", tat_dev_raw, tat_dev)):
        for document in documents:
            if args.pilot and len(destination) >= args.pilot:
                break
            group = "TAT-QA/" + document["table"]["uid"]
            if _tat_public_overlap(document, public_blob):
                rejected[f"TAT-QA/{split}:evaluation_context"] += len(document["questions"])
                continue
            for question in document["questions"]:
                try:
                    item, audit = _tat_record(document, question, split)
                    if split == "train" and group in tat_dev_groups:
                        raise Reject("dev_group_overlap")
                    destination.append({"item": item, "audit": audit})
                    if args.pilot and len(destination) >= args.pilot:
                        break
                except (Reject, base.Reject, InvalidOperation, ArithmeticError, KeyError, ValueError, TypeError) as exc:
                    rejected[f"TAT-QA/{split}:{exc if isinstance(exc, (Reject, base.Reject)) else 'conversion_error'}"] += 1

    if len(tat_dev) < 50 or not any(entry["audit"]["steps"] >= 3 for entry in tat_dev):
        holdout = _validation_holdout_groups(tat_train, set())
        tat_train, heldout_rows = assign_rows(tat_train, holdout)
        for entry in heldout_rows:
            entry["audit"]["source_split"] = "train_group_holdout"
        tat_dev.extend(heldout_rows)

    new_train = conv_train + tat_train
    new_validation = conv_dev + tat_dev
    validation_groups = {entry["audit"]["group"] for entry in new_validation}
    new_train, moved_validation = assign_rows(new_train, validation_groups)
    if moved_validation:
        raise ValueError("a source group appears in both train and validation")
    v1_validation_hashes = {row["messages_sha256"] for row in v1_validation_audit}
    new_validation, duplicate_validation = dedupe_entries(new_validation, v1_validation_hashes)
    rejected["supplemental_validation:duplicate_message"] += duplicate_validation
    validation_hashes = v1_validation_hashes | {
        entry["audit"]["messages_sha256"] for entry in new_validation
    }
    v1_train_hashes = {row["messages_sha256"] for row in v1_train_audit}
    new_train, duplicate_train = dedupe_entries(
        new_train, v1_train_hashes | validation_hashes
    )
    rejected["supplemental_train:duplicate_message"] += duplicate_train
    train_items = v1_train + [entry["item"] for entry in new_train]
    train_audit = v1_train_audit + [entry["audit"] for entry in new_train]
    validation_items = v1_validation + [entry["item"] for entry in new_validation]
    validation_audit = v1_validation_audit + [entry["audit"] for entry in new_validation]
    _write_jsonl(output / "train.jsonl", train_items)
    _write_jsonl(output / "train_audit.jsonl", train_audit)
    _write_jsonl(output / "validation.jsonl", validation_items)
    _write_jsonl(output / "validation_audit.jsonl", validation_audit)

    def summary(audit_rows):
        return {
            "rows": len(audit_rows),
            "groups": len({row["group"] for row in audit_rows}),
            "steps": dict(sorted(Counter(min(row["steps"], 5) for row in audit_rows).items())),
            "sources": dict(Counter(row.get("source", "FinQA") for row in audit_rows)),
            "evidence_types": dict(Counter(row.get("evidence_type", "table+text") for row in audit_rows)),
        }

    source_revisions = {}
    for name, path in (("ConvFinQA", Path(args.conv_repo)), ("TAT-QA", Path(args.tat_repo))):
        source_revisions[name] = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    source_hashes = {
        "ConvFinQA/data.zip": base.digest(Path(args.conv_zip).read_bytes()),
        "ConvFinQA/LICENSE": base.digest((Path(args.conv_repo) / "LICENSE").read_bytes()),
        "TAT-QA/train": base.digest(Path(args.tat_train).read_bytes()),
        "TAT-QA/dev": base.digest(Path(args.tat_dev).read_bytes()),
        "TAT-QA/LICENSE": base.digest((Path(args.tat_repo) / "LICENSE").read_bytes()),
        "public_cases": base.digest(Path(args.public_cases).read_bytes()),
        "FinQA/dev": base.digest((finqa_root / "dev.json").read_bytes()),
        "FinQA/test": base.digest((finqa_root / "test.json").read_bytes()),
        "FinQA/private_test": base.digest((finqa_root / "private_test.json").read_bytes()),
    }
    manifest = {
        "sources": source_revisions,
        "source_sha256": source_hashes,
        "licenses": {
            "ConvFinQA": "MIT (repository); dataset citation retained in README",
            "TAT-QA": "CC BY 4.0 (dataset); MIT (repository code)",
        },
        "builder_sha256": base.digest(Path(__file__).read_bytes()),
        "v1_manifest_sha256": base.digest((v1 / "manifest.json").read_bytes()),
        "pilot": args.pilot or None,
        "train": summary(train_audit),
        "validation": summary(validation_audit),
        "supplemental_train": summary([entry["audit"] for entry in new_train]),
        "supplemental_validation": summary([entry["audit"] for entry in new_validation]),
        "rejected": dict(sorted(rejected.items())),
        "outputs_sha256": {
            name: base.digest((output / name).read_bytes())
            for name in ("train.jsonl", "train_audit.jsonl", "validation.jsonl", "validation_audit.jsonl")
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conv-repo", required=True)
    parser.add_argument("--conv-zip", required=True)
    parser.add_argument("--tat-repo", required=True)
    parser.add_argument("--tat-train", required=True)
    parser.add_argument("--tat-dev", required=True)
    parser.add_argument("--finqa-audit", required=True)
    parser.add_argument("--finqa-evaluate", required=True)
    parser.add_argument("--public-cases", required=True)
    parser.add_argument("--v1-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pilot", type=int, default=0, help="limit accepted rows per source/split for a dry-run")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
