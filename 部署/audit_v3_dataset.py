"""Audit v3 trajectory SFT data: quotas, isolation, duplicates, structure, gold hashes."""

import argparse
import json
import pathlib
from collections import Counter

LANGUAGES = ("zh", "en")
CATEGORIES = ("basic", "cross_period", "multi_step", "anomaly")
SHAPES = ("plan", "plan_negative", "trajectory")
CATEGORY_QUOTA = {
    "zh": {"basic": 125, "cross_period": 125, "multi_step": 125, "anomaly": 125},
    "en": {"basic": 10, "cross_period": 20, "multi_step": 20, "anomaly": 50},
}
SHAPE_QUOTA = {
    "zh": {"plan": 175, "plan_negative": 150, "trajectory": 175},
    "en": {"plan": 35, "plan_negative": 30, "trajectory": 35},
}
ROW_QUOTA = {
    "zh": {"plan": 500, "answer": 325},
    "en": {"plan": 100, "answer": 65},
}
REQUIRED_META = ("language", "category", "shape", "case_id", "row_kind", "source_group",
                 "announcement_ids", "gold_sha256", "receipts_sha256", "tool_commit")


def load_rows(paths):
    rows = []
    for path in paths:
        with pathlib.Path(path).open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source if line.strip())
    return rows


def g007_references(path):
    groups, announcements = set(), set()
    for row in load_rows([path]):
        if row.get("source_group"):
            groups.add(row["source_group"])
        announcements.update(str(item) for item in row.get("source_announcements", []))
    return groups, announcements


def assistant_texts(row):
    return [message.get("content", "") for message in row.get("messages", [])
            if message.get("role") == "assistant"]


def audit(rows, excluded_groups=(), excluded_announcements=(), partial=False):
    errors = []
    ids, questions = set(), {}
    case_ids, case_meta = set(), {}
    languages, categories, shapes, row_kinds = Counter(), Counter(), Counter(), Counter()
    plan_rows, answer_rows = set(), set()
    for row in rows:
        sample_id = row.get("id")
        if not sample_id:
            errors.append("缺少 id")
            continue
        if sample_id in ids:
            errors.append(f"{sample_id}: id 重复")
        ids.add(sample_id)

        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            errors.append(f"{sample_id}: messages 少于 3 条")
            continue
        if [m.get("role") for m in messages[:2]] != ["system", "user"]:
            errors.append(f"{sample_id}: 前两条必须是 system/user")
        assistants = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
        if len(assistants) not in (1, 2):
            errors.append(f"{sample_id}: assistant 消息必须为 1 或 2 条，实际 {len(assistants)}")
        else:
            for index in assistants:
                try:
                    json.loads(messages[index].get("content") or "")
                except json.JSONDecodeError:
                    errors.append(f"{sample_id}: assistant[{index}] 不是合法 JSON")
            first, last = assistants[0], assistants[-1]
            if any(message.get("role") == "user" for message in messages[first + 1:last]):
                errors.append(f"{sample_id}: 两条 assistant 之间不应出现 user 消息")
            if any(message.get("role") == "tool" for message in messages[last + 1:]):
                errors.append(f"{sample_id}: 最后一条 assistant 之后不应再有工具消息")

        question = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        if question in questions:
            errors.append(f"{sample_id}: 问题文本与 {questions[question]} 重复")
        questions[question] = sample_id

        meta = row.get("meta") or {}
        missing = [field for field in REQUIRED_META if not meta.get(field)]
        if missing:
            errors.append(f"{sample_id}: meta 缺少 {','.join(missing)}")
            continue
        language, category, shape = meta["language"], meta["category"], meta["shape"]
        case_id, row_kind = meta["case_id"], meta["row_kind"]
        if language not in LANGUAGES:
            errors.append(f"{sample_id}: 未知语言 {language}")
        if category not in CATEGORIES:
            errors.append(f"{sample_id}: 未知题型 {category}")
        if shape not in SHAPES:
            errors.append(f"{sample_id}: 未知形态 {shape}")
        if row_kind not in ("plan", "answer"):
            errors.append(f"{sample_id}: 未知 row_kind {row_kind}")
        if language == "en" and meta.get("translation") not in ("native", "manual"):
            errors.append(f"{sample_id}: 英文样本必须标记 translation=native/manual")
        if row_kind == "plan":
            if len(assistants) != 1:
                errors.append(f"{sample_id}: 计划行只能有 1 条 assistant")
            if case_id in plan_rows:
                errors.append(f"{sample_id}: 案例 {case_id} 有重复计划行")
            plan_rows.add(case_id)
            if assistants:
                try:
                    plan = json.loads(messages[assistants[0]].get("content") or "")
                except json.JSONDecodeError:
                    plan = None
                if not isinstance(plan, dict) or "mode" not in plan:
                    errors.append(f"{sample_id}: 计划行 assistant 不是计划 JSON")
        elif row_kind == "answer":
            if len(assistants) != 1:
                errors.append(f"{sample_id}: 答案行只能有 1 条 assistant")
            if case_id in answer_rows:
                errors.append(f"{sample_id}: 案例 {case_id} 有重复答案行")
            answer_rows.add(case_id)
            try:
                payload = json.loads(messages[1].get("content") or "")
            except json.JSONDecodeError:
                errors.append(f"{sample_id}: 单轮答案样本的 user 必须是 JSON")
            else:
                if not isinstance(payload, dict) or "question" not in payload:
                    errors.append(f"{sample_id}: 答案样本缺少 question")
                elif not any(key in payload for key in ("values", "calculations", "original_report", "gap")):
                    errors.append(f"{sample_id}: 答案样本没有工具回执字段")
            if assistants:
                try:
                    answer = json.loads(messages[assistants[0]].get("content") or "")
                except json.JSONDecodeError:
                    answer = None
                if isinstance(answer, dict) and "mode" in answer:
                    errors.append(f"{sample_id}: 答案行 assistant 不应是计划 JSON")
                if shape == "trajectory" and isinstance(answer, dict):
                    filled = ("original", "corrected", "delta", "growth",
                              "prior_pct", "current_pct", "delta_pp")
                    if not any(answer.get(key) not in (None, [], {}) for key in filled):
                        errors.append(f"{sample_id}: trajectory 答案不应全空")
        key = (language, category, shape)
        if case_id in case_meta and case_meta[case_id] != key:
            errors.append(f"{sample_id}: 案例 {case_id} 的 language/category/shape 不一致")
        else:
            case_meta[case_id] = key
        if case_id not in case_ids:
            case_ids.add(case_id)
            languages[language] += 1
            categories[(language, category)] += 1
            shapes[(language, shape)] += 1
        row_kinds[(language, row_kind)] += 1
        if meta["source_group"] in excluded_groups:
            errors.append(f"{sample_id}: source_group {meta['source_group']} 与 G007 重叠")
        overlap = set(str(item) for item in meta["announcement_ids"]) & set(excluded_announcements)
        if overlap:
            errors.append(f"{sample_id}: 公告 {','.join(sorted(overlap))} 与 G007 重叠")
    for case_id, (language, category, shape) in case_meta.items():
        if case_id not in plan_rows:
            errors.append(f"{case_id}: 缺少计划行")
        if shape == "plan" and case_id in answer_rows:
            errors.append(f"{case_id}: 仅计划案例不应有答案行")
        if shape != "plan" and case_id not in answer_rows:
            errors.append(f"{case_id}: 需要一条答案行")

    report = {
        "count": len(rows),
        "cases": len(case_ids),
        "languages": dict(languages),
        "categories": {f"{lang}:{cat}": count for (lang, cat), count in sorted(categories.items())},
        "shapes": {f"{lang}:{shape}": count for (lang, shape), count in sorted(shapes.items())},
        "rows": {f"{lang}:{kind}": count for (lang, kind), count in sorted(row_kinds.items())},
        "errors": errors,
    }
    if not partial:
        for language in LANGUAGES:
            for category, quota in CATEGORY_QUOTA[language].items():
                if categories[(language, category)] != quota:
                    errors.append(f"配额不符 {language}:{category} 期望 {quota} 实际 {categories[(language, category)]}")
            for shape, quota in SHAPE_QUOTA[language].items():
                if shapes[(language, shape)] != quota:
                    errors.append(f"配额不符 {language}:{shape} 期望 {quota} 实际 {shapes[(language, shape)]}")
            for kind, quota in ROW_QUOTA[language].items():
                if row_kinds[(language, kind)] != quota:
                    errors.append(f"行数不符 {language}:{kind} 期望 {quota} 实际 {row_kinds[(language, kind)]}")
    report["passed"] = not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=pathlib.Path, action="append", required=True)
    parser.add_argument("--g007", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--partial", action="store_true", help="只报告计数，不校验完整配额")
    args = parser.parse_args()
    groups, announcements = g007_references(args.g007)
    report = audit(load_rows(args.data), groups, announcements, partial=args.partial)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
