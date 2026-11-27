"""Score the filing-plan node alone against a frozen chat-format validation set.

This runner deliberately does not start the workbench or call filing tools. It
answers one question: did the model select the right company, period, metric,
operation and intermediate steps? Use it as a fast diagnostic before the full
G007 end-to-end run.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import time

from openai import OpenAI


PLAN_KEYS = ("mode", "company", "code", "as_of", "metric", "year", "metrics", "years", "operation",
             "claimed_growth_pct", "steps")
STEP_KEYS = ("op", "left", "right")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_json(content):
    content = (content or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced.group(1)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start:end + 1])
        raise


def _decimal_equal(actual, expected, tolerance="0.0001"):
    if actual is None or expected is None:
        return actual is expected
    try:
        return abs(Decimal(str(actual)) - Decimal(str(expected))) <= Decimal(tolerance)
    except (InvalidOperation, ValueError):
        return False


def _company_matches(actual, expected):
    value = re.sub(r"\s+", "", str(actual or "")).casefold()
    wanted = {re.sub(r"\s+", "", str(expected.get("company") or "")).casefold(),
              re.sub(r"\s+", "", str(expected.get("code") or "")).casefold()}
    return value in wanted


def _steps(value):
    return [{key: step.get(key) for key in STEP_KEYS} for step in (value or [])]


def score_plan(expected, actual):
    """Return (correct, errors) for the fields that the plan node must decide."""
    errors = []
    mode = expected.get("mode")
    if actual.get("mode") != mode:
        errors.append("mode")
    if actual.get("code") != expected.get("code"):
        errors.append("code")
    if not _company_matches(actual.get("company"), expected):
        errors.append("company")
    if str(actual.get("as_of")) != str(expected.get("as_of")):
        errors.append("as_of")

    if mode in ("lookup", "correction"):
        if actual.get("metric") != expected.get("metric"):
            errors.append("metric")
        if actual.get("year") != expected.get("year"):
            errors.append("year")
    elif mode in ("growth", "verify_growth"):
        if sorted(actual.get("metrics") or []) != sorted(expected.get("metrics") or []):
            errors.append("metrics")
        if actual.get("years") != expected.get("years"):
            errors.append("years")
        if actual.get("operation") != expected.get("operation"):
            errors.append("operation")
        if mode == "verify_growth":
            if not _decimal_equal(actual.get("claimed_growth_pct"), expected.get("claimed_growth_pct")):
                errors.append("claimed_growth_pct")
        elif actual.get("claimed_growth_pct") is not None:
            errors.append("claimed_growth_pct_unexpected")
    elif mode == "ratio_change":
        if actual.get("years") != expected.get("years"):
            errors.append("years")
        if _steps(actual.get("steps")) != _steps(expected.get("steps")):
            errors.append("steps")
    else:
        errors.append("unknown_mode")
    return not errors, errors


def load_cases(path):
    cases = []
    for index, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages") or []
        if len(messages) < 3:
            raise ValueError(f"第 {index} 行缺少 system/user/assistant 消息")
        cases.append({
            "case_id": f"plan-{index:03d}",
            "system": messages[0]["content"],
            "user": messages[1]["content"],
            "expected": parse_json(messages[2]["content"]),
        })
    return cases


def _usage(resp):
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(mode="json")
    return dict(usage)


def request_plan(client, model, case, args):
    messages = [{"role": "system", "content": case["system"]}, {"role": "user", "content": case["user"]}]
    last_error = ""
    for attempt in range(2):
        started = time.monotonic()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        elapsed = time.monotonic() - started
        content = resp.choices[0].message.content or ""
        try:
            return parse_json(content), content, elapsed, _usage(resp), attempt
        except json.JSONDecodeError as exc:
            last_error = f"JSON 解析失败：{exc}"
            messages += [
                {"role": "assistant", "content": content},
                {"role": "user", "content": f"上面的输出不是合法 JSON：{exc}。只输出一个 JSON 对象，不要代码块或解释。"},
            ]
    raise ValueError(last_error)


def summarize(cases, results, config):
    by_mode = defaultdict(lambda: {"total": 0, "correct": 0})
    by_company = defaultdict(lambda: {"total": 0, "correct": 0})
    errors = Counter()
    for case, result in zip(cases, results):
        mode = case["expected"].get("mode", "unknown")
        company = case["expected"].get("company", "unknown")
        for bucket in (by_mode[mode], by_company[company]):
            bucket["total"] += 1
            bucket["correct"] += int(result["score"]["correct"])
        errors.update(result["score"]["errors"])
    total = len(results)
    correct = sum(int(row["score"]["correct"]) for row in results)
    return {
        "config": config,
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 6) if total else None,
        "by_mode": {key: {**value, "accuracy": round(value["correct"] / value["total"], 6)}
                    for key, value in sorted(by_mode.items())},
        "by_company": {key: {**value, "accuracy": round(value["correct"] / value["total"], 6)}
                       for key, value in sorted(by_company.items())},
        "field_errors": dict(errors.most_common()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/g006-sft/chinese/validation.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:18656/v1")
    parser.add_argument("--model", default="qwen38-smoke")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=6006)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--case", action="append", help="只跑指定 case_id")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="覆盖同目录已有逐题结果")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    config = {"dataset": str(args.dataset), "dataset_sha256": dataset_sha256, "model": args.model,
              "temperature": args.temperature, "seed": args.seed, "max_tokens": args.max_tokens,
              "mode": "score_only" if args.score_only else "run"}
    config_path = args.output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        parser.error("输出目录的题库或配置发生变化；请换新目录，避免混跑")
    write_json(config_path, config)

    all_cases = load_cases(args.dataset)
    wanted = set(args.case or [])
    cases = [case for case in all_cases if not wanted or case["case_id"] in wanted]
    if wanted and {case["case_id"] for case in cases} != wanted:
        parser.error("指定的 case_id 不在数据集中")

    client = None
    if not args.score_only:
        if not args.url:
            parser.error("运行案例需要 --url")
        client = OpenAI(api_key="local", base_url=args.url, timeout=args.timeout, max_retries=0)

    results = []
    for case in cases:
        path = args.output / f"{case['case_id']}.json"
        if path.exists() and not args.force and not args.score_only:
            result = read_json(path)
        elif args.score_only:
            if not path.exists():
                continue
            result = read_json(path)
        else:
            actual, raw, elapsed, usage, attempts = request_plan(client, args.model, case, args)
            correct, errors = score_plan(case["expected"], actual)
            result = {"case_id": case["case_id"], "expected": case["expected"], "actual": actual,
                      "raw": raw, "elapsed_seconds": round(elapsed, 3), "usage": usage,
                      "attempts": attempts + 1, "score": {"correct": correct, "errors": errors},
                      "finished_at": datetime.now(timezone.utc).isoformat()}
            write_json(path, result)
        results.append(result)
        score = result["score"]
        print(f"{case['case_id']} {case['expected'].get('mode')} "
              f"{'PASS' if score['correct'] else 'FAIL ' + ','.join(score['errors'])}", flush=True)

    summary = summarize(cases, results, config)
    write_json(args.output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("total", "correct", "accuracy", "field_errors")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
