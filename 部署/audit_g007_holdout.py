"""Audit a G007 holdout file and freeze its checksum when every check passes."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

TRADITIONAL = set("請報單頁碼營經現淨額較變動復標註兩這個說對確計佔與為還開關稱應該數據間題總結論證屬實際發轉換點準認錯誤調訂")


def load_inventory(directories):
    reports = {}
    for directory in directories:
        for row in json.loads((directory / "inventory.json").read_text(encoding="utf-8")):
            for report in row["reports"]:
                reports[report["id"]] = report
    return reports


def quantize(value):
    return Decimal(str(value)).quantize(Decimal("0.01"))


def audit(cases, inventory, expected_counts, excluded):
    errors = []
    if len(cases) != sum(expected_counts.values()):
        errors.append(f"count {len(cases)} != {sum(expected_counts.values())}")
    counts = Counter(case["category"] for case in cases)
    if dict(counts) != expected_counts:
        errors.append(f"category counts {dict(counts)} != {expected_counts}")
    languages = Counter(case["language"] for case in cases)
    if languages["zh"] != languages["en"]:
        errors.append(f"language imbalance {dict(languages)}")
    if len({case["task_id"] for case in cases}) != len(cases):
        errors.append("duplicate task_id")
    if len({case["question"] for case in cases}) != len(cases):
        errors.append("duplicate question")
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["source_group"]].append(case["category"])
        if case["language"] == "zh" and set(case["question"]) & TRADITIONAL:
            errors.append(f"{case['task_id']} traditional characters")
        if not case.get("expected_plan"):
            errors.append(f"{case['task_id']} missing expected_plan")
        if not case["source_announcements"]:
            errors.append(f"{case['task_id']} missing source announcements")
        if case["ticker"] in excluded:
            errors.append(f"{case['task_id']} ticker {case['ticker']} is in a training split")
        for announcement in case["source_announcements"]:
            if announcement not in inventory:
                errors.append(f"{case['task_id']} unknown announcement {announcement}")
        for fact in case["gold"].get("facts") or []:
            if not {"page", "announcement_id", "pdf_sha256", "metric", "value", "unit"} <= set(fact):
                errors.append(f"{case['task_id']} incomplete fact")
            elif inventory.get(fact["announcement_id"], {}).get("sha256") != fact["pdf_sha256"]:
                errors.append(f"{case['task_id']} fact hash mismatch")
        gold = case["gold"]
        if case["category"] == "cross_period":
            prior, current = Decimal(gold["prior"]), Decimal(gold["current"])
            recomputed = (current - prior) * 100 / abs(prior)
            if abs(recomputed - Decimal(gold["growth_pct"])) > Decimal("0.01"):
                errors.append(f"{case['task_id']} growth mismatch")
            if str(quantize(gold["growth_pct"])) != str(Decimal(gold["expected_growth_pct"]).quantize(Decimal("0.01"))):
                errors.append(f"{case['task_id']} expected growth mismatch")
        if case["category"] == "multi_step":
            delta = Decimal(gold["current_pct"]) - Decimal(gold["prior_pct"])
            if abs(delta - Decimal(gold["delta_pp"])) > Decimal("0.01"):
                errors.append(f"{case['task_id']} ratio delta mismatch")
        if case["category"] != "anomaly" and case["query_date"] < max(
                fact["published"] for fact in gold.get("facts") or []):
            errors.append(f"{case['task_id']} query date precedes evidence")
    for group, categories in grouped.items():
        if len(categories) > 4:
            errors.append(f"group {group} has {len(categories)} cases")
        if len(categories) != len(set(categories)):
            errors.append(f"group {group} repeats a category")
    return dict(count=len(cases), counts=dict(counts), languages=dict(languages),
                groups=len(grouped), max_cases_per_group=max((len(v) for v in grouped.values()), default=0),
                errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sources", type=Path, action="append", required=True)
    parser.add_argument("--counts", default="48,84,96,72")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--freeze", type=Path, help="write an audit manifest next to the dataset")
    args = parser.parse_args()
    keys = ("basic", "cross_period", "multi_step", "anomaly")
    expected = dict(zip(keys, (int(part) for part in args.counts.split(","))))
    excluded = {code.strip() for code in args.exclude.split(",") if code.strip()}
    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = audit(cases, load_inventory(args.sources), expected, excluded)
    result["dataset_sha256"] = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["errors"]:
        raise SystemExit(1)
    if args.freeze:
        args.freeze.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
