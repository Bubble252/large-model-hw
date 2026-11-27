"""Build an evidence-linked bilingual pilot for the G007 holdout set."""

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import json
import re
from pathlib import Path


METRIC_NAMES = {
    "营业收入": "revenue",
    "经营活动产生的现金流量净额": "net cash from operating activities",
}
UNIT_SCALE = {"元": Decimal(1), "千元": Decimal(1000), "万元": Decimal(10000), "百万元": Decimal(1000000)}
CATEGORIES = ("basic", "cross_period", "multi_step", "anomaly")
PILOT_PER_CATEGORY = 8


def _round(value):
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _fact(report, metric):
    cells = report.get("found", {}).get(metric, [])
    if not cells:
        return None
    cell = cells[0]
    return {
        "metric": metric,
        "value": str(Decimal(cell["raw"].replace(",", "")) * UNIT_SCALE[cell["unit"]]),
        "unit": "元",
        "source_value": cell["raw"],
        "source_unit": cell["unit"],
        "page": cell["page"],
        "announcement_id": report["id"],
        "published": report["published"],
        "source_url": report["url"],
        "source_row": cell["row"],
        "pdf_sha256": report["sha256"],
    }


def _canonical_reports(rows):
    selected = {}
    candidates = Counter()
    for row in rows:
        key = (row["code"], row["year"])
        candidates[key] += 1
        quality = sum(bool(row.get("found", {}).get(metric)) for metric in METRIC_NAMES)
        prior = selected.get(key)
        prior_quality = sum(bool(prior.get("found", {}).get(metric)) for metric in METRIC_NAMES) if prior else -1
        if prior is None or quality > prior_quality or (quality == prior_quality and row["id"] < prior["id"]):
            selected[key] = row
    return selected, candidates


def _base_case(task_number, category, language, report, company, question, expected_actions, gold):
    return {
        "task_id": f"G007-P{task_number:03d}",
        "source_group": f"{report['code']}:2022-2023",
        "language": language,
        "category": category,
        "question": question,
        "ticker": report["code"],
        "company": company,
        "query_date": report["published"],
        "expected_actions": expected_actions,
        "gold": gold,
        "source_announcements": [],
    }


def _plan(mode, group, as_of, **fields):
    return {"mode": mode, "company": group["company"], "code": group["code"], "as_of": as_of, **fields}


def _pair_groups(reports, companies):
    groups = []
    for code in sorted({code for code, _ in reports}):
        prior = reports.get((code, 2022))
        current = reports.get((code, 2023))
        if prior is None or current is None:
            continue
        facts = {
            year: {metric: _fact(report, metric) for metric in METRIC_NAMES}
            for year, report in ((2022, prior), (2023, current))
        }
        if all(facts[year][metric] for year in (2022, 2023) for metric in METRIC_NAMES):
            groups.append({"code": code, "company": companies[code], "reports": {2022: prior, 2023: current},
                           "facts": facts})
    return groups


def _source_facts(group, years, metrics):
    return [group["facts"][year][metric] for year in years for metric in metrics]


def _ratio_gold(group):
    ratios = {}
    for year in (2022, 2023):
        cash = Decimal(group["facts"][year]["经营活动产生的现金流量净额"]["value"])
        revenue = Decimal(group["facts"][year]["营业收入"]["value"])
        ratios[year] = cash * 100 / revenue
    prior_pct = Decimal(_round(ratios[2022]))
    current_pct = Decimal(_round(ratios[2023]))
    return {"prior_pct": str(prior_pct), "current_pct": str(current_pct),
            "delta_pp": _round(current_pct - prior_pct)}


def _claim_value(rate, index):
    if index % 2 == 0:
        return rate, True
    claim = Decimal(rate) + Decimal("0.37")
    return _round(claim), False


def _make_category_cases(groups, category, start_number, count=PILOT_PER_CATEGORY):
    cases = []
    for index in range(count):
        group = groups[(index + (0 if category == "basic" else len(groups) // 2)) % len(groups)]
        language = "zh" if index % 2 == 0 else "en"
        metric = tuple(METRIC_NAMES)[index % 2]
        if category == "basic":
            report = group["reports"][2022 + index % 2]
            fact = group["facts"][2022 + index % 2][metric]
            if language == "zh":
                question = (f"截至{report['published']}，请核对{group['company']} {report['year']}年年报中"
                            f"{metric}的原值、单位和公告页码。")
            else:
                question = (f"As of {report['published']}, what is the reported {METRIC_NAMES[metric]} for "
                            f"ticker {group['code']} in its {report['year']} annual report? Give the value, unit, and page.")
            actions = ["resolve_company", "list_reports", "locate_table", "read_value", "verify_citation"]
            gold = {"value": fact["value"], "unit": fact["unit"], "page": fact["page"], "facts": [fact]}
            case = _base_case(start_number + index, category, language, report, group["company"], question,
                              actions, gold)
            case["source_announcements"] = [report["id"]]
            case["expected_plan"] = _plan("lookup", group, report["published"], metric=metric, year=report["year"])
        elif category == "cross_period":
            current = group["reports"][2023]
            old = group["facts"][2022][metric]
            new = group["facts"][2023][metric]
            rate = _round((Decimal(new["value"]) - Decimal(old["value"])) * 100 / abs(Decimal(old["value"])))
            claim, matches = _claim_value(rate, index)
            if language == "zh":
                question = (f"有人称{group['company']} 2023年年报的{metric}较2022年年报同比变动"
                            f"{claim}%。请用两份原年报核对这个说法是否正确，列出两年原值、复算比例和公告页码。")
            else:
                question = (f"A claim says ticker {group['code']} changed its {METRIC_NAMES[metric]} by {claim}% "
                            "from 2022 to 2023. Check the claim against both original annual reports, show both values, "
                            "the recalculated percentage change, and the cited pages.")
            actions = ["resolve_company", "list_reports", "list_reports", "locate_table", "read_value",
                       "locate_table", "read_value", "verify_citation", "verify_citation", "align_values",
                       "compute_change", "verify_citation", "verify_growth_claim"]
            gold = {"prior": old["value"], "current": new["value"], "growth_pct": rate,
                    "expected_growth_pct": rate, "claim_pct": claim, "claim_matches": matches,
                    "facts": [old, new]}
            case = _base_case(start_number + index, category, language, current, group["company"], question,
                              actions, gold)
            case["query_date"] = "2024-06-30"
            case["source_announcements"] = [group["reports"][2022]["id"], current["id"]]
            case["expected_plan"] = _plan("verify_growth", group, "2024-06-30", metrics=[metric],
                                          years=[2022, 2023], operation="relative", claimed_growth_pct=claim)
        elif category == "multi_step":
            current = group["reports"][2023]
            ratio = _ratio_gold(group)
            if language == "zh":
                question = (f"请用{group['company']} 2022和2023年原年报，分别计算经营活动现金流量净额占营业收入的比例，"
                            "再算2023年相较2022年变化了多少个百分点。请标注四个原值及页码。")
            else:
                question = (f"Using ticker {group['code']}'s original 2022 and 2023 annual reports, calculate net cash from "
                            "operating activities as a percentage of revenue for each year, then report the percentage-point "
                            "change from 2022 to 2023. Cite all four source values and pages.")
            actions = ["resolve_company", "list_reports", "list_reports", *(["locate_table", "read_value",
                       "verify_citation"] * 4), "ratio_pct", "ratio_pct", "subtract_pp"]
            gold = ratio | {"facts": _source_facts(group, (2022, 2023), tuple(METRIC_NAMES))}
            case = _base_case(start_number + index, category, language, current, group["company"], question,
                              actions, gold)
            case["query_date"] = "2024-06-30"
            case["source_announcements"] = [group["reports"][2022]["id"], current["id"]]
            case["expected_plan"] = _plan(
                "ratio_change", group, "2024-06-30",
                metrics=["营业收入", "经营活动产生的现金流量净额"], years=[2022, 2023],
                steps=[{"op": "ratio_pct", "left": "cash_2022", "right": "revenue_2022"},
                       {"op": "ratio_pct", "left": "cash_2023", "right": "revenue_2023"},
                       {"op": "subtract_pp", "left": "#1", "right": "#0"}])
        else:
            current = group["reports"][2023]
            cutoff = current["published"]
            year = 2023
            if language == "zh":
                question = (f"截至{cutoff}前一日，能否查到{group['company']} {year}年年报中的{metric}？"
                            "如果当时还未公开，请说明当前缺少的材料。")
            else:
                question = (f"As of the day before {cutoff}, was ticker {group['code']}'s {year} annual report available "
                            f"to verify {METRIC_NAMES[metric]}? If it was not yet available, state what evidence is missing.")
            actions = ["resolve_company", "list_reports"]
            gold = {"stop_reason": "未找到该期年报", "visible_announcement_ids": [], "facts": []}
            case = _base_case(start_number + index, category, language, current, group["company"], question,
                              actions, gold)
            from datetime import date, timedelta
            case["query_date"] = (date.fromisoformat(cutoff) - timedelta(days=1)).isoformat()
            case["source_announcements"] = [current["id"]]
            case["expected_plan"] = _plan("lookup", group, case["query_date"], metric=metric, year=year)
        cases.append(case)
    return cases


def build_cases(rows, companies, counts):
    reports, _ = _canonical_reports(rows)
    groups = _pair_groups(reports, companies)
    if len(groups) < max(counts.values()):
        raise ValueError(f"need at least {max(counts.values())} fully verified issuer-year pairs, found {len(groups)}")
    cases, start = [], 1
    for category in CATEGORIES:
        cases.extend(_make_category_cases(groups, category, start, counts[category]))
        start += counts[category]
    return cases


def build_pilot_cases(rows, companies):
    return build_cases(rows, companies, {category: PILOT_PER_CATEGORY for category in CATEGORIES})


def _summary_text(text):
    head = re.sub(r"\s+", "", "".join(text.split("\f")[:2]))
    return "年度报告摘要" in head or "半年度报告摘要" in head or "季度报告摘要" in head


def _omitted_report_ids(inventory, read_text):
    """同一期重复公告里，排除摘要页和内容完全相同的副本。"""
    groups = {}
    for row in inventory:
        for report in row.get("reports", []):
            groups.setdefault((row["code"], row["year"]), []).append(report)
    omitted = set()
    for reports in groups.values():
        if len(reports) < 2:
            continue
        unique, digests = [], set()
        for report in reports:
            digest = report.get("sha256") or report["id"]
            if digest in digests:
                continue
            digests.add(digest)
            unique.append(report)
        full = []
        for report in unique:
            try:
                summary = _summary_text(read_text(report))
            except (OSError, KeyError, TypeError):
                summary = False
            if not summary:
                full.append(report)
        kept = {report["id"] for report in (full or unique)}
        omitted.update(report["id"] for report in reports if report["id"] not in kept)
    return omitted


def load_parser_audit(source_dirs):
    records = {}
    companies = {}
    for directory in source_dirs:
        inventory = json.loads((directory / "inventory.json").read_text(encoding="utf-8"))
        catalog = json.loads((directory / "companies.json").read_text(encoding="utf-8"))
        audit = json.loads((directory / "parser_audit.json").read_text(encoding="utf-8"))
        companies.update({row["code"]: row["zwjc"] for row in catalog})
        report_lookup = {(row["code"], row["year"], report["id"]): report
                         for row in inventory for report in row.get("reports", [])}
        omitted = _omitted_report_ids(inventory, lambda report: (
            directory / report["text"]).read_text(encoding="utf-8"))
        for row in audit:
            if row["id"] in omitted:
                continue
            report = report_lookup.get((row["code"], row["year"], row["id"]))
            if report is None:
                continue
            records.setdefault(row["code"], []).append(row | {
                "id": report["id"], "published": report["published"], "url": report["url"],
                "sha256": report["sha256"],
            })
    return [row for group in records.values() for row in group], companies


def write_pilot(source_dirs, output, counts=None):
    counts = counts or {category: PILOT_PER_CATEGORY for category in CATEGORIES}
    rows, companies = load_parser_audit(source_dirs)
    cases = build_cases(rows, companies, counts)
    reports, _ = _canonical_reports(rows)
    groups = _pair_groups(reports, companies)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    output.write_text(content, encoding="utf-8")
    actual = {category: sum(case["category"] == category for case in cases) for category in CATEGORIES}
    used = {}
    for case in cases:
        used.setdefault(case["source_group"], []).append(case["category"])
    manifest = {"version": f"g007-{output.stem}", "count": len(cases), "counts": actual,
                "languages": {language: sum(case["language"] == language for case in cases)
                              for language in ("zh", "en")},
                "groups": {"available": len(groups), "used": len(used),
                           "max_cases_per_group": max(len(v) for v in used.values())}}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", default="8,8,8,8",
                        help="basic,cross_period,multi_step,anomaly case counts")
    args = parser.parse_args()
    counts = dict(zip(CATEGORIES, (int(part) for part in args.counts.split(","))))
    print(json.dumps(write_pilot(args.sources, args.output, counts), ensure_ascii=False))


if __name__ == "__main__":
    main()
