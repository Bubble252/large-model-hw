from decimal import Decimal

from 部署.build_g007_holdout import build_cases, build_pilot_cases


TRADITIONAL_CHARS = set("請報單頁碼營經現淨額較變動復標註兩這個說對確計佔與為還開關稱應該數據間題總結論證屬實際發轉換點準認錯誤調訂")


def _source_fixture():
    rows = []
    companies = {}
    codes = [f"600{i:03}" for i in range(10)]
    for index, code in enumerate(codes):
        companies[code] = f"测试公司{index}"
        for year in (2022, 2023):
            revenue = str(1000 + index * 100 + (year - 2022) * 200)
            cash = str(300 + index * 20 + (year - 2022) * 100)
            rows.append({
                "code": code,
                "year": year,
                "id": f"{code}-{year}",
                "published": f"{year + 1}-03-28",
                "url": f"https://example.test/{code}/{year}.pdf",
                "sha256": f"sha-{code}-{year}",
                "found": {
                    "营业收入": [{"page": 5, "raw": revenue, "unit": "元", "row": f"营业收入 {revenue}"}],
                    "经营活动产生的现金流量净额": [{"page": 5, "raw": cash, "unit": "元", "row": f"现金流 {cash}"}],
                },
            })
    return rows, companies


def test_pilot_has_four_balanced_bilingual_categories_with_unique_tasks():
    rows, companies = _source_fixture()

    cases = build_pilot_cases(rows, companies)

    assert len(cases) == 32
    assert len({case["task_id"] for case in cases}) == 32
    assert len({case["question"] for case in cases}) == 32
    assert {category: sum(case["category"] == category for case in cases) for category in {
        "basic", "cross_period", "multi_step", "anomaly"
    }} == {"basic": 8, "cross_period": 8, "multi_step": 8, "anomaly": 8}
    assert {category: {case["language"] for case in cases if case["category"] == category}
            for category in {"basic", "cross_period", "multi_step", "anomaly"}} == {
        category: {"zh", "en"} for category in {"basic", "cross_period", "multi_step", "anomaly"}
    }
    assert all(sum(case["language"] == language for case in cases if case["category"] == category) == 4
               for category in {"basic", "cross_period", "multi_step", "anomaly"}
               for language in {"zh", "en"})


def test_growth_claim_labels_and_ratio_gold_are_calculated_from_original_values():
    rows, companies = _source_fixture()

    cases = build_pilot_cases(rows, companies)

    growth = next(case for case in cases if case["category"] == "cross_period")
    assert Decimal(growth["gold"]["growth_pct"]) == Decimal(growth["gold"]["expected_growth_pct"])
    ratio = next(case for case in cases if case["category"] == "multi_step")
    assert Decimal(ratio["gold"]["delta_pp"]) == (
        Decimal(ratio["gold"]["current_pct"]) - Decimal(ratio["gold"]["prior_pct"])
    ).quantize(Decimal("0.01"))


def test_duplicate_report_versions_collapse_to_one_evidence_record():
    rows, companies = _source_fixture()
    original = build_pilot_cases(rows, companies)
    rows.append(rows[0] | {"id": "duplicate-copy"})

    cases = build_pilot_cases(rows, companies)

    assert cases == original


def test_chinese_pilot_questions_use_simplified_characters():
    rows, companies = _source_fixture()

    cases = build_pilot_cases(rows, companies)

    bad = [(case["task_id"], "".join(sorted(set(case["question"]) & TRADITIONAL_CHARS)))
           for case in cases if case["language"] == "zh" and set(case["question"]) & TRADITIONAL_CHARS]
    assert bad == []


def test_formal_counts_cap_one_case_per_category_per_group():
    rows, companies = _source_fixture()

    cases = build_cases(rows, companies, {"basic": 4, "cross_period": 6, "multi_step": 6, "anomaly": 4})

    assert len(cases) == 20
    grouped = {}
    for case in cases:
        grouped.setdefault(case["source_group"], []).append(case["category"])
    assert max(len(value) for value in grouped.values()) <= 4
    assert all(len(value) == len(set(value)) for value in grouped.values())


def test_duplicate_inventory_reports_drop_summary_and_identical_copies():
    from 部署.build_g007_holdout import _omitted_report_ids

    texts = {
        "summary": "公司代码：600309\n2022 年年度报告摘要\n第一节 重要提示",
        "full": "2022 年年度报告\n公司代码：600309",
        "copy": "2022 年年度报告\n公司代码：600309",
        "a": "2022 年年度报告\n公司代码：601899",
        "a2": "2022 年年度报告\n公司代码：601899",
    }
    inventory = [
        {"code": "600309", "year": 2022, "reports": [
            {"id": "summary", "sha256": "s1", "text": "summary.txt"},
            {"id": "full", "sha256": "s2", "text": "full.txt"},
            {"id": "copy", "sha256": "s2", "text": "copy.txt"},
        ]},
        {"code": "601899", "year": 2022, "reports": [
            {"id": "a", "sha256": "x", "text": "a.txt"},
            {"id": "a2", "sha256": "x", "text": "a2.txt"},
        ]},
        {"code": "600000", "year": 2022, "reports": [
            {"id": "only", "sha256": "y", "text": "only.txt"},
        ]},
    ]
    texts["only"] = "2022 年年度报告\n公司代码：600000"

    omitted = _omitted_report_ids(inventory, lambda report: texts[report["id"]])

    assert omitted == {"summary", "copy", "a2"}


def test_frozen_snapshot_drops_summary_and_identical_reports(tmp_path):
    import json
    from datetime import date

    from 部署.eval_g007_holdout import MultiSnapshot

    directory = tmp_path / "snap"
    directory.mkdir()
    texts = {
        "summary": "公司代码：600309\n2022 年年度报告摘要",
        "full": "2022 年年度报告\n公司代码：600309",
        "copy": "2022 年年度报告\n公司代码：600309",
        "current": "2023 年年度报告\n公司代码：600309",
    }
    for report_id, text in texts.items():
        (directory / f"{report_id}.txt").write_text(text, encoding="utf-8")
    (directory / "companies.json").write_text(json.dumps([
        {"code": "600309", "zwjc": "万华化学"},
    ]), encoding="utf-8")
    reports = [
        {"id": "summary", "code": "600309", "year": 2022, "published": "2023-03-21",
         "kind": "original", "title": "万华化学2022年年度报告", "url": "u", "sha256": "s1",
         "text": "summary.txt"},
        {"id": "full", "code": "600309", "year": 2022, "published": "2023-03-21",
         "kind": "original", "title": "万华化学2022年年度报告", "url": "u", "sha256": "s2",
         "text": "full.txt"},
        {"id": "copy", "code": "600309", "year": 2022, "published": "2023-03-21",
         "kind": "original", "title": "万华化学2022年年度报告", "url": "u", "sha256": "s2",
         "text": "copy.txt"},
    ]
    current = {"id": "current", "code": "600309", "year": 2023, "published": "2024-03-19",
               "kind": "original", "title": "万华化学2023年年度报告", "url": "u", "sha256": "s3",
               "text": "current.txt"}
    inventory = [
        {"code": "600309", "year": 2022, "cutoff": "2024-06-30", "reports": reports},
        {"code": "600309", "year": 2023, "cutoff": "2024-06-30", "reports": [current]},
    ]
    (directory / "inventory.json").write_text(json.dumps(inventory), encoding="utf-8")

    snapshot = MultiSnapshot([directory])

    assert [report.id for report in snapshot.reports("600309", 2022, date(2024, 6, 30))] == ["full"]
    assert [report.id for report in snapshot.reports("600309", 2023, date(2024, 6, 30))] == ["current"]
