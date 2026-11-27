from datetime import date

import pytest

from advisor.contracts import ResearchRequest
from advisor.skills.research.filing_source import CNInfo, Report
from advisor.skills.research.filing_tables import METRICS
from advisor.skills.research import filing_source
from tests.fakes import FakeLLM


@pytest.mark.parametrize("mode,cutoff,failure,expected", [
    ("correction", "2025-05-30", "", "下降 2.00 个百分点"),
    ("lookup", "2025-03-20", "", "未找到该期年报"),
    ("lookup", "2025-05-30", "mode", "模型判断的题型与问题不一致"),
    ("correction", "2025-05-30", "mode", "模型判断的题型与问题不一致"),
    ("correction", "2025-05-30", "company", "未唯一匹配证券代码"),
    ("correction", "2025-05-30", "budget", "达到财报工具步数上限 1"),
])
def test_filing_request_through_research_entry(service, repo, monkeypatch, mode, cutoff, failure, expected):
    code = "600999"
    metric = next(iter(METRICS))
    original = Report(id="1", code=code, year=2024, published=date(2025, 3, 21),
                      kind="original", title="2024年年度报告", url=filing_source.STATIC + "old")
    correction = Report(id="2", code=code, year=2024, published=date(2025, 5, 30),
                        kind="correction", title="2024年年度报告更正公告", url=filing_source.STATIC + "new")
    heading = "一、主要会计数据和财务指标\n"
    table = f"2024 年    2023 年\n{metric}    {{}}%    3%\n"
    pages = {
        "1": heading + table.format("9.00"),
        "2": "2025年3月21日披露《2024年年度报告》。\n" + heading
             + "更正前：\n" + table.format("9.00") + "更正后：\n" + table.format("7.00"),
    }
    monkeypatch.setattr(CNInfo, "companies", lambda self: [
        {"code": "600998" if failure == "company" else code, "zwjc": "示例酒业"}
    ])
    if failure == "budget":
        monkeypatch.setattr("advisor.graph.filing_review.MAX_TOOL_STEPS", 1)
    monkeypatch.setattr(CNInfo, "reports", lambda self, code, year, as_of: [
        r for r in (original, correction) if r.code == code and r.year == year and r.published <= as_of
    ])
    monkeypatch.setattr(CNInfo, "pages", lambda self, report: (report.id, [pages[report.id]]))

    def fake_json(self, role, system, user, schema):
        if schema.__name__ == "FilingPlan":
            wrong = "lookup" if mode == "correction" else "correction"
            return schema(mode=wrong if failure == "mode" else mode, company="示例酒业",
                          code=code, metric=metric, year=2024, as_of=cutoff), 20
        if schema.__name__ == "FilingAnswer":
            return (schema(original="9.00", corrected="7.00", delta="-2.00")
                    if mode == "correction" and not failure else schema()), 20
        return existing(self, role, system, user, schema)

    existing = FakeLLM.json
    monkeypatch.setattr(FakeLLM, "json", fake_json)
    year, month, day = cutoff.split("-")
    prefix = "截止到" if mode == "lookup" else "截至"
    task_id = service.start(ResearchRequest(
        question=f"{prefix} {year} 年 {int(month)} 月 {int(day)} 日，"
                 f"示例酒业 2024 年报{metric}{'更正了多少' if mode == 'correction' else '是多少'}？",
        ticker=code, as_of=date(2026, 11, 24)), background=False)
    task = repo.get_task(task_id)
    assert task["status"] == "done", task.get("error")
    dossier = repo.get_dossier(code)
    assert dossier.as_of.isoformat() == cutoff
    assert expected in dossier.summary
    trace = repo.list_working(task_id)
    steps = sorted((r["data"] for r in trace if r["kind"] == "filing_tool"), key=lambda step: step["step"])
    limits = next(r["data"] for r in trace if r["kind"] == "filing_run")
    assert limits["tool_steps"] == len(steps)
    assert limits["max_tool_steps"] == (1 if failure == "budget" else 12)
    assert limits["max_retries_per_tool"] == 2
    if failure:
        assert len(steps) == (0 if failure == "mode" else 1)
        assert dossier.status == "partial"
        return
    names = [r["tool"] for r in steps]
    assert names[:2] == ["filings.resolve_company", "filings.list_reports"]
    if mode == "correction":
        assert len(steps) == 12
        assert names[2:4] == ["filings.resolve_correction", "filings.locate_table"]
        assert steps[3]["args"]["report_id"] == steps[1]["result"]["reports"][0]["id"]
        assert steps[4]["args"]["location_id"] == steps[3]["result"]["location_id"]
        assert dossier.status == "committed"
    else:
        assert len(steps) == 2 and steps[-1]["result"]["reports"] == []
        assert dossier.status == "partial"


@pytest.mark.parametrize("claimed", [None, "25.00", "30.00"])
def test_cross_period_growth_through_research_entry(service, repo, monkeypatch, claimed):
    code = "600998"
    years = [2022, 2023]
    revenue = "营业收入"
    cash = "经营活动产生的现金流量净额"
    metrics = [revenue] if claimed else [revenue, cash]
    rows = {
        2022: "营业收入（元）      1,000   900\n经营活动产生的现金流量净额（元）     100     110",
        2023: "营业收入（万\n                       0.125   0.10\n元）\n"
              "经营活动产生的\n现金流量净额           0.012   0.01\n（万元）",
    }
    monkeypatch.setattr(CNInfo, "companies", lambda self: [{"code": code, "zwjc": "测试公司"}])
    monkeypatch.setattr(CNInfo, "reports", lambda self, code, year, as_of: [
        Report(id=str(year), code=code, year=year, published=date(year + 1, 3, 1),
               kind="original", title=f"{year}年年度报告", url=f"{filing_source.STATIC}{year}")
    ])
    monkeypatch.setattr(CNInfo, "pages", lambda self, report: (
        report.id, [f"五、主要会计数据和财务指标\n                      {report.year} 年  {report.year - 1} 年\n"
                    + rows[report.year]]
    ))
    answer_rows = [dict(metric=revenue, prior=1000, current=1250, growth_pct=25)]
    if not claimed:
        answer_rows.append(dict(metric=cash, prior=100, current=120, growth_pct=20))
    existing = FakeLLM.json

    def fake_json(self, role, system, user, schema):
        if schema.__name__ == "FilingPlan":
            return schema(mode="verify_growth" if claimed else "growth", company="测试公司",
                          code=code, metrics=metrics, years=years, operation="relative",
                          claimed_growth_pct=claimed, as_of="2025-03-01"), 20
        if schema.__name__ == "FilingAnswer":
            return schema(growth=answer_rows, synchronized_growth=True if not claimed else None,
                          claim_matches=(claimed == "25.00") if claimed else None), 20
        return existing(self, role, system, user, schema)

    monkeypatch.setattr(FakeLLM, "json", fake_json)
    query = (f"{revenue}同比增长 {claimed}%，这个说法正确吗" if claimed else
             f"{revenue}和{cash}同比增长多少，两项是否同步增长")
    task_id = service.start(ResearchRequest(question=f"测试公司 2022 年报和 2023 年报的{query}？",
                                          ticker=code, as_of=date(2025, 3, 1)), background=False)
    dossier = repo.get_dossier(code)
    assert dossier and dossier.status == "committed", repo.get_task(task_id)
    assert "同比增长 25.00%" in dossier.summary
    assert ("与复算一致" if claimed == "25.00" else "与复算不一致" if claimed else "同步增长") in dossier.summary
    trace = repo.list_working(task_id)
    verified = next(r["data"] for r in trace if r["kind"] == "filing_answer" and r["key"] == "verified")
    assert verified["growth"][0]["growth_pct"] == "25.00"


@pytest.mark.parametrize("bad_reference", [False, True])
def test_cash_ratio_change_uses_previous_calculations(service, repo, monkeypatch, bad_reference):
    from advisor.graph.filing_ratio import ratio_steps

    code = "600998"
    cash = "经营活动产生的现金流量净额"
    amounts = {2022: (300, 1), 2023: (600, 4)}
    monkeypatch.setattr(CNInfo, "companies", lambda self: [{"code": code, "zwjc": "测试公司"}])
    monkeypatch.setattr(CNInfo, "reports", lambda self, code, year, as_of: [
        Report(id=str(year), code=code, year=year, published=date(year + 1, 3, 1),
               kind="original", title=f"{year}年度报告", url=f"{filing_source.STATIC}{year}.pdf")
    ])
    monkeypatch.setattr(CNInfo, "pages", lambda self, report: (
        report.id, [f"五、主要会计数据和财务指标\n                    {report.year} 年    {report.year-1} 年\n"
                    f"营业收入（元）       {amounts[report.year][0]}      300\n"
                    f"{cash}（元）     {amounts[report.year][1]}      1\n"]
    ))
    existing = FakeLLM.json

    def replay(self, role, system, user, schema):
        if schema.__name__ == "FilingRatioPlan":
            steps = ratio_steps([2022, 2023])
            if bad_reference:
                steps[-1]["left"] = "#0"
            return schema(company="测试公司", code=code, as_of="2025-03-01", mode="ratio_change",
                          years=[2022, 2023], steps=steps), 0
        if schema.__name__ == "FilingRatioAnswer":
            # Rounded operand subtraction would give 0.34.
            return (schema() if bad_reference else schema(prior_pct=".33", current_pct=".67", delta_pp=".33")), 0
        return existing(self, role, system, user, schema)

    monkeypatch.setattr(FakeLLM, "json", replay)
    task_id = service.start(ResearchRequest(question=f"测试公司2022年报、2023年报中{cash}占营业收入的比例变动了多少个百分点？",
                                           ticker=code, as_of=date(2025, 3, 1)), background=False)
    dossier = repo.get_dossier(code)
    assert dossier, repo.get_task(task_id)
    if bad_reference:
        assert "中间结果引用不匹配" in dossier.summary
    else:
        assert "变动 0.33 个百分点" in dossier.summary
        assert dossier.status == "committed"
