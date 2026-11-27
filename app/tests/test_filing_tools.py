import json
import os
from datetime import date
from pathlib import Path

import pytest

from advisor.graph.deps import build_deps
from advisor.harness import Budget
from advisor.skills.research import filing_tools
from advisor.skills.research.filing_tables import table_cells

DAY = "2025-05-30"
BEFORE = "2025-05-29"
CODE = "301308"
OLD = "1222976786"
NEW = "1223733784"
METRIC = "加权平均净资产收益率"


@pytest.mark.parametrize("heading,unit,header,expected", [
    ("七、近三年主要会计数据和财务指标", "单位：元币种：人民币",
     "                 2023 年             2022 年", 1200),
    ("近三年主要会计数据和财务指标", "金额单位为人民币百万元。",
     "                 2023 年             2022 年", 1200000000),
    ("1 按 中国企业会计准则编制的主要会计数据和财务指标", "",
     "                                    2022 年\n                 2023 年\n                 人民币百万元          人民币百万元", 1200000000),
])
def test_original_money_summary_variants(heading, unit, header, expected):
    page = f"{heading}\n{unit}\n{header}\n营业收入              1,200               1,000\n"
    cells = table_cells([page], "营业收入", 2023, "original", report_year=2023)
    assert len(cells) == 1
    assert filing_tools.normalized_value(cells[0].raw, cells[0].unit) == (expected, "元")


@pytest.fixture(scope="module")
def filings():
    import mongomock

    from advisor.harness import Policy
    from advisor.settings import ROOT
    from advisor.storage import Repository

    repo = Repository(mongomock.MongoClient(tz_aware=True)["filing_tests"])
    repo.ensure_indexes()
    deps = build_deps(repo, None, Policy.load(ROOT / "config"))
    if not os.getenv("G004_LIVE"):
        patch = pytest.MonkeyPatch()
        patch.setattr(filing_tools.CNInfo, "companies", lambda self: [
            {"code": CODE, "zwjc": "江波龙", "orgId": "9900048787"},
        ])
        patch.setattr(filing_tools.CNInfo, "reports", lambda self, code, year, as_of: [
            filing_tools.Report(id=aid, code=CODE, year=2024, published=published, kind=kind,
                                title="2024年年度报告" if kind == "original" else "关于2024年年度报告的更正公告",
                                url=f"https://static.cninfo.com.cn/finalpage/{published}/{aid}.PDF")
            for aid, published, kind in [(OLD, date(2025, 3, 21), "original"), (NEW, date.fromisoformat(DAY), "correction")]
            if code == CODE and year == 2024 and published <= as_of
        ])
        row = lambda value: f"  2024 年    2023 年    本年比上年增减    2022 年\n 加权平均净资产收益\n    {value}%      -13.01%    20.93%    1.35%\n 率\n"
        original = [""] * 9 + ["五、主要会计数据和财务指标\n" + row("31.27")]
        corrected = [
            "公司于 2025 年 3 月 21 日披露了《江波龙 2024 年年度报告》。\n"
            "一、主要会计数据和财务指标\n更正前：\n" + row("31.27"),
            "更正后：\n" + row("7.92"),
        ]
        patch.setattr(filing_tools.CNInfo, "pages", lambda self, report:
                      (report.id, original if report.id == OLD else corrected))
    yield deps
    if not os.getenv("G004_LIVE"):
        patch.undo()


@pytest.fixture
def call(filings, request):
    task = request.node.name
    h = filings.harness(task, "standard", date.fromisoformat(DAY), Budget(limits=filings.policy.route("standard").budget))
    records = []

    def run(name, **args):
        result = h.call("filings." + name, **args)
        records.append({"tool": name, "input": args, "output": result.model_dump(mode="json")})
        return result

    yield run
    if directory := os.getenv("G004_RECEIPTS"):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{task}.json").write_text(
            json.dumps({"calls": records, "audit": filings.repo.list_audit(task)}, ensure_ascii=False, default=str, indent=2),
            encoding="utf-8",
        )


def listed(call, as_of=DAY):
    return call("list_reports", code=CODE, year=2024, as_of=as_of)


def correction(call, as_of=DAY):
    listed(call)
    return call("resolve_correction", original_id=OLD, metric=METRIC, year=2024, as_of=as_of)


def location(call, report=NEW, year=2024, version="after"):
    listed(call)
    return call("locate_table", report_id=report, metric=METRIC, year=year, version=version, as_of=DAY)


def value(call, report=NEW, year=2024, version="after"):
    return call("read_value", location_id=location(call, report, year, version).location_id, as_of=DAY)


def alignment(call, new_year=2024):
    old = value(call, OLD, version="original")
    new = value(call, year=new_year)
    return call("align_values", original_evidence_id=old.card.id, corrected_evidence_id=new.card.id, as_of=DAY)


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "empty"])
def test_01_resolve(call, valid):
    out = call("resolve_company", name_or_code="江波龙" if valid else "课程用例不存在公司XYZ")
    assert [x.code for x in out.companies] == ([CODE] if valid else [])


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "empty"])
def test_02_list(call, valid):
    out = listed(call, DAY if valid else "2025-03-20")
    assert {x.id for x in out.reports} == ({OLD, NEW} if valid else set())


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "empty"])
def test_03_correction(call, valid):
    out = correction(call, DAY if valid else BEFORE)
    if valid:
        assert [x.report.id for x in out.matches] == [NEW]
        assert out.matches[0].original_page == 1
        assert out.matches[0].metric_page == 2
        assert "2025年3月21日" in out.matches[0].original_excerpt
    else:
        assert not out.matches and "无可见更正公告" in out.reason


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "empty"])
def test_04_locate(call, valid):
    out = location(call, year=2024 if valid else 2030)
    if valid:
        assert out.page == 2 and out.location_id and out.column == "2024年"
    else:
        assert out.location_id is None and "命中 0 处" in out.reason


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "invalid"])
def test_05_read(call, valid):
    pos = location(call).location_id if valid else "unknown"
    out = call("read_value", location_id=pos, as_of=DAY)
    if valid:
        assert str(out.card.metrics[0].value) == "7.92"
        assert out.card.source_url.endswith("#page=2")
    else:
        assert out.card is None and "无效定位" in out.reason


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "invalid"])
def test_06_align(call, valid):
    out = alignment(call, new_year=2024 if valid else 2023)
    if valid:
        assert out.alignment_id and str(out.original) == "31.27" and str(out.corrected) == "7.92"
    else:
        assert out.alignment_id is None and "期间" in out.reason


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "invalid"])
def test_07_compute(call, filings, valid):
    if valid:
        out = call("compute_change", alignment_id=alignment(call).alignment_id, operation="difference", as_of=DAY)
        assert str(out.value) == "-23.35" and out.unit == "个百分点"
    else:
        # 人工构造零基数对齐记录，经与生产相同的存储及注册入口调用。
        tools = filing_tools.FilingTools(filings.repo, filings.factory)
        key = tools.save("alignment", dict(original="0%", corrected="1%", unit="%", published=DAY))
        out = call("compute_change", alignment_id=key, operation="relative", as_of=DAY)
        assert out.value is None and "基数为零" in out.reason


@pytest.mark.parametrize("valid", [True, False], ids=["normal", "invalid"])
def test_08_verify(call, valid):
    source = value(call)
    out = call("verify_citation", evidence_id=source.card.id, code=CODE, metric=METRIC, year=2024,
               value="7.92", unit="%", as_of=DAY if valid else BEFORE)
    if valid:
        assert out.verified and out.page == 2
    else:
        assert not out.verified and "晚于" in out.reason


def test_discovered_report_can_be_located(filings, call):
    listed(call, BEFORE)
    filings.repo.db.filing_reports.delete_one({"_id": NEW})
    found = call("resolve_correction", original_id=OLD, metric=METRIC, year=2024, as_of=DAY)
    loc = call("locate_table", report_id=found.matches[0].report.id, metric=METRIC,
               year=2024, version="after", as_of=DAY)
    assert loc.page == 2


def test_same_value_different_precision_is_not_a_correction(filings, monkeypatch, call):
    listed(call)
    pages = ["2025年3月21日披露《2024年年度报告》。\n一、主要会计数据和财务指标\n"
             "更正前：\n  2024 年  2023 年\n 加权平均净资产收益率   7.920%   8.1%\n"
             "更正后：\n  2024 年  2023 年\n 加权平均净资产收益率   7.92%   8.1%\n"]
    monkeypatch.setattr(filing_tools.CNInfo, "pages", lambda self, report: ("formatting", pages))
    out = call("resolve_correction", original_id=OLD, metric=METRIC, year=2024, as_of=DAY)
    assert not out.matches


def test_derived_citation_uses_calculation_and_correct_unit(call):
    pair = alignment(call)
    calc = call("compute_change", alignment_id=pair.alignment_id, operation="difference", as_of=DAY)
    args = dict(evidence_id=value(call).card.id, calculation_id=calc.calculation_id, metric=METRIC,
                year=2024, code=CODE, value="-23.35", as_of=DAY)
    assert call("verify_citation", unit="个百分点", **args).verified
    assert not call("verify_citation", unit="%", **args).verified


def test_revenue_requires_explicit_yuan_unit():
    from advisor.skills.research.filing_tables import table_cells

    header = "五、主要会计数据和财务指标\n单位：万元\n 2024 年 2023 年\n"
    assert not table_cells([header + "营业收入 123 456"], "营业收入", 2024, "original")
