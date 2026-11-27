"""跨期基期列核对：不一致必须显式报错，调整前/调整后并列不能误杀。"""
from datetime import date
from decimal import Decimal

import pytest

from advisor.graph.deps import build_deps
from advisor.harness import Budget, Policy
from advisor.settings import ROOT
from advisor.skills.research import filing_tools

DAY = date(2025, 5, 30)
CODE = "600998"
IDS = {2023: "base-2023", 2024: "base-2024"}
PAGES = {}


def page(year, body):
    return (f"五、主要会计数据和财务指标\n单位：元\n {year} 年 {year - 1} 年\n{body}")


@pytest.fixture(scope="module")
def filings():
    import mongomock

    from advisor.storage import Repository

    repo = Repository(mongomock.MongoClient(tz_aware=True)["filing_base_value"])
    repo.ensure_indexes()
    deps = build_deps(repo, None, Policy.load(ROOT / "config"))
    patch = pytest.MonkeyPatch()
    patch.setattr(filing_tools.CNInfo, "companies", lambda self: [{"code": CODE, "zwjc": "测试公司"}])
    patch.setattr(filing_tools.CNInfo, "reports", lambda self, code, year, as_of: [
        filing_tools.Report(id=IDS[year], code=CODE, year=year, published=date(year + 1, 3, 1),
                            kind="original", title=f"{year}年年度报告",
                            url=f"https://static.cninfo.com.cn/finalpage/{year}.PDF")
    ] if code == CODE and year in IDS and date(year + 1, 3, 1) <= as_of else [])
    patch.setattr(filing_tools.CNInfo, "pages", lambda self, report: (report.id, [PAGES[report.id]]))
    yield deps
    patch.undo()


@pytest.fixture
def call(filings, request):
    h = filings.harness(request.node.name, "standard", DAY,
                        Budget(limits=filings.policy.route("standard").budget))

    def run(name, **args):
        return h.call("filings." + name, **args)

    return run


def growth_alignment(call):
    cards = []
    for year in (2023, 2024):
        listed = call("list_reports", code=CODE, year=year, as_of=DAY)
        loc = call("locate_table", report_id=listed.reports[0].id, metric="营业收入", year=year,
                   version="original", as_of=DAY)
        assert loc.location_id, loc.reason
        cards.append(call("read_value", location_id=loc.location_id, as_of=DAY).card)
    return call("align_values", original_evidence_id=cards[0].id, corrected_evidence_id=cards[1].id,
                purpose="growth", as_of=DAY)


def test_base_value_mismatch_returns_both_values_and_evidence(call):
    PAGES[IDS[2023]] = page(2023, "营业收入 1,000 900")
    PAGES[IDS[2024]] = page(2024, "营业收入 1,250 999")
    out = growth_alignment(call)
    assert out.status == "base_value_mismatch"
    assert out.alignment_id is None
    assert (out.original, out.corrected) == (Decimal("1000"), Decimal("1250"))
    assert out.prior_values == [Decimal("999")]
    assert out.evidence["expected"] == dict(
        report_id=IDS[2023], report_title="2023年年度报告", page=1, column="2023年",
        excerpt="营业收入 1,000 900", value="1000")
    assert out.evidence["observed"]["value"] == ["999"]
    assert "基期原值不一致" in out.reason


def test_adjusted_prior_columns_accept_any_matching_value(call):
    PAGES[IDS[2023]] = page(2023, "营业收入 1,000 900")
    PAGES[IDS[2024]] = page(2024, "调整前 调整后\n营业收入 1,250 1,000 1,100")
    out = growth_alignment(call)
    assert out.status == "ok"
    assert out.alignment_id
    assert out.prior_values == [Decimal("1000"), Decimal("1100")]


def test_adjusted_prior_columns_reject_when_no_column_matches(call):
    PAGES[IDS[2023]] = page(2023, "营业收入 1,050 900")
    PAGES[IDS[2024]] = page(2024, "调整前 调整后\n营业收入 1,250 1,000 1,100")
    out = growth_alignment(call)
    assert out.status == "base_value_mismatch"
    assert out.prior_values == [Decimal("1000"), Decimal("1100")]
    assert out.original == Decimal("1050")


def test_missing_base_column_is_reported(call):
    PAGES[IDS[2023]] = page(2023, "营业收入 1,000 900")
    # 只有本期一列：表头仍写两年，但数据行缺基期列，定位阶段就应失败。
    PAGES[IDS[2024]] = page(2024, "营业收入 1,250")
    listed = call("list_reports", code=CODE, year=2024, as_of=DAY)
    loc = call("locate_table", report_id=listed.reports[0].id, metric="营业收入", year=2024,
               version="original", as_of=DAY)
    assert loc.location_id is None
    assert loc.status == "missing_column"


def test_check_base_value_distinguishes_missing_and_mismatch():
    status, observed = filing_tools.check_base_value([], Decimal("1000"), "元")
    assert (status, observed) == ("base_value_missing", [])
    status, observed = filing_tools.check_base_value(["1,000"], Decimal("1000"), "万元")
    assert status == "base_value_mismatch"
    assert observed == [Decimal("10000000")]
    status, _ = filing_tools.check_base_value(["1,000", "1,100"], Decimal("1000"), "元")
    assert status == "ok"


def test_real_changjiang_restatement_is_not_a_mismatch():
    """G007-P117：长江电力 2023 年报同时列 2022 调整后与调整前，基期原值是调整前。"""
    status, observed = filing_tools.check_base_value(
        ["68,863,128,424.25", "52,060,482,557.85"], Decimal("52060482557.85"), "元")
    assert status == "ok"
    assert observed == [Decimal("68863128424.25"), Decimal("52060482557.85")]
