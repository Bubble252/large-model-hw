from 部署.fetch_g007_sources import is_complete_pair, parse_report


PAGE = """五、主要会计数据和财务指标
单位：元
                 2023 年             2022 年
营业收入              1,200,000,000       1,000,000,000
经营活动产生的现金流量净额   300,000,000         200,000,000
"""

PRIOR_PAGE = """五、主要会计数据和财务指标
单位：元
                 2022 年             2021 年
营业收入              1,000,000,000         900,000,000
经营活动产生的现金流量净额   200,000,000         150,000,000
"""


def test_parse_report_finds_both_growth_metrics():
    row = parse_report([PAGE], "000001", 2023, "123")

    assert row["code"] == "000001"
    assert row["found"]["营业收入"][0]["raw"] == "1,200,000,000"
    assert row["found"]["经营活动产生的现金流量净额"][0]["raw"] == "300,000,000"
    assert row["found"]["营业收入"][0]["page"] == 1
    assert row["found"]["营业收入"][0]["unit"] == "元"


def test_is_complete_pair_requires_both_years_and_metrics():
    prior = parse_report([PRIOR_PAGE], "000001", 2022, "122")
    current = parse_report([PAGE], "000001", 2023, "123")

    assert is_complete_pair([prior, current]) is True

    broken = {"code": "000001", "year": 2022, "id": "122", "found": {"营业收入": [], "经营活动产生的现金流量净额": []}}
    assert is_complete_pair([broken, current]) is False


def test_is_complete_pair_accepts_configured_year_pair():
    page_2021 = """五、主要会计数据和财务指标
单位：元
                 2021 年             2020 年
营业收入              1,000,000,000         900,000,000
经营活动产生的现金流量净额   200,000,000         150,000,000
"""
    page_2020 = """五、主要会计数据和财务指标
单位：元
                 2020 年             2019 年
营业收入                900,000,000         800,000,000
经营活动产生的现金流量净额   150,000,000         100,000,000
"""
    prior = parse_report([page_2020], "000002", 2020, "220")
    current = parse_report([page_2021], "000002", 2021, "221")

    assert is_complete_pair([prior, current], years=(2020, 2021)) is True
    assert is_complete_pair([prior, current]) is False
