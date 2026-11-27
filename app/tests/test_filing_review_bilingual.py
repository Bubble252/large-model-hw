from decimal import Decimal

import pytest

from advisor.graph.annual_margin import comparison_years
from advisor.graph.filing_ratio import asks_ratio
from advisor.graph.filing_review import percent_claims, question_metrics, uses_filing_review
from advisor.skills.research.filing_tables import CASH_FLOW


def _state(question):
    return {"question": question, "intent": "research", "route_requested": "auto"}


@pytest.mark.parametrize("question,metrics", [
    ("revenue and net cash from operating activities", ["营业收入", CASH_FLOW]),
    ("net cash from operating activities as a percentage of revenue", [CASH_FLOW, "营业收入"]),
    ("weighted average ROE and revenue", ["加权平均净资产收益率", "营业收入"]),
    ("营业收入和经营活动产生的现金流量净额", ["营业收入", CASH_FLOW]),
    ("營業收入和經營活動產生的現金流量淨額", ["营业收入", CASH_FLOW]),
])
def test_question_metrics_maps_english_aliases_to_canonical_names(question, metrics):
    assert question_metrics(question) == metrics


@pytest.mark.parametrize("question", [
    "As of 2024-06-30, what is the reported revenue for ticker 600519 in its 2023 annual report?",
    "A claim says ticker 600519 changed its revenue by 19.01% from 2022 to 2023. "
    "Check the claim against both original annual reports.",
    "Using ticker 600519's original 2022 and 2023 annual reports, calculate net cash from operating "
    "activities as a percentage of revenue for each year, then report the percentage-point change.",
    "As of the day before 2024-04-03, was ticker 600519's 2023 annual report available to verify revenue?",
    "As of 2025-05-30, what is the corrected revenue for ticker 600519 in its 2024 annual report?",
])
def test_english_filing_questions_route_to_filing_review(question):
    assert uses_filing_review(_state(question))


def test_chinese_filing_question_still_routes():
    assert uses_filing_review(_state("截至2024-06-30，贵州茅台2023年年报的营业收入是多少？"))
    assert uses_filing_review(_state("截至2024-06-30，請核對貴州茅台2023年年報中營業收入的原值。"))


@pytest.mark.parametrize("question,expected", [
    ("revenue increased by 12.5%", [Decimal("12.5")]),
    ("revenue decreased by 12.5%", [Decimal("-12.5")]),
    ("a 12.5% decline in revenue", [Decimal("-12.5")]),
    ("revenue grew 7.25%", [Decimal("7.25")]),
    ("同比增长 25.85%", [Decimal("25.85")]),
    ("同比下降8.93%", [Decimal("-8.93")]),
    ("同比变动率为25.85%", [Decimal("25.85")]),
    ("changed its revenue by 19.01% from 2022 to 2023", [Decimal("19.01")]),
])
def test_percent_claims_handles_chinese_and_english_direction(question, expected):
    assert percent_claims(question) == expected


def test_ratio_detection_accepts_english_phrase():
    assert asks_ratio("net cash from operating activities as a percentage of revenue", [CASH_FLOW, "营业收入"])
    assert asks_ratio("经营活动产生的现金流量净额占营业收入的比例", [CASH_FLOW, "营业收入"])
    assert not asks_ratio("revenue growth from 2022 to 2023", ["营业收入"])


def test_comparison_years_ignores_english_cutoff_date():
    assert comparison_years("As of June 30, 2024, compare revenue for 2022 and 2023.") == [2022, 2023]
    assert comparison_years("As of 2024-06-30, compare revenue for 2022 and 2023.") == [2022, 2023]
