from datetime import date
from decimal import Decimal

from advisor.graph.annual_margin import comparison_years, question_cutoff, uses_annual_margin
from advisor.skills.research.annual_margin import locate_row


def test_margin_table_page_and_column_selection():
    revenue_table = "分产品\n动力电池系统 90.00 70.00% 80.00 65.00% 12.50%"
    margin_table = ("营业收入 营业成本 毛利率\n分产品\n"
                    "动力电池系统 1,000.00 800.00 20.00% 12.00% 9.00% 1.50%")
    page, _, values = locate_row([revenue_table, margin_table], "动力电池系统")
    assert page == 2
    assert values == list(map(Decimal, ["20", "12", "9", "1.5"]))
    assert locate_row([margin_table, margin_table], "动力电池系统") is None


def test_historical_request_scope():
    question = "截至 2024-03-16，宁德时代动力电池系统 2023 年毛利率比 2022 年怎样变化？年报如何解释？"
    assert comparison_years(question) == [2022, 2023]
    assert question_cutoff(question, date(2026, 1, 1)) == date(2024, 3, 16)
    assert question_cutoff(question, date(2024, 3, 15)) == date(2024, 3, 15)
    state = dict(ticker="300750", route_requested="auto", question=question)
    assert uses_annual_margin(state)
    assert not uses_annual_margin(dict(state, question=question.split("年报")[0]))
    assert not uses_annual_margin(dict(state, route_requested="deep"))
