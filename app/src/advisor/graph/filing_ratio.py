"""经营现金流占营收比例的跨年计算计划。"""
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from advisor.skills.research.filing_tables import CASH_FLOW


class RatioStep(BaseModel):
    op: Literal["ratio_pct", "subtract_pp"]
    left: str
    right: str


class FilingRatioPlan(BaseModel):
    mode: Literal["ratio_change"]
    company: str = Field(min_length=2)
    code: str = Field(pattern=r"^\d{6}$")
    as_of: date
    years: list[int] = Field(min_length=2, max_length=2)
    steps: list[RatioStep] = Field(min_length=3, max_length=3)


class FilingRatioAnswer(BaseModel):
    prior_pct: Decimal | None = None
    current_pct: Decimal | None = None
    delta_pp: Decimal | None = None


def ratio_steps(years):
    prior, current = years
    return [
        {"op": "ratio_pct", "left": f"cash_{year}", "right": f"revenue_{year}"} for year in (prior, current)
    ] + [{"op": "subtract_pp", "left": "#1", "right": "#0"}]


def asks_ratio(question, metrics):
    folded = question.casefold()
    words = ("占", "比重", "比率", "比例", "percentage of", "as a percentage of", "ratio of", "ratio",
             "proportion of", "share of")
    return CASH_FLOW in metrics and "营业收入" in metrics and any(word.casefold() in folded for word in words)


RATIO_INSTRUCTION = (
    "两年经营现金流占营收比例变化填 mode=ratio_change，years 从早到晚。"
    "steps 依执行顺序填写 op、left、right。ratio_pct 用 cash_年份 除以 revenue_年份 再乘100，"
    "subtract_pp 用本期比例减基期比例。中间结果按从0起的步骤编号引用，例如 #0。"
)
