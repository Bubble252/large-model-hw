"""首轮年报查证分支，共用原研究图的授权、工具审计、数字核验和归档。"""
import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from advisor.contracts import Claim, QualityResult
from advisor.evidence.verifier import verify_claims

DATE_PATTERN = r"(20\d{2})\s*[-年/.]\s*(\d{1,2})\s*[-月/.]\s*(\d{1,2})\s*日?"
EN_DATE_PATTERN = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                   r"\s+\d{1,2},\s*20\d{2}")


class MarginAction(BaseModel):
    tool: Literal["filings.product_margin"]
    code: str
    product: str
    years: list[int] = Field(min_length=2, max_length=2)


class Comparison(BaseModel):
    prior_margin: Decimal
    current_margin: Decimal
    change_pp: Decimal


def question_cutoff(question, form_date):
    match = re.search(rf"(?:截至(?:到)?|截止到?)\s*{DATE_PATTERN}", question)
    if not match:
        return form_date
    try:
        written = date(*(int(value) for value in match.groups()))
    except ValueError as exc:
        raise ValueError("问题中的截止日无效，请核对年月日") from exc
    return min(form_date, written)


def comparison_years(question):
    # 单独识别报告期，防止把“截至 2024-03-16”当作要比较的报告期。
    text = re.sub(DATE_PATTERN, "", question)
    text = re.sub(EN_DATE_PATTERN, "", text, flags=re.IGNORECASE)
    return sorted({int(n) for n in re.findall(r"(?<!\d)(20\d\d)(?!\d)", text)})


def uses_annual_margin(state):
    q = state["question"]
    return (state.get("ticker") == "300750" and "动力电池系统" in q and "毛利率" in q
            and ("年报" in q or "年度报告" in q) and len(comparison_years(q)) == 2
            and state.get("intent") != "trade_execution" and state["route_requested"] in ("auto", "quick", "standard"))


def research_margin(nodes, state):
    h, budget = nodes._h(state, "annual_margin")
    question = state["question"]
    years = comparison_years(question)
    action = h.llm("draft", "按问题生成年度报告工具调用。years 只含两个被比较的报告年度，"
                   "product 填年报表格的产品名，code 填六位证券代码。",
                   f"证券代码 {state['ticker']}。研究问题：{question}", MarginAction, purpose="plan_margin_tool")
    if (action.code != state["ticker"] or action.product != "动力电池系统" or sorted(action.years) != years):
        raise ValueError("模型工具参数与所问证券、产品或报告期不一致")
    as_of = date.fromisoformat(state["as_of"])
    cards, gaps = {}, []
    for year in sorted(action.years):
        args = dict(code=action.code, product=action.product, year=year, as_of=as_of.isoformat())
        receipt = h.call(action.tool, **args)
        nodes.d.repo.save_working(state["task_id"], "tool", str(year),
                                  {"tool": action.tool, "args": args, "result": receipt.model_dump(mode="json")})
        if receipt.card:
            cards[year] = receipt.card
            nodes.d.repo.put_evidence(receipt.card)
        else:
            gaps.append(receipt.gap)
    evidence = {card.id: card for card in cards.values()}
    claims = []

    def fact(text, ids):
        claims.append(Claim(id=f"c{len(claims)+1}", text=text, kind="fact", evidence_ids=ids))

    for year, card in cards.items():
        fact(f"{year} 年{action.product}毛利率为 {card.metrics[0].value}%。", [card.id])
    if len(cards) == 2:
        prior, current = (cards[y] for y in years)
        margin, revenue, cost, reported_change = (m.value for m in current.metrics)
        delta = margin - prior.metrics[0].value
        rows = "\n".join(f"{year} 年原表：{card.excerpt}" for year, card in cards.items())
        answer = h.llm("draft", "读取两行同一产品的数据。列顺序为产品、收入、成本、毛利率、"
                       "收入同比、成本同比、毛利率同比变动。返回上期和本期毛利率及两期相差的百分点"
                       "（本期减上期）。均以百分数的数值填写。",
                       rows, Comparison, purpose="interpret_margin_receipts")
        reviewed = (answer.prior_margin, answer.current_margin, answer.change_pp)
        nodes.d.repo.save_working(state["task_id"], "answer", "comparison", answer.model_dump(mode="json"))
        if reviewed != (prior.metrics[0].value, margin, delta):
            gaps.append("模型对两份工具回执的比较与原表复算不一致，保留逐期原值。")
        elif years[1] == years[0] + 1 and abs(delta - reported_change) > Decimal("0.01"):
            gaps.append("两期原值之差与披露的同比变动不一致，需查阅口径调整。")
        else:
            direction = "提高" if delta > 0 else "下降" if delta < 0 else "变化"
            fact(f"两期毛利率{direction} {abs(answer.change_pp):.2f} 个百分点。", [prior.id, current.id])
        fact(f"{years[1]} 年该产品收入同比变动 {revenue}%，成本同比变动 {cost}%。", [current.id])
    limit = "所引年报表格可以核对数值；具体经营原因尚缺公司直接解释的引文。"
    checked = verify_claims(claims, evidence, as_of)
    verified = [c for c in checked if c.status == "verified"]
    summary = "".join(c.text for c in verified) or "截止日内缺少可用于本题的原表证据。"
    quality = QualityResult(decision="pass" if not gaps and len(verified) == len(claims) else "partial",
                            verified=len(verified), rejected=sum(c.status == "rejected" for c in checked),
                            disputed=sum(c.status == "disputed" for c in checked), gaps=gaps)
    nodes._event(state, "annual_margin", f"已完成 {len(action.years)} 次年报工具调用，核对 {len(cards)} 张原表")
    return {"company_name": "宁德时代", "evidence": {i: c.model_dump(mode="json") for i, c in evidence.items()},
            "statement_ids": list(evidence), "claims": [c.model_dump(mode="json") for c in checked],
            "draft": {"summary": summary + limit, "unknowns": gaps + [limit]},
            "quality": quality.model_dump(mode="json"), "budget": budget.to_dict()}
