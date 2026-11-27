"""在研究图中按公告截止日核对年报原值及其更正。"""
import json
import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from advisor.contracts import Claim, QualityResult
from advisor.graph.annual_margin import comparison_years
from advisor.graph.filing_ratio import FilingRatioPlan, FilingRatioAnswer, asks_ratio, ratio_steps, RATIO_INSTRUCTION
from advisor.harness import BudgetExceeded, HarnessDenied, SkillFailed
from advisor.harness.executor import MAX_RETRIES
from advisor.llm import LLMOutputError
from advisor.skills.research.filing_tables import CASH_FLOW, GROWTH_METRICS, METRICS

MAX_TOOL_STEPS = 12
MAX_GROWTH_STEPS = 22
GROWTH_MODES = ("growth", "verify_growth")
ALIASES = {
    CASH_FLOW: (CASH_FLOW, "经营活动现金流量净额", "经营现金流净额", "经营活动现金流净额", "经营现金流",
                "經營活動產生的現金流量淨額", "經營活動現金流量淨額", "經營現金流",
                "net cash from operating activities", "net cash provided by operating activities",
                "operating cash flow", "cash flow from operations"),
    "营业收入": ("营业收入", "营收", "營業收入", "營收", "revenue", "operating revenue", "total revenue"),
    "加权平均净资产收益率": ("加权平均净资产收益率", "加权平均ROE", "加權平均淨資產收益率", "加權平均ROE",
                            "weighted average return on equity",
                            "weighted average roe"),
}
ANNUAL_TERMS = ("年报", "年度报告", "年報", "年度報告", "annual report", "annual reports", "10-k", "form 10-k")
CORRECTION_TERMS = ("更正", "修订", "修正", "修訂", "restatement", "restated", "correction", "corrected", "revision")
NEGATIVE_PERCENT_TERMS = ("下降", "减少", "減少", "下滑", "decrease", "decreased", "decline", "declined",
                          "fell", "fall", "drop", "dropped", "down", "lower")
POSITIVE_PERCENT_TERMS = ("增长", "增長", "上升", "增加", "increase", "increased", "grew", "grow", "rose", "rise",
                          "up", "higher", "growth")
# 允许方向词和百分数之间隔着指标名、年份等短语，例如 “decreased its revenue by 5%”。
PERCENT = re.compile(
    r"(?:(?P<pre>"
    r"(?:下降|减少|減少|下滑|增长|增長|上升|增加)"
    r"|(?:decreased|declined|fell|dropped|down|increased|grew|rose|up)(?![A-Za-z])"
    r")[^%％]{0,60}?)?"
    r"(?P<value>[+-]?\d+(?:\.\d+)?)\s*(?:%|％)"
    r"(?:\s*(?P<post>increase|decrease|decline|growth|drop|rise|fall))?",
    re.IGNORECASE,
)


class FilingPlan(BaseModel):
    mode: Literal["lookup", "correction", "growth", "verify_growth"]
    company: str = Field(min_length=2)
    code: str = Field(pattern=r"^\d{6}$")
    metric: str | None = None
    year: int | None = None
    as_of: date
    metrics: list[str] = Field(default_factory=list, max_length=2)
    years: list[int] = Field(default_factory=list, max_length=2)
    operation: Literal["relative"] | None = None
    claimed_growth_pct: Decimal | None = Field(default=None, allow_inf_nan=False, max_digits=18)


class GrowthValue(BaseModel):
    metric: str
    prior: Decimal
    current: Decimal
    growth_pct: Decimal


class FilingAnswer(BaseModel):
    original: Decimal | None = None
    corrected: Decimal | None = None
    delta: Decimal | None = None
    growth: list[GrowthValue] = Field(default_factory=list)
    synchronized_growth: bool | None = None
    claim_matches: bool | None = None


class FilingGap(Exception):
    """当前证据不足以继续工具链。"""


def question_metrics(question):
    folded = question.casefold()
    found = []
    for metric in METRICS:
        positions = [folded.find(alias.casefold()) for alias in ALIASES.get(metric, (metric,))]
        positions = [position for position in positions if position >= 0]
        if positions:
            found.append((min(positions), metric))
    return [metric for _, metric in sorted(found)]


def _contains_any(text, terms):
    folded = text.casefold()
    return any(term.casefold() in folded for term in terms)


def percent_claims(question):
    claims = []
    for match in PERCENT.finditer(question):
        value = Decimal(match.group("value"))
        direction = (match.group("pre") or match.group("post") or "").casefold()
        if any(term in direction for term in NEGATIVE_PERCENT_TERMS):
            value = -abs(value)
        elif any(term in direction for term in POSITIVE_PERCENT_TERMS):
            value = abs(value)
        claims.append(value)
    return claims


def uses_filing_review(state):
    question = state["question"]
    years = comparison_years(question)
    metrics = question_metrics(question)
    return (
        state.get("intent") != "trade_execution"
        and state["route_requested"] in ("auto", "quick", "standard")
        and metrics
        and (_contains_any(question, ANNUAL_TERMS) or _contains_any(question, CORRECTION_TERMS))
        and (len(years) == 1 or (len(years) == 2 and set(metrics).issubset(GROWTH_METRICS)))
    )


def resolve_issuer(call, plan):
    companies = call("resolve_company", name_or_code=plan.company).companies
    if len(companies) != 1 or companies[0].code != plan.code:
        raise FilingGap("未唯一匹配证券代码")
    return companies[0].name


def list_original(call, plan, year):
    reports = call("list_reports", code=plan.code, year=year, as_of=plan.as_of).reports
    originals = [r for r in reports if r.kind == "original"]
    if not originals:
        raise FilingGap("未找到该期年报")
    if len(originals) != 1:
        raise FilingGap("原年报有多个候选")
    return originals[0], any(r.kind == "correction" for r in reports)


def read_card(call, plan, report, metric, year, version):
    position = call("locate_table", report_id=report.id, metric=metric, year=year, version=version, as_of=plan.as_of)
    if not position.location_id:
        raise FilingGap(position.reason)
    receipt = call("read_value", location_id=position.location_id, as_of=plan.as_of)
    if not receipt.card:
        raise FilingGap(receipt.reason)
    return receipt.card


def citation_args(plan, card, metric, year, change=None):
    value = card.metrics[0]
    return dict(evidence_id=card.id, code=plan.code, metric=metric, year=year, as_of=plan.as_of,
                value=change.value if change else value.value, unit=change.unit if change else value.unit,
                calculation_id=change.calculation_id if change else None)


def verify_citation(call, plan, card, metric, year, change=None):
    verdict = call("verify_citation", **citation_args(plan, card, metric, year, change))
    if not verdict.verified:
        raise FilingGap(verdict.reason)


def collect_filings(call, plan):
    name = resolve_issuer(call, plan)
    original, has_correction = list_original(call, plan, plan.year)
    corrected = None
    if plan.mode == "correction":
        matches = call("resolve_correction", original_id=original.id, metric=plan.metric,
                       year=plan.year, as_of=plan.as_of)
        if len(matches.matches) != 1:
            raise FilingGap(matches.reason or "存在多条指标更正关系")
        corrected = matches.matches[0].report

    old = read_card(call, plan, original, plan.metric, plan.year, "original")
    if not corrected:
        if has_correction:
            raise FilingGap("该期已有更正公告，请查询更正前后数值")
        verify_citation(call, plan, old, plan.metric, plan.year)
        return name, [old], None
    new = read_card(call, plan, corrected, plan.metric, plan.year, "after")
    pair = call("align_values", original_evidence_id=old.id, corrected_evidence_id=new.id, as_of=plan.as_of)
    if not pair.alignment_id:
        raise FilingGap(pair.reason)
    change = call("compute_change", alignment_id=pair.alignment_id, operation="difference", as_of=plan.as_of)
    if not change.calculation_id:
        raise FilingGap(change.reason)
    for card in (old, new):
        verify_citation(call, plan, card, plan.metric, plan.year)
    verify_citation(call, plan, new, plan.metric, plan.year, change)
    return name, [old, new], change


def collect_growth(call, plan):
    name = resolve_issuer(call, plan)
    prior, current = plan.years
    reports = []
    for year in plan.years:
        report, has_correction = list_original(call, plan, year)
        if has_correction:
            raise FilingGap(f"{year} 年已有更正公告，需先核对更正后的指标口径")
        reports.append(report)
    cards, changes, rows = [], [], []
    claim_matches = None
    for metric in plan.metrics:
        old, new = [read_card(call, plan, report, metric, report.year, "original") for report in reports]
        verify_citation(call, plan, old, metric, prior)
        verify_citation(call, plan, new, metric, current)
        pair = call("align_values", original_evidence_id=old.id, corrected_evidence_id=new.id,
                    purpose="growth", as_of=plan.as_of)
        if not pair.alignment_id:
            raise FilingGap(pair.reason)
        change = call("compute_change", alignment_id=pair.alignment_id, operation=plan.operation, as_of=plan.as_of)
        if not change.calculation_id:
            raise FilingGap(change.reason)
        verify_citation(call, plan, new, metric, current, change)
        if plan.mode == "verify_growth":
            args = citation_args(plan, new, metric, current, change)
            args["value"] = plan.claimed_growth_pct
            verdict = call("verify_growth_claim", **args)
            if verdict.matches is None:
                raise FilingGap(verdict.reason)
            claim_matches = verdict.matches
        cards.extend((old, new))
        changes.append({"metric": metric, **change.model_dump(mode="json")})
        rows.append(GrowthValue(metric=metric, prior=old.metrics[0].value,
                                current=new.metrics[0].value, growth_pct=change.value))
    synchronized = all(row.current > row.prior for row in rows) if len(rows) == 2 else None
    answer = FilingAnswer(growth=rows, synchronized_growth=synchronized, claim_matches=claim_matches)
    return name, cards, changes, answer


def collect_ratios(call, plan):
    name = resolve_issuer(call, plan)
    refs, cards, receipts = {}, [], []
    for year in plan.years:
        report, corrected = list_original(call, plan, year)
        if corrected:
            raise FilingGap(f"{year} 年已有更正公告，需先核对更正后的指标口径")
        for key, metric in (("cash", CASH_FLOW), ("revenue", "营业收入")):
            card = read_card(call, plan, report, metric, year, "original")
            verify_citation(call, plan, card, metric, year)
            refs[f"{key}_{year}"] = card.id
            cards.append(card)
    for index, step in enumerate(plan.steps):
        left, right = refs[step.left], refs[step.right]
        args = dict(cash_id=left, revenue_id=right) if step.op == "ratio_pct" else dict(current_id=left, prior_id=right)
        result = call(step.op, as_of=plan.as_of, **args)
        if not result.calculation_id:
            raise FilingGap(result.reason)
        refs[f"#{index}"] = result.calculation_id
        receipts.append(result)
    answer = FilingRatioAnswer(prior_pct=receipts[0].value, current_pct=receipts[1].value, delta_pp=receipts[2].value)
    return name, cards, [r.model_dump(mode="json") for r in receipts], answer


def check_growth_plan(plan, question, years, metrics):
    if (plan.mode not in GROWTH_MODES or plan.years != years or len(years) != 2 or years[1] != years[0] + 1
            or len(plan.metrics) != len(metrics) or set(plan.metrics) != set(metrics)
            or plan.operation != "relative" or plan.metric is not None or plan.year is not None):
        raise FilingGap("模型计划的报告期、同比运算或指标与问题不一致")
    percentages = percent_claims(question)
    if (plan.mode == "verify_growth") != bool(percentages):
        raise FilingGap("模型计划的数值主张类型与问题不一致")
    if plan.mode == "verify_growth":
        if len(percentages) != 1 or len(metrics) != 1 or plan.claimed_growth_pct != percentages[0]:
            raise FilingGap("模型提取的同比主张与问题不一致")
    elif plan.claimed_growth_pct is not None:
        raise FilingGap("模型计划包含未提出的同比主张")


def growth_summary(name, plan, answer):
    prior, current = plan.years
    parts = []
    for row in answer.growth:
        pct = row.growth_pct
        direction = "增长" if pct > 0 else "下降" if pct < 0 else "变化"
        parts.append(f"{row.metric}由 {row.prior} 元变为 {row.current} 元，同比{direction} {abs(pct):.2f}%。")
    if answer.synchronized_growth is not None:
        parts.append("两项同步增长。" if answer.synchronized_growth else "两项未同步增长。")
    if answer.claim_matches is not None:
        result = "与复算一致" if answer.claim_matches else "与复算不一致"
        parts.append(f"所述同比 {plan.claimed_growth_pct}% {result}。")
    return f"{name} {current} 年对比 {prior} 年，" + "".join(parts)


def plan_instructions(metric_options, is_growth, is_ratio=False):
    common = ("从问题提取查询参数。company 填问题中原样出现的公司简称或证券代码，"
              "code 填六位代码，as_of 填有效截止日。"
              "英文指标名按以下对应关系换成标准中文名：revenue→营业收入；"
              "net cash from operating activities→经营活动产生的现金流量净额；"
              "weighted average ROE→加权平均净资产收益率。")
    instruction = (
        f"跨年度同比取数填 mode=growth，核对题中给出的具体同比百分数填 mode=verify_growth。"
        f"metrics 使用下列标准名称，按提问顺序填入 {metric_options}。"
        "years 按从基期到本期的顺序填两个年报年份，operation 填 relative。"
        "verify_growth 时 claimed_growth_pct 填问题中的数值，增长为正、下降为负，不带百分号。"
        "growth 时不给 claimed_growth_pct。跨年模式省略单值字段 metric 和 year。"
    ) if is_growth else (
        "更正前后对比为 correction，查询单个值为 lookup。"
        f"metric 取 {metric_options} 中的原名，year 填财报年份。"
    )
    return common + (RATIO_INSTRUCTION if is_ratio else instruction)


def research_filings(nodes, state):
    h, budget = nodes._h(state, "filing_review")
    repo = nodes.d.repo
    task = state["task_id"]
    steps = []
    cards = []
    change = None
    growth_changes = []
    claims = []
    gap = ""
    failure_stage = "plan"
    expected = FilingAnswer()
    name = state["company_name"] or state["ticker"]
    cutoff = date.fromisoformat(state["as_of"])
    question = state["question"]
    years = comparison_years(question)
    is_growth = len(years) == 2
    is_ratio = is_growth and asks_ratio(question, question_metrics(question))
    if is_ratio:
        expected = FilingRatioAnswer()
    max_steps = MAX_GROWTH_STEPS if is_growth else MAX_TOOL_STEPS

    def call(name, **args):
        if len(steps) >= max_steps:
            raise BudgetExceeded(f"达到财报工具步数上限 {max_steps}")
        tool = f"filings.{name}"
        args = {k: str(v) if isinstance(v, (date, Decimal)) else v for k, v in args.items()}
        record = {"step": len(steps) + 1, "tool": tool, "args": args}
        steps.append(record)
        try:
            out = h.call(tool, **args)
            record["result"] = out.model_dump(mode="json")
            return out
        except (BudgetExceeded, HarnessDenied, SkillFailed) as exc:
            record["error"] = str(exc)
            raise
        finally:
            repo.save_working(task, "filing_tool", str(record["step"]), record)

    try:
        metric_options = question_metrics(question)
        context = f"证券代码 {state['ticker']}，有效截止日 {cutoff}。问题：{question}"
        plan = h.llm("draft", plan_instructions(metric_options, is_growth, is_ratio), context,
                     FilingRatioPlan if is_ratio else FilingPlan, purpose="plan_filing_review")
        repo.save_working(task, "filing_plan", "request", plan.model_dump(mode="json"))
        if plan.company not in question or plan.code != state["ticker"] or plan.as_of != cutoff:
            raise FilingGap("模型解析的证券、财报年度、指标或截止日与问题不一致")
        if is_ratio:
            if (plan.years != years or years[1] != years[0] + 1
                    or [s.model_dump() for s in plan.steps] != ratio_steps(years)):
                raise FilingGap("占比计算的年度、操作数或中间结果引用不匹配")
            failure_stage = "tools"
            name, cards, growth_changes, expected = collect_ratios(call, plan)
        elif is_growth:
            check_growth_plan(plan, question, years, metric_options)
            failure_stage = "tools"
            name, cards, growth_changes, expected = collect_growth(call, plan)
        else:
            if (plan.metric not in metric_options or [plan.year] != years or plan.mode in GROWTH_MODES
                    or plan.metrics or plan.years or plan.operation is not None or plan.claimed_growth_pct is not None):
                raise FilingGap("模型解析的证券、财报年度、指标或截止日与问题不一致")
            asks_correction = _contains_any(question, CORRECTION_TERMS)
            if (plan.mode == "correction") != asks_correction:
                raise FilingGap("模型判断的题型与问题不一致")
            failure_stage = "tools"
            name, cards, change = collect_filings(call, plan)
        failure_stage = None
    except (FilingGap, BudgetExceeded, HarnessDenied, SkillFailed, LLMOutputError) as exc:
        gap = str(exc)

    if is_ratio:
        answer_instruction = "按三条已核验计算依次填写 prior_pct、current_pct 和 delta_pp。缺证时三项均填 null。"
        answer_data = {"calculations": growth_changes}
    elif is_growth:
        answer_instruction = (
            "根据工具回执作答。growth 按回执的指标顺序填写，每项含 metric、prior、current（均为元）和 "
            "growth_pct（带符号、不带百分号）。有两个指标时，只有当前值均高于各自基期值，"
            "synchronized_growth 才为 true。claim_matches 使用数值主张的核验回执。"
            "无对应结论时两个布尔字段为 null。original、corrected 和 delta 固定为 null。"
            "回执中的金额有千分位，输出时去掉逗号。缺证时 growth=[]，其余字段均为 null。"
        )
        answer_data = {
            "values": [{"metric": c.metrics[0].name, "period": c.metrics[0].period,
                        "value": format(c.metrics[0].value, ",f"), "unit": c.metrics[0].unit} for c in cards],
            "calculations": growth_changes, "claim_verdict": expected.claim_matches,
        }
    else:
        old = cards[0].metrics[0] if cards else None
        new = cards[1].metrics[0] if len(cards) == 2 else None
        expected = FilingAnswer(original=old.value if old else None, corrected=new.value if new else None,
                                delta=change.value if change else None)
        answer_instruction = (
            "根据工具回执回答。original 是原年报数值，corrected 是更正后数值，"
            "delta 是带符号的更正差额。各字段只填数值，去掉千分位逗号，未知填 null。"
            "growth 固定为 []，synchronized_growth 和 claim_matches 固定为 null。"
            "如有缺证且无可用数值，original、corrected 和 delta 均为 null。"
        )
        answer_data = {
            "original_report": {"value": format(old.value, ",f"), "unit": old.unit} if old else None,
            "corrected_report": {"value": format(new.value, ",f"), "unit": new.unit} if new else None,
            "calculation": {"value": format(change.value, ",f"), "unit": change.unit} if change else None,
        }
    repo.save_working(task, "filing_answer", "verified", expected.model_dump(mode="json"))
    try:
        answer = h.llm("draft", answer_instruction,
                       json.dumps({"question": question, "gap": gap, **answer_data}, ensure_ascii=False), type(expected),
                       purpose="answer_filing_review")
        repo.save_working(task, "filing_answer", "model", answer.model_dump(mode="json"))
        if answer != expected and not gap:
            gap = "模型答案与已核验的数据不一致"
            failure_stage = "answer"
    except (SkillFailed, BudgetExceeded, HarnessDenied, LLMOutputError) as exc:
        if not gap:
            gap = str(exc)
            failure_stage = "answer"
    if gap:
        summary = f"截至 {cutoff}，{gap}，无法给出所问数值。"
    else:
        if is_ratio:
            summary = (f"{name}经营活动现金流量净额占营业收入的比例由 {plan.years[0]} 年的 {answer.prior_pct}% "
                       f"变为 {plan.years[1]} 年的 {answer.current_pct}%，变动 {answer.delta_pp} 个百分点。")
        elif is_growth:
            summary = growth_summary(name, plan, answer)
        else:
            label = f"{name} {plan.year} 年{plan.metric}"
            summary = f"{label}为 {answer.original}{old.unit}。"
            if change:
                direction = "下降" if answer.delta < 0 else "增加" if answer.delta > 0 else "变化"
                summary = (f"{label}由 {answer.original}{old.unit}更正为 {answer.corrected}{new.unit}，"
                           f"{direction} {abs(answer.delta)} {change.unit}。")
        claims.append(Claim(id="c1", text=summary, kind="fact", evidence_ids=[c.id for c in cards], status="verified"))
    stats = {"tool_steps": len(steps), "max_tool_steps": max_steps, "max_retries_per_tool": MAX_RETRIES,
             "stop_reason": gap or "完成核验", "failure_stage": failure_stage}
    repo.save_working(task, "filing_run", "limits", stats)
    nodes._event(state, "filing_review", f"财报工具 {len(steps)}/{max_steps} 步。{stats['stop_reason']}")
    quality = QualityResult(decision="partial" if gap else "pass", verified=len(claims), gaps=[gap] if gap else [])
    return {
        "company_name": name, "evidence": {c.id: c.model_dump(mode="json") for c in cards},
        "statement_ids": [c.id for c in cards], "claims": [c.model_dump(mode="json") for c in claims],
        "draft": {"summary": summary, "unknowns": [gap] if gap else []},
        "quality": quality.model_dump(mode="json"), "budget": budget.to_dict(),
    }
