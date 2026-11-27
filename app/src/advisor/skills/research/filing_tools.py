"""从巨潮公告建立可按截止日复查的更正、数字及计算引用。"""
import json
from dataclasses import asdict
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from advisor.contracts import EvidenceCard, Metric
from advisor.contracts.skill import Skill, SkillSpec
from advisor.evidence.factory import sha256
from advisor.skills.compute.finance import q
from advisor.skills.research.filing_source import CNInfo, Report
from advisor.skills.research.filing_tables import CASH_FLOW, MONEY_SCALES, TableVersion, correction_reference, table_cells


class IssuerQuery(BaseModel):
    name_or_code: str = Field(min_length=1)


class Issuer(BaseModel):
    code: str
    name: str


class Issuers(BaseModel):
    companies: list[Issuer]


class Cutoff(BaseModel):
    as_of: date


class ReportQuery(Cutoff):
    code: str = Field(pattern=r"^\d{6}$")
    year: int = Field(ge=1990, le=2100)


class Reports(BaseModel):
    reports: list[Report]


class CorrectionQuery(Cutoff):
    original_id: str
    metric: str
    year: int


class Match(BaseModel):
    report: Report
    original_page: int
    original_excerpt: str
    metric_page: int
    metric_excerpt: str


class Matches(BaseModel):
    matches: list[Match] = Field(default_factory=list)
    reason: str = ""
    status: str = "ok"


class LocateQuery(Cutoff):
    report_id: str
    metric: str
    year: int
    version: TableVersion


class Location(BaseModel):
    location_id: str | None = None
    page: int | None = None
    column: str = ""
    header: str = ""
    row: str = ""
    reason: str = ""
    status: str = "ok"


class ReadQuery(Cutoff):
    location_id: str


class Reading(BaseModel):
    card: EvidenceCard | None = None
    reason: str = ""
    status: str = "ok"


class AlignQuery(Cutoff):
    original_evidence_id: str
    corrected_evidence_id: str
    purpose: Literal["correction", "growth"] = "correction"


class Alignment(BaseModel):
    alignment_id: str | None = None
    original: Decimal | None = None
    corrected: Decimal | None = None
    unit: str = ""
    reason: str = ""
    status: str = "ok"
    prior_values: list[Decimal] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)


class ChangeQuery(Cutoff):
    alignment_id: str
    operation: Literal["difference", "relative"]


class Change(BaseModel):
    calculation_id: str | None = None
    value: Decimal | None = None
    unit: str = ""
    formula: str = ""
    reason: str = ""


class RatioQuery(Cutoff):
    cash_id: str
    revenue_id: str


class DifferenceQuery(Cutoff):
    current_id: str
    prior_id: str


class Claim(Cutoff):
    evidence_id: str
    calculation_id: str | None = None
    code: str
    metric: str
    year: int
    value: Decimal
    unit: str


class Verdict(BaseModel):
    verified: bool = False
    page: int | None = None
    source_url: str = ""
    reason: str = ""


class GrowthClaim(Claim):
    calculation_id: str


class GrowthVerdict(BaseModel):
    matches: bool | None = None
    reason: str = ""


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


class FilingTools:
    def __init__(self, repo, factory):
        self.repo = repo
        self.factory = factory
        self.source = CNInfo(repo)

    def save(self, kind, data):
        content = encode({"kind": kind, "data": data})
        key = sha256(content)
        self.repo.put_snapshot(key, content)
        return key

    def record(self, key, kind):
        content = self.repo.get_snapshot(key)
        if content and content.startswith("{"):
            doc = json.loads(content)
            if doc.get("kind") == kind:
                return doc["data"]
        return None

    def resolve_company(self, query):
        term = query.name_or_code.strip()
        rows = self.source.companies()
        exact = [r for r in rows if term in (r["code"], r["zwjc"])]
        found = exact or [r for r in rows if term and term in r["zwjc"]]
        return Issuers(companies=[Issuer(code=r["code"], name=r["zwjc"]) for r in found])

    def list_reports(self, query):
        reports = self.source.reports(query.code, query.year, query.as_of)
        for report in reports:
            self.repo.db.filing_reports.update_one(
                {"_id": report.id}, {"$setOnInsert": report.model_dump(mode="json")}, upsert=True)
        return Reports(reports=reports)

    def report(self, report_id, as_of):
        row = self.repo.db.filing_reports.find_one({"_id": report_id, "published": {"$lte": as_of.isoformat()}})
        return Report.model_validate(row) if row else None

    def match(self, original, corrected, metric, year):
        if original.code != corrected.code or original.year != corrected.year or corrected.published < original.published:
            return None
        _, pages = self.source.pages(corrected)
        ref = correction_reference(pages, original)
        before = table_cells(pages, metric, year, "before")
        after = table_cells(pages, metric, year, "after")
        if ref and len(before) == len(after) == 1 and number(before[0].raw) != number(after[0].raw):
            return Match(report=corrected, original_page=ref[0], original_excerpt=ref[1],
                         metric_page=after[0].page, metric_excerpt=after[0].row)
        return None

    def resolve_correction(self, query):
        original = self.report(query.original_id, query.as_of)
        if not original or original.kind != "original":
            return Matches(reason="原年报未登记或在截止日不可见", status="original_unavailable")
        reports = self.list_reports(ReportQuery(code=original.code, year=original.year, as_of=query.as_of))
        candidates = [r for r in reports.reports if r.kind == "correction"]
        matches = [m for r in candidates if (m := self.match(original, r, query.metric, query.year))]
        if matches:
            return Matches(matches=matches)
        if candidates:
            return Matches(reason="更正关系待核：原文未唯一确认该指标更正", status="correction_unverified")
        return Matches(reason="截至当日无可见更正公告", status="no_correction")

    def locate_table(self, query):
        report = self.report(query.report_id, query.as_of)
        if not report or (report.kind == "original") != (query.version == "original"):
            return Location(reason="公告不可见或版本栏不匹配", status="version_mismatch")
        digest, pages = self.source.pages(report)
        cells = table_cells(pages, query.metric, query.year, query.version, report_year=report.year)
        if len(cells) != 1:
            status = "missing_column" if not cells else "ambiguous_match"
            return Location(reason=f"目标表行列命中 {len(cells)} 处，无法唯一定位", status=status)
        cell = cells[0]
        data = dict(report=report.model_dump(mode="json"), pdf_sha256=digest, metric=query.metric,
                    year=query.year, version=query.version, **asdict(cell))
        return Location(location_id=self.save("location", data), page=cell.page, column=cell.column,
                        header=cell.header, row=cell.row)

    def read_value(self, query):
        loc = self.record(query.location_id, "location")
        if not loc:
            return Reading(reason="无效定位 ID", status="invalid_location")
        report = Report.model_validate(loc["report"])
        if report.published > query.as_of:
            return Reading(reason="公告晚于截止日", status="after_cutoff")
        value, unit = normalized_value(loc["raw"], loc["unit"])
        metric = Metric(name=loc["metric"], field=loc["metric"], value=value, unit=unit,
                        period=f"{loc['year']}-12-31", basis="ratio" if unit == "%" else "cumulative")
        card = self.factory.make(encode({"kind": "cell", "data": loc}), level="A", source_type="filing",
                                 title=f"{report.title} · {metric.name}", origin_id=report.id,
                                 source_url=f"{report.url}#page={loc['page']}", site_name="巨潮资讯",
                                 published_at=datetime.combine(report.published, time(), timezone.utc),
                                 as_of=query.as_of, excerpt=loc["row"], metrics=[metric],
                                 skill="filings.read_value", skill_version="1.0")
        self.repo.put_evidence(card)
        return Reading(card=card)

    def cell(self, evidence_id):
        cards = self.repo.get_evidence([evidence_id])
        if cards and cards[0].skill == "filings.read_value":
            return self.record(cards[0].snapshot_hash, "cell")
        return None

    def align_values(self, query):
        old = self.cell(query.original_evidence_id)
        new = self.cell(query.corrected_evidence_id)
        if not old or not new:
            return Alignment(reason="缺少原值或更正值证据", status="missing_evidence")
        original, corrected = (Report.model_validate(c["report"]) for c in (old, new))
        if max(original.published, corrected.published) > query.as_of:
            return Alignment(reason="公告晚于截止日", status="after_cutoff")
        old_value, unit = normalized_value(old["raw"], old["unit"])
        new_value, new_unit = normalized_value(new["raw"], new["unit"])
        if (original.code, old["metric"], unit, old["version"]) != (
                corrected.code, new["metric"], new_unit, "original"):
            return Alignment(reason="证券、指标、单位或原年报版本不匹配", status="version_mismatch")
        if query.purpose == "growth":
            if new["version"] != "original" or (old["year"], new["year"]) != (original.year, corrected.year) \
                    or corrected.year != original.year + 1:
                return Alignment(reason="同比需要连续两年原年报的当年列", status="period_mismatch")
            check, observed = check_base_value(new.get("prior_values", []), old_value, new["unit"])
            evidence = dict(expected=cell_reference(old, old_value), observed=cell_reference(new, observed))
            if check == "base_value_missing":
                return Alignment(reason=f"后一期年报缺少 {old['year']} 年基期列", status=check,
                                 original=old_value, corrected=new_value, unit=unit,
                                 prior_values=observed, evidence=evidence)
            if check == "base_value_mismatch":
                shown = "、".join(str(value) for value in observed)
                return Alignment(reason=f"后一期年报的基期列与基期原值不一致：{old['year']} 年原值 "
                                        f"{old_value}{unit}，后一期披露 {shown}{new_unit}",
                                 status=check, original=old_value, corrected=new_value, unit=unit,
                                 prior_values=observed, evidence=evidence)
            aligned = Alignment(original=old_value, corrected=new_value, unit=unit,
                                prior_values=observed, evidence=evidence)
        else:
            if old["year"] != new["year"]:
                return Alignment(reason="报告期间不一致", status="period_mismatch")
            if new["version"] != "after" or not self.match(original, corrected, old["metric"], old["year"]):
                return Alignment(reason="原公告与指标更正关系待核", status="correction_unverified")
            _, pages = self.source.pages(corrected)
            before = table_cells(pages, old["metric"], old["year"], "before")[0]
            if normalized_value(before.raw, before.unit)[0] != old_value:
                return Alignment(reason="原表与公告更正前数值不一致", status="original_mismatch")
            aligned = Alignment(original=old_value, corrected=new_value, unit=unit)
        data = dict(original=str(old_value), corrected=str(new_value), unit=unit, purpose=query.purpose,
                    original_evidence_id=query.original_evidence_id, corrected_evidence_id=query.corrected_evidence_id,
                    published=max(original.published, corrected.published).isoformat())
        return aligned.model_copy(update={"alignment_id": self.save("alignment", data)})

    def compute_change(self, query):
        pair = self.record(query.alignment_id, "alignment")
        if not pair or pair["published"] > query.as_of.isoformat():
            return Change(reason="缺少截至当日可用的对齐记录")
        old, new = number(pair["original"]), number(pair["corrected"])
        value = new - old
        unit = "个百分点" if pair["unit"] == "%" else pair["unit"]
        formula = f"{new} − ({old})"
        if query.operation == "relative":
            if old == 0:
                return Change(reason="相对变化率的基数为零，运算无定义")
            value = q(value / abs(old) * 100)
            unit, formula = "%", f"({formula}) / abs({old}) × 100"
        data = dict(alignment_id=query.alignment_id, operation=query.operation, value=str(value), unit=unit)
        return Change(calculation_id=self.save("calculation", data), value=value, unit=unit, formula=formula)

    def ratio_pct(self, query):
        cash, revenue = self.cell(query.cash_id), self.cell(query.revenue_id)
        if not cash or not revenue or cash["report"] != revenue["report"]:
            return Change(reason="占比需要同一份年报的两项证据")
        report = Report.model_validate(cash["report"])
        if (report.kind != "original" or report.published > query.as_of
                or (cash["metric"], revenue["metric"]) != (CASH_FLOW, "营业收入")
                or any(c["year"] != report.year or c["version"] != "original" for c in (cash, revenue))):
            return Change(reason="占比指标、年份或公告版本不匹配")
        numerator, unit = normalized_value(cash["raw"], cash["unit"])
        denominator, revenue_unit = normalized_value(revenue["raw"], revenue["unit"])
        if unit != "元" or revenue_unit != unit or denominator == 0:
            return Change(reason="占比单位不匹配或营业收入为零")
        value = numerator * 100 / denominator
        receipt = dict(cash_id=query.cash_id, revenue_id=query.revenue_id, code=report.code, year=report.year,
                       published=report.published.isoformat(), value=str(value))
        return Change(calculation_id=self.save("cash_ratio", receipt), value=q(value), unit="%",
                      formula=f"{numerator} / {denominator} × 100")

    def subtract_pp(self, query):
        current, prior = (self.record(key, "cash_ratio") for key in (query.current_id, query.prior_id))
        if (not current or not prior or current["code"] != prior["code"] or current["year"] != prior["year"] + 1
                or max(current["published"], prior["published"]) > query.as_of.isoformat()):
            return Change(reason="百分点差需要连续两年同一证券的可见占比")
        value = q(Decimal(current["value"]) - Decimal(prior["value"]))
        data = dict(current_id=query.current_id, prior_id=query.prior_id, value=str(value))
        return Change(calculation_id=self.save("ratio_difference", data), value=value, unit="个百分点",
                      formula=f'{current["value"]} − ({prior["value"]})')

    def verify_citation(self, claim):
        cell = self.cell(claim.evidence_id)
        if not cell:
            return Verdict(reason="证据 ID 无效")
        report = Report.model_validate(cell["report"])
        if report.published > claim.as_of:
            return Verdict(reason="公告披露晚于截止日")
        value, unit = normalized_value(cell["raw"], cell["unit"])
        if claim.calculation_id:
            calc = self.record(claim.calculation_id, "calculation")
            pair = self.record(calc["alignment_id"], "alignment") if calc else None
            if not pair or pair["corrected_evidence_id"] != claim.evidence_id or pair["published"] > claim.as_of.isoformat():
                return Verdict(reason="计算记录未对应可见的本期证据")
            value, unit = Decimal(calc["value"]), calc["unit"]
        if (report.code, cell["metric"], cell["year"], value, unit) != (
                claim.code, claim.metric, claim.year, claim.value, claim.unit):
            return Verdict(reason="主张的公司、指标、期间、数值或单位与证据不一致")
        return Verdict(verified=True, page=cell["page"], source_url=f"{report.url}#page={cell['page']}")

    def verify_growth_claim(self, claim):
        calc = self.record(claim.calculation_id, "calculation")
        pair = self.record(calc["alignment_id"], "alignment") if calc else None
        if not pair or pair.get("purpose") != "growth" or calc["operation"] != "relative" or claim.unit != "%":
            return GrowthVerdict(reason="缺少可核验的同比计算")
        actual = Decimal(calc["value"])
        source = self.verify_citation(claim.model_copy(update={"value": actual}))
        if not source.verified:
            return GrowthVerdict(reason=source.reason)
        return GrowthVerdict(matches=actual == q(claim.value))


def number(raw):
    return Decimal(raw.replace(",", "").removesuffix("%"))


def normalized_value(raw, unit):
    value = number(raw)
    return (value * MONEY_SCALES[unit], "元") if unit in MONEY_SCALES else (value, unit)


def check_base_value(prior_values, expected, unit):
    """核对该期年报披露的基期列是否包含基期原值。

    追溯调整会同时披露调整前和调整后两列，只要其中一列等于基期原值即视为一致；
    全部不相等才是真不一致，不能用“所有列都必须相等”误杀合法的调整前/后并列。
    """
    observed = [normalized_value(raw, unit)[0] for raw in prior_values]
    if not observed:
        return "base_value_missing", observed
    if expected not in observed:
        return "base_value_mismatch", observed
    return "ok", observed


def cell_reference(cell, value):
    report = cell["report"]
    return dict(report_id=report["id"], report_title=report.get("title", ""), page=cell["page"],
                column=cell["column"], excerpt=cell["row"],
                value=[str(item) for item in value] if isinstance(value, list) else str(value))


def filing_skills(repo, factory):
    tools = FilingTools(repo, factory)
    entries = [
        (tools.resolve_company, IssuerQuery, Issuers, "以证券代码或简称匹配公司"),
        (tools.list_reports, ReportQuery, Reports, "按截止日列出原年报和更正公告"),
        (tools.resolve_correction, CorrectionQuery, Matches, "从公告正文核对原年报及受更正指标"),
        (tools.locate_table, LocateQuery, Location, "定位财务指标原表中的年列及版本栏"),
        (tools.read_value, ReadQuery, Reading, "从定位读取原数并保存可引用的证据卡"),
        (tools.align_values, AlignQuery, Alignment, "核对更正或跨期对比的指标、期间和口径"),
        (tools.ratio_pct, RatioQuery, Change, "计算同年经营活动现金流量净额占营收比例"),
        (tools.subtract_pp, DifferenceQuery, Change, "引用两次占比计算并求百分点差"),
        (tools.compute_change, ChangeQuery, Change, "从对齐记录计算差额或相对变化率"),
        (tools.verify_citation, Claim, Verdict, "按截止日核对引用或计算记录"),
        (tools.verify_growth_claim, GrowthClaim, GrowthVerdict, "将同比主张与已验证计算对照"),
    ]
    return [Skill(spec=SkillSpec(name="filings." + fn.__name__, version="1.0", category="research",
                                 permission="read", description=desc, input_model=inp, output_model=out,
                                 timeout_s=90, retryable=(httpx.TransportError,)), run=fn)
            for fn, inp, out, desc in entries]
