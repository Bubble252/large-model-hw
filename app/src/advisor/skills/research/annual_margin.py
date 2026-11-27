"""从公司披露的年度报告 PDF 定位分产品毛利率，保留原表和页码。"""
import re
from datetime import date, datetime, timezone
from decimal import Decimal

import httpx
from pydantic import BaseModel, Field

from advisor.contracts import EvidenceCard, Metric
from advisor.contracts.skill import Skill, SkillSpec
from advisor.skills.research.filing_source import pdf_pages

SKILL = "filings.product_margin"
COLUMNS = (
    ("margin", "毛利率", "%"), ("revenue_growth", "营业收入同比", "%"),
    ("cost_growth", "营业成本同比", "%"), ("margin_delta", "毛利率同比变动", "个百分点"),
)


class MarginQuery(BaseModel):
    code: str = Field(pattern=r"^\d{6}$")
    year: int = Field(ge=2000, le=2100)
    product: str = Field(min_length=2, max_length=40)
    as_of: date


class MarginResult(BaseModel):
    card: EvidenceCard | None = None
    gap: str = ""


def annual_notice(client, query):
    start = date(query.year + 1, 1, 1)
    if query.as_of < start:
        return None
    end = min(query.as_of, date(query.year + 1, 12, 31))
    directory = client.get("https://www.cninfo.com.cn/new/data/szse_stock.json")
    directory.raise_for_status()
    issuer = next((r for r in directory.json()["stockList"] if r["code"] == query.code), None)
    if issuer is None:
        return None
    title = f"{query.year}年年度报告"
    response = client.post("https://www.cninfo.com.cn/new/hisAnnouncement/query", data={
        "stock": f"{query.code},{issuer['orgId']}", "column": "sse" if query.code.startswith("6") else "szse",
        "tabName": "fulltext", "isHLtitle": "false", "searchkey": title, "pageNum": "1", "pageSize": "50",
        "seDate": f"{start}~{end}",
    })
    response.raise_for_status()
    for row in response.json()["announcements"] or []:
        if row["secCode"] != query.code or re.sub(r"<[^>]+>", "", row["announcementTitle"]) != title:
            continue
        match = re.fullmatch(r"finalpage/(\d{4}-\d{2}-\d{2})/(\d+)\.[pP][dD][fF]", row["adjunctUrl"])
        if match and match[2] == row["announcementId"]:
            day = date.fromisoformat(match[1])
            if start <= day <= end:
                return match[2], day, "https://static.cninfo.com.cn/" + row["adjunctUrl"]
    return None


def locate_row(pages, product):
    # 收入构成表也有同名行。毛利表应含收入、成本和四个百分数。
    number = r"-?[\d,]+(?:\.\d+)?"
    pattern = re.compile(rf"^\s*{re.escape(product)}\s+{number}\s+{number}" +
                         (rf"\s+({number})%" * 4) + r"\s*$")
    matches = []
    for page, text in enumerate(pages, 1):
        if "毛利率" not in text or "分产品" not in text:
            continue
        for line in text.splitlines():
            if m := pattern.fullmatch(line):
                matches.append((page, line.strip(), [Decimal(n.replace(",", "")) for n in m.groups()]))
    return matches[0] if len(matches) == 1 else None


def read_margin(query, factory):
    with httpx.Client(timeout=20, follow_redirects=True, headers={"User-Agent": "course-filing-research/1.0"}) as client:
        notice = annual_notice(client, query)
        if not notice:
            return MarginResult(gap=f"截至 {query.as_of} 未检索到 {query.year} 年年报全文。")
        aid, day, url = notice
        digest, pages = pdf_pages(client, url)
    found = locate_row(pages, query.product)
    if not found:
        return MarginResult(gap=f"{query.year} 年报未唯一定位到{query.product}毛利率行。")
    page, line, values = found
    snapshot = (f"PDF SHA-256 {digest}\nPDF 第 {page} 页，分产品\n"
                f"产品 营业收入 营业成本 毛利率 营收同比 成本同比 毛利率同比变动\n{line}")
    metrics = [Metric(name=query.product + name, field=field, value=value, unit=unit,
                      period=f"{query.year}-12-31", basis="ratio" if field == "margin" else "change")
               for (field, name, unit), value in zip(COLUMNS, values, strict=True)]
    card = factory.make(snapshot, level="A", source_type="filing", origin_id=aid, site_name="公司年度报告",
                        title=f"{query.year} 年报 · {query.product} · PDF 第 {page} 页",
                        source_url=f"{url}#page={page}", published_at=datetime.combine(day, datetime.min.time(), timezone.utc),
                        as_of=query.as_of, excerpt=line, metrics=metrics, skill=SKILL, skill_version="1.0")
    return MarginResult(card=card)


def margin_skill(factory):
    return Skill(spec=SkillSpec(name=SKILL, version="1.0", category="data", permission="read",
                                description="检索年度报告并定位分产品毛利率原表", input_model=MarginQuery,
                                output_model=MarginResult, timeout_s=90, retryable=(httpx.TransportError,)),
                 run=lambda query: read_margin(query, factory))
