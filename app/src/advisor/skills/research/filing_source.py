"""巨潮资讯的证券、公告及 PDF 原文读取。"""
import hashlib
import re
import subprocess
from datetime import date
from typing import Literal

import httpx
from pydantic import BaseModel

CNINFO = "https://www.cninfo.com.cn"
STATIC = "https://static.cninfo.com.cn/"
NOTICE_PATH = re.compile(r"finalpage/(\d{4}-\d{2}-\d{2})/(\d+)\.pdf", re.IGNORECASE)
SUMMARY_MARKER = re.compile(r"年度报告摘要|半年度报告摘要|季度报告摘要")


class Report(BaseModel):
    id: str
    code: str
    year: int
    published: date
    kind: Literal["original", "correction"]
    title: str
    url: str


def pdf_pages(client: httpx.Client, url: str) -> tuple[str, list[str]]:
    response = client.get(url)
    response.raise_for_status()
    pdf = response.content
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("公告附件未返回 PDF")
    raw = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True,
                         timeout=30, check=True).stdout.decode()
    return hashlib.sha256(pdf).hexdigest(), raw.split("\f")


class CNInfo:
    def __init__(self, repo):
        self.repo = repo
        self.client = httpx.Client(timeout=20, headers={"User-Agent": "course-filing-research/1.0"})

    def companies(self) -> list[dict]:
        key = "filings:cninfo:companies"
        if (cached := self.repo.cache_get(key)) is not None:
            return cached
        response = self.client.get(f"{CNINFO}/new/data/szse_stock.json")
        response.raise_for_status()
        companies = response.json()["stockList"]
        self.repo.cache_set(key, companies, 12)
        return companies

    def reports(self, code: str, year: int, as_of: date) -> list[Report]:
        start = date(year + 1, 1, 1)
        if as_of < start:
            return []
        issuer = next((r for r in self.companies() if r["code"] == code), None)
        if issuer is None:
            return []
        key = f"filings:cninfo:v2:{code}:{year}:{as_of}"
        if (cached := self.repo.cache_get(key)) is not None:
            return [Report.model_validate(row) for row in cached]
        title_key = f"{year}年年度报告"
        params = {
            "stock": f"{code},{issuer['orgId']}", "column": "sse" if code.startswith("6") else "szse",
            "tabName": "fulltext", "isHLtitle": "false", "searchkey": title_key,
            "pageSize": 50, "seDate": f"{start}~{as_of}",
        }
        reports = {}
        page = 1
        while True:
            response = self.client.post(f"{CNINFO}/new/hisAnnouncement/query", data=params | {"pageNum": page})
            response.raise_for_status()
            payload = response.json()
            for row in payload["announcements"] or []:
                title = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", row["announcementTitle"]))
                path = row["adjunctUrl"]
                match = NOTICE_PATH.fullmatch(path)
                if row["secCode"] != code or title_key not in title or not match or match[2] != str(row["announcementId"]):
                    continue
                day = date.fromisoformat(match[1])
                if not start <= day <= as_of:
                    continue
                if "更正公告" in title or ("更正" in title and title.endswith("公告")):
                    kind = "correction"
                elif title.endswith(title_key) and "关于" not in title:
                    kind = "original"
                else:
                    continue
                reports[match[2]] = Report(id=match[2], code=code, year=year, published=day,
                                          kind=kind, title=title, url=STATIC + path)
            if not payload.get("hasMore"):
                break
            page += 1
        found = self._distinct_originals(reports.values())
        self.repo.cache_set(key, [report.model_dump(mode="json") for report in found], 1)
        return found

    def _distinct_originals(self, reports):
        """同一公告重复收录时，去掉摘要与内容完全相同的副本。"""
        grouped = {}
        for report in reports:
            grouped.setdefault((report.kind, report.title, report.published), []).append(report)
        kept = []
        for group in grouped.values():
            if len(group) == 1:
                kept.extend(group)
                continue
            verified, digests = [], set()
            for report in group:
                try:
                    digest, pages = self.pages(report)
                except Exception:  # noqa: BLE001 - 下载失败时不静默丢弃候选
                    verified.append((report, False))
                    continue
                if digest in digests:
                    continue
                digests.add(digest)
                head = re.sub(r"\s+", "", "".join(pages[:2]))
                verified.append((report, bool(SUMMARY_MARKER.search(head))))
            originals = [report for report, summary in verified if not summary]
            kept.extend(originals or [report for report, _ in verified])
        return sorted(kept, key=lambda report: (report.published, report.id))

    def pages(self, report: Report) -> tuple[str, list[str]]:
        # URL 来自公告索引，避免把任意外部地址当作公告附件。
        if not report.url.startswith(STATIC) or not NOTICE_PATH.fullmatch(report.url.removeprefix(STATIC)):
            raise ValueError("无效公告地址")
        key = f"filings:pdf:{report.url}"
        if (cached := self.repo.cache_get(key)) is not None:
            digest, pages = cached
            return digest, pages
        digest, pages = pdf_pages(self.client, report.url)
        self.repo.cache_set(key, [digest, pages], 24)
        return digest, pages
