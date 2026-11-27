"""Online CNINFO lookup with a reviewed page index for the two first-release cases."""
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from ask import ask
from report_lookup import DIGEST, ROWS

CASES = {
    "600519": ("贵州茅台", "2023", "营业收入", "2024-04-30", "sse", "gssh0600519"),
    "301308": ("江波龙", "2024", "加权平均净资产收益率", "2025-05-30", "szse", "9900048787"),
}
PAGES = {
    "1219506510": (63, DIGEST),
    "1222976786": (10, "7500e736f9e0da88345aa2412aa82ddb0875529543e046cf28082826543504ec"),
    "1223733784": (2, "fa6710151efed03294ac043580c13381dfa7546ad010ae39de78755eb3fe0f2f"),
}
CACHE = Path(os.environ.get("ANNOUNCEMENT_CACHE", "datasets/announcements"))


def tool(name, description, fields):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {
                key: {"type": "string", "description": desc} for key, desc in fields.items()},
                "required": list(fields), "additionalProperties": False}}}


class Research:
    def __init__(self, code, cutoff):
        self.code = code
        self.cutoff = date.fromisoformat(cutoff)
        self.name, self.year, self.metric, last, self.column, self.org = CASES[code]
        if self.cutoff > date.fromisoformat(last):
            raise ValueError(f"此案例已核读的公告范围截至 {last}")
        self.reports = {}
        self.evidence = {}

    def search(self):
        start = date(int(self.year) + 1, 1, 1)
        if self.cutoff >= start:
            response = requests.post("https://www.cninfo.com.cn/new/hisAnnouncement/query",
                data={"stock": f"{self.code},{self.org}", "pageNum": 1, "pageSize": 50,
                      "column": self.column, "tabName": "fulltext", "isHLtitle": "false",
                      "searchkey": f"{self.year}年年度报告", "seDate": f"{start}~{self.cutoff}"}, timeout=20)
            response.raise_for_status()
            for row in response.json().get("announcements") or []:
                aid = row["announcementId"]
                match = re.fullmatch(r"finalpage/(\d{4}-\d\d-\d\d)/(\d+)\.[pP][dD][fF]", row["adjunctUrl"])
                if (row["secCode"] == self.code and aid in PAGES and match and
                        aid == match[2] and start <= date.fromisoformat(match[1]) <= self.cutoff):
                    self.reports[aid] = {"id": aid, "title": row["announcementTitle"],
                        "date": match[1], "url": "https://static.cninfo.com.cn/" + row["adjunctUrl"]}
        return {"reports": sorted(self.reports.values(), key=lambda item: item["date"]),
                "scope": "本案例已索引的指标相关原件", "cutoff": str(self.cutoff)}

    def read(self, announcement_id):
        if announcement_id not in self.reports:
            return {"error": "请先检索并传入本次截止日可见的公告 ID"}
        report = self.reports[announcement_id]
        page, digest = PAGES[announcement_id]
        pdf = CACHE / announcement_id / "report.pdf"
        if not pdf.exists():
            response = requests.get(report["url"], timeout=40)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError("公告内容已变化，需重新核对原件")
            pdf.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=pdf.parent, delete=False) as tmp:
                tmp.write(response.content)
            Path(tmp.name).replace(pdf)
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != digest:
            raise ValueError("缓存公告校验失败")
        text = subprocess.check_output(["pdftotext", "-layout", "-f", str(page),
                                       "-l", str(page), str(pdf), "-"], encoding="utf8")
        if self.code == "600519":
            pattern = re.escape(ROWS["营业收入"]) + r"\s+40\s+([\d,]+\.\d{2})"
            unit = "元"
        else:
            if announcement_id == "1223733784":
                text = text.split("更正后：", 1)[1]
            pattern = r"加权平均净资产(?:收益|收)?\s+(-?\d+\.\d+)%"
            unit = "%"
        match = re.search(pattern, text)
        if not match:
            raise ValueError("未能定位目标指标原值")
        item = dict(report, page=page, year=self.year, metric=self.metric,
                    value=match[1], unit=unit, row=match[0].strip(), sha256=digest)
        self.evidence[announcement_id] = item
        return item


def run(port, directory, query):
    task = Research(query["code"], query["cutoff"])
    tools = [
        tool("search_reports", "在线检索当前公司、报告期和截止日下可用的公告 ID。", {}),
        tool("read_metric", "从已检索的公告 PDF 读取本案例指标和页码。", {"announcement_id": "查询回执中的 ID"}),
    ]
    funcs = {"search_reports": task.search, "read_metric": task.read}
    def dispatch(name, args):
        if name not in funcs:
            return {"error": "未知工具"}
        try:
            return funcs[name](**args)
        except TypeError:
            return {"error": "工具参数错误"}
    question = f"公司：{task.name}；报告期：{task.year}；截止日：{task.cutoff}。用户问题：{query['question']}"
    trace = directory / "trace.jsonl"
    answer = ask(port, trace, question, tools=tools, dispatch=dispatch, rounds=6,
                 instruction="先在线检索。如没有公告，说明截止日缺证。读取返回的相关公告再作答。更正对比请读原版及更正公告，写明数值、披露日、页码和百分点差。回复简洁。")
    evidence = sorted(task.evidence.values(), key=lambda item: item["date"])
    delta = None
    if task.code == "301308" and len(evidence) == 2:
        delta = str(Decimal(evidence[1]["value"]) - Decimal(evidence[0]["value"]))
    return {"answer": answer, "evidence": evidence, "delta": delta,
            "trace": [json.loads(line) for line in trace.read_text().splitlines()],
            "run": directory.name}


if __name__ == "__main__":
    print("RESULT " + json.dumps(run(int(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin)), ensure_ascii=False))
