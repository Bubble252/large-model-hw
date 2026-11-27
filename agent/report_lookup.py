"""Look up an audited consolidated income statement row in the local PDF snapshot."""
import hashlib
import os
import re
import subprocess
from datetime import date
from pathlib import Path

SOURCE = "https://static.cninfo.com.cn/finalpage/2024-04-03/1219506510.PDF"
DIGEST = "2125ff97a452ea79b0d784e2432f7d224b6aecc330b644b593477d69e22f4ed1"
PDF = Path(os.environ.get("REPORT_PDF", "datasets/announcements/1219506510/report.pdf"))
ROWS = {"营业收入": "其中：营业收入", "营业总收入": "一、营业总收入"}
FIELDS = {"company": "公司简称或证券代码", "as_of": "截止日期 YYYY-MM-DD",
          "year": "四位报告年份", "metric": "合并利润表指标名"}
TOOL = {"type": "function", "function": {
    "name": "lookup_income_statement", "description": "按披露截止日查证本地已收录年报的合并利润表，返回原值和页码。",
    "parameters": {"type": "object", "properties": {
        k: {"type": "string", "description": v} for k, v in FIELDS.items()},
        "required": list(FIELDS), "additionalProperties": False}}}


def lookup(args, pdf=PDF):
    if not isinstance(args, dict) or args.keys() != FIELDS.keys():
        return {"error": "工具参数与接口定义不符"}
    try:
        cutoff = date.fromisoformat(args["as_of"])
    except (ValueError, TypeError):
        return {"error": "截止日期格式有误"}
    if (cutoff < date(2024, 4, 3) or args["company"] not in
            ("贵州茅台", "贵州茅台酒股份有限公司", "600519", "600519.SH")
            or args["year"] != "2023" or args["metric"] not in tuple(ROWS)):
        return {"error": "本地快照在该查询条件下没有可用记录"}
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("公告 PDF 校验失败")
    page = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "63", "-l", "63", str(pdf), "-"], encoding="utf-8")
    line = next(row.strip() for row in page.splitlines()
                if row.strip().startswith(ROWS[args["metric"]]))
    values = re.findall(r"\d{1,3}(?:,\d{3})+\.\d{2}", line)
    if len(values) != 2:
        raise ValueError("表格解析未得到两年数据")
    return {"company": "贵州茅台", "year": 2023, "disclosed": "2024-04-03",
            "metric": args["metric"], "value": values[0], "unit": "人民币元",
            "table": "合并利润表", "page": 63, "source": SOURCE, "row": line}
