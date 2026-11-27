"""Freeze original CNInfo filings and build G006 Chinese diagnostic cases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


CNINFO = "https://www.cninfo.com.cn"
STATIC = "https://static.cninfo.com.cn/"
PAIRS = """
600519 000858 000568 600809 600600 600887 603288 600298
600690 000333 000651 002032 600104 002594 601633 600660
600309 600585 600019 600176 601899 600547 600028 601857
600050 600941 002415 002230 300750 601012 601088 600900
"""
CORRECTION_CODES = "301308"
CUTOFF = "2024-06-30"
NOTICE_PATH = re.compile(r"finalpage/(\d{4}-\d{2}-\d{2})/(\d+)\.pdf", re.I)
REVENUE = "营业收入"
CASH = "经营活动产生的现金流量净额"
ROE = "加权平均净资产收益率"
UNITS = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000, "%": 1}
# Transcribed from the main annual accounting-data tables in both annual reports.
# Columns: code; original unit; latest page, revenue, cash; prior page, revenue, cash.
GOLD = """
600519 元 5 147693604994.14 66593247721.09 5 124099843771.99 36698595830.03
000858 元 7 83272067317.19 41742479908.23 7 73968640704.54 24431136261.48
000568 元 7 30233301388.26 10648364935.46 7 25123563271.62 8262648269.72
600809 元 5 31928483054.02 7225083460.39 5 26213860718.30 10310203977.44
600600 元 5 33936522741 2777567140 5 32171565624 4878771322
600887 元 7 125758168916.51 18290357650.56 7 122698004080.99 13420320580.36
603288 元 7 24559312356.59 7355650997.74 7 25609651543.29 3830314321.72
600298 元 7 13581131635.82 1320869622.10 7 12843297523.48 1068813772.57
000333 千元 10 372037280 57902611 9 343917531 34657828
000651 元 7 203979266387.09 56398426354.17 7 188988382706.68 28668435921.27
002032 元 7 21303948642.66 2034909336.20 7 20170527516.66 3159955245.84
600104 元 5 726199110369.74 42334422535.36 5 720987528302.03 9504540284.51
002594 元 11 602315354000.00 169725025000.00 8 424060635000.00 140837657000.00
601633 万元 8 17321207.68 1775378.90 8 13733998.52 1231125.45
600660 元 8 33160996641 7624580890 8 28098754166 5893041655
600176 元 6 14875802391.80 867222853.35 6 20192222964.59 4124060977.31
600547 元 7 59275274514.67 6848761658.51 7 50305754258.45 2971775379.32
600028 百万元 5 3212215 161475 5 3318168 116269
600941 百万元 8 1009309 303780 9 937259 280750
002415 元 10 89339856855.68 16623254305.92 10 83166321681.14 10164135382.38
002230 元 9 19650329209.04 349757814.55 7 18820234052.91 630761247.28
300750 万元 7 40091704.49 9282612.44 7 32859398.75 6120884.33
601012 元 11 129497674192.20 8117363683.48 9 128998111551.18 24370135419.56
"""


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fetch(url, data=None):
    body = urlencode(data).encode() if data is not None else None
    request = Request(url, data=body, headers={"User-Agent": "Mozilla/5.0", "Referer": CNINFO})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def snapshot_index(directory, issuer, year, cutoff):
    code = issuer["code"]
    path = directory / "index" / f"{code}-{year}-{cutoff}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    title_key = f"{year}年年度报告"
    start = f"{year + 1}-01-01"
    params = {
        "stock": f"{code},{issuer['orgId']}",
        "column": "sse" if code.startswith("6") else "szse",
        "tabName": "fulltext", "isHLtitle": "false", "searchkey": title_key,
        "pageSize": 50, "seDate": f"{start}~{cutoff}",
    }
    original_responses = []
    found = {}
    page = 1
    while True:
        payload = json.loads(fetch(f"{CNINFO}/new/hisAnnouncement/query", params | {"pageNum": page}))
        original_responses.append(payload)
        for row in payload["announcements"] or []:
            title = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", row["announcementTitle"]))
            match = NOTICE_PATH.fullmatch(row["adjunctUrl"])
            if row["secCode"] != code or title_key not in title or not match:
                continue
            disclosed, notice_id = match.groups()
            if not start <= disclosed <= cutoff or notice_id != str(row["announcementId"]):
                continue
            if "更正公告" in title or ("更正" in title and title.endswith("公告")):
                kind = "correction"
            elif title.endswith(title_key) and "关于" not in title:
                kind = "original"
            else:
                continue
            found[notice_id] = dict(id=notice_id, code=code, year=year, published=disclosed, kind=kind,
                                    title=title, url=STATIC + row["adjunctUrl"])
        if not payload.get("hasMore"):
            break
        page += 1
    result = dict(code=code, year=year, cutoff=cutoff, params=params, responses=original_responses,
                  reports=sorted(found.values(), key=lambda row: (row["published"], row["id"])))
    write_json(path, result)
    return result


def snapshot_pdf(directory, report):
    path = directory / "pdf" / f"{report['id']}.pdf"
    if not path.exists():
        raw = fetch(report["url"])
        if not raw.startswith(b"%PDF-"):
            raise ValueError(f"{report['url']} did not return a PDF")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(raw)
        temporary.replace(path)
    extracted = directory / "text" / f"{report['id']}.txt"
    if not extracted.exists():
        temporary = extracted.with_suffix(".part")
        subprocess.run(["pdftotext", "-layout", str(path), str(temporary)], check=True, timeout=45)
        temporary.replace(extracted)
    return report | {"pdf": str(path.relative_to(directory)), "text": str(extracted.relative_to(directory)),
                     "sha256": sha256(path.read_bytes()).hexdigest()}


def collect(directory, codes=None, correction_codes=None):
    for subdir in ("index", "pdf", "text"):
        (directory / subdir).mkdir(parents=True, exist_ok=True)
    companies_path = directory / "companies.json"
    if not companies_path.exists():
        payload = json.loads(fetch(f"{CNINFO}/new/data/szse_stock.json"))
        write_json(companies_path, payload["stockList"])
    companies = {issuer["code"]: issuer for issuer in json.loads(companies_path.read_text(encoding="utf-8"))}
    requests = [(code, year, CUTOFF) for code in (PAIRS.split() if codes is None else codes) for year in (2023, 2022)]
    requests += [(code, 2024, "2025-06-30") for code in (CORRECTION_CODES.split() if correction_codes is None else correction_codes)]

    def retrieve(specification):
        code, year, cutoff = specification
        try:
            index = snapshot_index(directory, companies[code], year, cutoff)
            reports = [snapshot_pdf(directory, report) for report in index["reports"]]
            print(code, year, [report["id"] for report in reports], flush=True)
            return dict(code=code, year=year, cutoff=cutoff, reports=reports)
        except (URLError, OSError, ValueError, subprocess.SubprocessError) as exc:
            print(code, year, exc, flush=True)
            return dict(code=code, year=year, cutoff=cutoff, error=str(exc), reports=[])

    with ThreadPoolExecutor(max_workers=12) as pool:
        inventory = list(pool.map(retrieve, requests))
    write_json(directory / "inventory.json", inventory)


def verified_fact(directory, report, metric, page, raw, unit, prior=None, version="original"):
    text = (directory / report["text"]).read_text(encoding="utf-8").split("\f")[page - 1]
    lines = text.splitlines()
    amount = re.compile(r"(?<![\d,.])[-+]?\d[\d,]*(?:\.\d+)?%?")
    matches = []
    for index, line in enumerate(lines):
        numbers = amount.findall(line)
        if not numbers or numbers[0].replace(",", "").rstrip("%") != raw:
            continue
        if prior is not None and (len(numbers) < 2 or numbers[1].replace(",", "") != prior):
            continue
        for start in range(index, max(index - 4, -1), -1):
            for end in range(index, min(index + 3, len(lines))):
                label = re.sub(r"\s+", "", "".join(amount.sub("", entry) for entry in lines[start:end + 1]))
                if metric in label:
                    matches.append("\n".join(entry.strip() for entry in lines[start:end + 1]))
    if not matches:
        raise ValueError(f"{report['id']} p.{page}: {metric} {raw} and prior {prior} do not match original text")
    return dict(metric=metric, year=report["year"], value=str(Decimal(raw) * UNITS[unit]),
                unit="%" if unit == "%" else "元", source_value=raw, source_unit=unit,
                page=page, announcement_id=report["id"], version=version, source_row=min(matches, key=len),
                source_url=f"{report['url']}#page={page}")


def case(code, company, year, group, cutoff, kind, question, metrics, facts=(), *,
         mode=None, previous_year=None, growth=None, claim=None, delta=None, missing=None, visible=None):
    actions = ["resolve_company", "list_reports"]
    if mode == "correction" or kind == "correction":
        actions.append("resolve_correction")
    if previous_year is not None:
        actions.append("list_reports")
    if not missing:
        for _ in facts:
            actions.extend(["locate_table", "read_value"])
        if growth or delta is not None:
            actions.extend(["align_values", "compute_change"])
        actions.append("verify_citation")
    expected = dict(facts=list(facts), growth_pct=growth or {},
                    synchronous_growth=(all(Decimal(value) > 0 for value in growth.values())
                                        if growth and len(growth) == 2 else None),
                    claim_valid=(Decimal(claim) == Decimal(growth[metrics[0]]) if claim is not None else None),
                    delta=delta, stop_reason=missing, visible_announcement_ids=visible)
    if growth:
        expected["formula"] = "(本期原年报数值 - 上期原年报数值) / abs(上期原年报数值) × 100，四舍五入至两位小数"
    return dict(group_id=group, kind=kind, mode=mode or kind, question=question, query_date=cutoff,
                company=company, code=code, year=year, previous_year=previous_year, metrics=list(metrics),
                claim_pct=claim, expected=expected, expected_actions=actions)


def build(directory, gold=GOLD, include_correction=True):
    inventory = json.loads((directory / "inventory.json").read_text(encoding="utf-8"))
    index = {(row["code"], row["year"]): row["reports"] for row in inventory}
    issuers = json.loads((directory / "companies.json").read_text(encoding="utf-8"))
    issuers = {row["code"]: row for row in issuers}
    groups = []
    cases = []
    absence_checks = []
    for number, row in enumerate(gold.strip().splitlines()):
        code, unit, page, rev, cash, previous_page, previous_rev, previous_cash = row.split()
        latest, = index[code, 2023]
        previous, = index[code, 2022]
        company = issuers[code]["zwjc"]
        group = f"{code}:2022-2023"
        groups.append(dict(group_id=group, code=code, split="dev", announcement_ids=[latest["id"], previous["id"]]))
        new = {}
        old = {}
        rates = {}
        for metric, new_value, old_value in [(REVENUE, rev, previous_rev), (CASH, cash, previous_cash)]:
            new[metric] = verified_fact(directory, latest, metric, int(page), new_value, unit, prior=old_value)
            old[metric] = verified_fact(directory, previous, metric, int(previous_page), old_value, unit)
            before = Decimal(old_value)
            change = (Decimal(new_value) - before) * 100 / abs(before)
            rates[metric] = str(change.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        basis = "按两份原年报的主要会计数据表各自当年值计算，百分比保留两位小数，并标注公告页码"
        cutoff = CUTOFF
        forms = [
            f"比较{company}2023年与2022年年报，{REVENUE}和{CASH}分别同比变动多少？两项是否都增长？",
            f"{company}的2023年和2022年年报披露了哪些{REVENUE}和{CASH}数据？请算出两项同比变动率并判断是否同步增长。",
            f"复核{company}2023年相对2022年的经营表现，基于年报回答{REVENUE}和{CASH}各自同比增减多少，是否均为正增长？",
        ]
        cases.append(case(code, company, 2023, group, cutoff, "growth", f"{forms[number % 3]}{basis}。",
                          [REVENUE, CASH], [new[REVENUE], old[REVENUE], new[CASH], old[CASH]],
                          previous_year=2022, growth=rates))
        for ordinal, metric in enumerate((REVENUE, CASH)):
            other = CASH if metric == REVENUE else REVENUE
            claim = rates[metric] if (number + ordinal) % 2 == 0 else rates[other]
            if (number + ordinal) % 2 and claim == rates[metric]:
                claim = str(Decimal(claim) + Decimal("0.17"))
            text = (f"有人称{company}2023年年报的{metric}较2022年年报同比变动率为{claim}%。"
                    f"这个数字准确吗？请核对正确变动率。{basis}。")
            cases.append(case(code, company, 2023, group, cutoff, "verify_growth", text,
                              [metric], [new[metric], old[metric]], previous_year=2022,
                              growth={metric: rates[metric]}, claim=claim))
        metric = (REVENUE, CASH)[number % 2]
        text = f"查一下{company}2023年原年报主要会计数据表里的{metric}金额，换算为元并标注公告页码。"
        cases.append(case(code, company, 2023, group, cutoff, "lookup", text, [metric], [new[metric]]))
        cutoff = str(date.fromisoformat(latest["published"]) - timedelta(days=1))
        if number % 2 == 0:
            text = f"截至{cutoff}，请核实{company}的2023年年度报告能否查到{metric}。有原文时给出金额。"
            cases.append(case(code, company, 2023, group, cutoff, "missing", text, [metric],
                              mode="lookup", missing="未找到该期年报", visible=[]))
        else:
            text = (f"截至{cutoff}，能否用{company}2023年和2022年两份年度报告核算"
                    f"{metric}同比变动率？若资料不够，请指出缺少哪份年报。")
            cases.append(case(code, company, 2023, group, cutoff, "missing", text, [metric],
                              mode="growth", previous_year=2022, missing="未找到该期年报",
                              visible=[previous["id"]]))
        absence_checks.append((code, 2023, cutoff, []))

    if not include_correction:
        return cases, groups, absence_checks, issuers

    company = issuers["301308"]["zwjc"]
    group = "301308:2024"
    original, corrected = index["301308", 2024]
    groups.append(dict(group_id=group, code="301308", split="dev", announcement_ids=[original["id"], corrected["id"]]))
    before = verified_fact(directory, original, ROE, 10, "31.27", "%")
    after = verified_fact(directory, corrected, ROE, 2, "7.92", "%", version="after")
    # The correction notice explicitly repeats both states of revenue on pages 1 and 2.
    for page, version in ((1, "before"), (2, "after")):
        verified_fact(directory, corrected, REVENUE, page, "17463650272.14", "元", version=version)
    delta = str(Decimal(after["value"]) - Decimal(before["value"]))
    cases.extend([
        case("301308", company, 2024, group, "2025-05-30", "correction",
             f"截至2025-05-30，{company}2024年年报的{ROE}更正前后各为多少？变动多少个百分点？请引用原年报和更正公告页码。",
             [ROE], [before, after], delta=delta),
        case("301308", company, 2024, group, "2025-05-29", "lookup",
             f"截至2025-05-29，{company}2024年原年报列示的{ROE}是多少？请标注页码。",
             [ROE], [before]),
        case("301308", company, 2024, group, "2025-03-20", "missing",
             f"截至2025-03-20，能否从{company}2024年年度报告查到{ROE}？有原文时请标注页码。",
             [ROE], mode="lookup", missing="未找到该期年报", visible=[]),
        case("301308", company, 2024, group, "2025-05-29", "missing",
             f"截至2025-05-29，{company}2024年年报是否发布了针对{ROE}的更正公告？若已发布，请给出更正前后数值。",
             [ROE], mode="correction", missing="截至当日无可见更正公告", visible=[original["id"]]),
        case("301308", company, 2024, group, "2025-05-30", "missing",
             f"截至2025-05-30，{company}2024年年报的更正公告是否修改了{REVENUE}数值？有更正时请给出更正前后数值。",
             [REVENUE], mode="correction", missing="更正关系待核：原文未唯一确认该指标更正",
             visible=[original["id"], corrected["id"]]),
    ])
    absence_checks.extend([
        ("301308", 2024, "2025-03-20", []),
        ("301308", 2024, "2025-05-29", [original["id"]]),
        ("301308", 2024, "2025-05-30", [original["id"], corrected["id"]]),
    ])
    return cases, groups, absence_checks, issuers


def freeze(directory, offline):
    cases, groups, checks, issuers = build(directory)
    if len(cases) != 120 or len({row["question"] for row in cases}) != 120:
        raise ValueError("The release must contain exactly 120 unique questions")
    notice_ids = [notice for group in groups for notice in group["announcement_ids"]]
    if len(notice_ids) != len(set(notice_ids)):
        raise ValueError("Different groups share a notice")

    def check(specification):
        code, year, cutoff, expected = specification
        path = directory / "index" / f"{code}-{year}-{cutoff}.json"
        if offline:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
        else:
            snapshot = snapshot_index(directory, issuers[code], year, cutoff)
        if [report["id"] for report in snapshot["reports"]] != expected:
            raise ValueError(f"{code} {year} {cutoff}: frozen availability disagrees with original query")
        return path

    with ThreadPoolExecutor(max_workers=10) as pool:
        boundaries = list(pool.map(check, checks))
    write_json(directory / "groups.json", groups)
    for sequence, row in enumerate(cases, 1):
        row["id"] = f"g006-dev-{sequence:03}"
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases)
    target = directory / "cases.jsonl"
    if target.exists() and target.read_text(encoding="utf-8") != data:
        raise ValueError(f"{target} already contains a different frozen release")
    target.write_text(data, encoding="utf-8")
    files = [target, directory / "inventory.json", directory / "companies.json", directory / "groups.json", *boundaries]
    for source in json.loads((directory / "inventory.json").read_text(encoding="utf-8")):
        files.extend(directory / report[key] for report in source["reports"] for key in ("pdf", "text"))
        path = directory / "index" / f"{source['code']}-{source['year']}-{source['cutoff']}.json"
        if path.exists():
            files.append(path)
    manifest = dict(version="g006-chinese-dev-v1", size=len(cases), groups=len(groups),
                    kind_counts=dict(Counter(row["kind"] for row in cases)),
                    sha256={str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
                            for path in sorted(set(files))})
    write_json(directory / "manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "sha256"}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true", help="validate and rebuild from local snapshots")
    args = parser.parse_args()
    if not args.offline:
        collect(args.directory)
    freeze(args.directory, args.offline)


if __name__ == "__main__":
    main()
