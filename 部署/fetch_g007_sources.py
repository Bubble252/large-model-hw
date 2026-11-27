"""Download and parse annual reports to expand the G007 holdout source pool."""

import argparse
import hashlib
import json
import pathlib
import subprocess
import time
from datetime import date
from decimal import Decimal, InvalidOperation

import httpx

from advisor.skills.research.filing_source import CNInfo
from advisor.skills.research.filing_tables import table_cells

CUTOFF = date(2024, 6, 30)
METRICS = ("营业收入", "经营活动产生的现金流量净额", "加权平均净资产收益率")
GROWTH = METRICS[:2]
USER_AGENT = "course-filing-research/1.0"


class MemoryCache:
    def __init__(self):
        self.data = {}

    def cache_get(self, key):
        return self.data.get(key)

    def cache_set(self, key, value, _hours):
        self.data[key] = value


def parse_report(pages, code, year, report_id, metrics=METRICS):
    """Return one parser-audit row, matching the existing audit format."""
    found = {}
    for metric in metrics:
        cells = list(table_cells(pages, metric, year, "original", year))
        found[metric] = [{"page": cell.page, "raw": cell.raw, "unit": cell.unit, "row": cell.row}
                         for cell in cells]
    return {"code": code, "year": year, "id": report_id, "found": found}


def is_complete_pair(rows, years=(2022, 2023), metrics=GROWTH):
    """True when both years carry both growth metrics."""
    def positive(cell):
        try:
            return Decimal(cell["raw"].replace(",", "")) > 0
        except (InvalidOperation, KeyError, TypeError):
            return False

    by_year = {row["year"]: row for row in rows}
    return all(
        by_year.get(year)
        and all(by_year[year]["found"].get(metric) for metric in metrics)
        and positive(by_year[year]["found"]["营业收入"][0])
        for year in years
    )


def fetch_pdf(client, url, retries=3):
    last = None
    for attempt in range(retries):
        try:
            response = client.get(url)
            response.raise_for_status()
            pdf = response.content
            if not pdf.startswith(b"%PDF-"):
                raise ValueError("公告附件未返回 PDF")
            digest = hashlib.sha256(pdf).hexdigest()
            raw = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf,
                                 capture_output=True, timeout=90, check=True).stdout
            return pdf, digest, raw.decode("utf-8", "ignore").split("\f")
        except Exception as error:  # noqa: BLE001 - retry any transport or parse failure
            last = error
            time.sleep(2 * (attempt + 1))
    raise last


def load_done_codes(directories):
    done = set()
    for directory in directories:
        inventory = directory / "inventory.json"
        if not inventory.exists():
            continue
        for row in json.loads(inventory.read_text(encoding="utf-8")):
            done.add(row["code"])
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--companies", type=pathlib.Path, required=True)
    parser.add_argument("--skip-inventory", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--exclude", default="", help="comma-separated tickers to exclude")
    parser.add_argument("--target-groups", type=int, default=80)
    parser.add_argument("--max-codes", type=int, default=200)
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args()

    excluded = {code.strip() for code in args.exclude.split(",") if code.strip()}
    skipped = load_done_codes(args.skip_inventory) | load_done_codes([args.out])
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("pdf", "text"):
        (args.out / name).mkdir(exist_ok=True)
    (args.out / "companies.json").write_bytes(args.companies.read_bytes())

    catalog = json.loads(args.companies.read_text(encoding="utf-8"))
    progress_path = args.out / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {
        "groups": [], "attempted": [], "failed": {},
    }
    groups = set(progress["groups"])
    attempted = set(progress["attempted"])
    failed = dict(progress["failed"])

    inventory_path = args.out / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else []
    progress.setdefault("audit", [])

    client = httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT})
    cninfo = CNInfo(MemoryCache())
    try:
        for issuer in catalog:
            code = issuer["code"]
            if code in excluded or code in skipped or code in attempted:
                continue
            attempted.add(code)
            rows = []
            for year in (2022, 2023):
                try:
                    reports = [report for report in cninfo.reports(code, year, CUTOFF)
                               if report.kind == "original"]
                except Exception as error:  # noqa: BLE001
                    failed[f"{code}:{year}"] = f"query: {error}"
                    continue
                for report in reports:
                    try:
                        pdf, digest, pages = fetch_pdf(client, report.url)
                    except Exception as error:  # noqa: BLE001
                        failed[f"{code}:{year}:{report.id}"] = f"fetch: {error}"
                        continue
                    (args.out / "pdf" / f"{report.id}.pdf").write_bytes(pdf)
                    (args.out / "text" / f"{report.id}.txt").write_text("\f".join(pages), encoding="utf-8")
                    inventory.append({
                        "code": code, "year": year, "cutoff": CUTOFF.isoformat(),
                        "reports": [{
                            "id": report.id, "code": code, "year": year,
                            "published": report.published.isoformat(), "kind": report.kind,
                            "title": report.title, "url": report.url,
                            "pdf": f"pdf/{report.id}.pdf", "text": f"text/{report.id}.txt",
                            "sha256": digest,
                        }],
                    })
                    rows.append(parse_report(pages, code, year, report.id))
                    progress.setdefault("audit", []).append(rows[-1])
            if len(rows) == 2 and is_complete_pair(rows):
                groups.add(code)
            elif rows:
                failed[code] = "incomplete metrics"
            else:
                failed[code] = failed.get(code, "no original report")

            progress["groups"] = sorted(groups)
            progress["attempted"] = sorted(attempted)
            progress["failed"] = failed
            (args.out / "inventory.json").write_text(
                json.dumps(inventory, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            (args.out / "parser_audit.json").write_text(
                json.dumps(progress["audit"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({"code": code, "groups": len(groups), "attempted": len(attempted),
                              "failed": len(failed)}, ensure_ascii=False), flush=True)
            if len(attempted) >= args.max_codes or len(groups) >= args.target_groups:
                break
            time.sleep(args.sleep)
    finally:
        client.close()
    print(json.dumps({"done": True, "groups": len(groups), "attempted": len(attempted)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
