"""Download annual reports and correction notices for the v3 source pool.

Year pair and cutoff are configurable so v3 never reuses a G007 group.
"""

import argparse
import json
import pathlib
import time
from datetime import date

import httpx

from advisor.skills.research.filing_source import CNInfo
from 部署.fetch_g007_sources import USER_AGENT, MemoryCache, fetch_pdf, is_complete_pair, parse_report


def load_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--years", default="2020,2021", help="two report years, comma separated")
    parser.add_argument("--cutoff", default="2022-06-30")
    parser.add_argument("--companies", type=pathlib.Path)
    parser.add_argument("--skip-inventory", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--exclude", default="", help="comma-separated tickers to exclude")
    parser.add_argument("--target-groups", type=int, default=80)
    parser.add_argument("--max-codes", type=int, default=50)
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args()

    years = tuple(int(year) for year in args.years.split(","))
    if len(years) != 2 or years[1] != years[0] + 1:
        raise SystemExit("--years 必须是连续两年，例如 2020,2021")
    cutoff = date.fromisoformat(args.cutoff)
    excluded = {code.strip() for code in args.exclude.split(",") if code.strip()}
    skipped = set()
    for directory in args.skip_inventory:
        skipped |= {row["code"] for row in load_json(directory / "inventory.json", [])}

    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("pdf", "text"):
        (args.out / name).mkdir(exist_ok=True)

    client = httpx.Client(timeout=30, headers={"User-Agent": USER_AGENT})
    cninfo = CNInfo(MemoryCache())
    try:
        catalog = (load_json(args.companies, []) if args.companies
                   else cninfo.companies())
        catalog = [row for row in catalog if row.get("code") and row["code"] not in excluded]
        write_json(args.out / "companies.json", catalog)

        progress_path = args.out / "progress.json"
        progress = load_json(progress_path, {"groups": [], "attempted": [], "failed": {}, "audit": []})
        groups, attempted, failed = set(progress["groups"]), set(progress["attempted"]), dict(progress["failed"])
        inventory_path = args.out / "inventory.json"
        inventory = load_json(inventory_path, [])
        known_codes = {row["code"] for row in inventory}

        for issuer in catalog:
            code = issuer["code"]
            if code in excluded or code in skipped or code in attempted or code in known_codes:
                continue
            attempted.add(code)
            rows, entries = [], []
            for year in years:
                try:
                    reports = cninfo.reports(code, year, cutoff)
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
                    entries.append({
                        "id": report.id, "code": code, "year": year,
                        "published": report.published.isoformat(), "kind": report.kind,
                        "title": report.title, "url": report.url,
                        "pdf": f"pdf/{report.id}.pdf", "text": f"text/{report.id}.txt",
                        "sha256": digest,
                    })
                    if report.kind == "original":
                        rows.append(parse_report(pages, code, year, report.id))
                        progress["audit"].append(rows[-1])
            if entries:
                inventory.append({
                    "code": code, "years": list(years), "cutoff": cutoff.isoformat(),
                    "reports": entries,
                    "corrections": sum(report["kind"] == "correction" for report in entries),
                })
                known_codes.add(code)
            originals = {row["year"] for row in rows}
            if len(originals) == len(years) and is_complete_pair(rows, years=years,
                                                                  metrics=("营业收入", "经营活动产生的现金流量净额")):
                groups.add(code)
            elif rows:
                failed[code] = "incomplete metrics"
            else:
                failed[code] = failed.get(code, "no original report")

            progress["groups"] = sorted(groups)
            progress["attempted"] = sorted(attempted)
            progress["failed"] = failed
            write_json(inventory_path, inventory)
            write_json(args.out / "parser_audit.json", progress["audit"])
            write_json(progress_path, progress)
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
