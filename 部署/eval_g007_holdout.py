"""Run G007 holdout cases end to end through the frozen workbench."""

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import httpx
import mongomock
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from advisor.api.app import create_app
from advisor.graph.deps import build_deps
from advisor.harness import Policy
from advisor.llm import DeepSeekClient
from advisor.settings import ROOT, Settings
from advisor.skills.research.filing_source import CNInfo, Report
from advisor.storage import Repository

try:
    from 部署.build_g007_holdout import _omitted_report_ids
except ModuleNotFoundError:  # 直接执行 部署/eval_g007_holdout.py 时脚本目录在 sys.path 首位
    from build_g007_holdout import _omitted_report_ids


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def dec(value):
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def equal(actual, expected, tolerance="0"):
    a, e = dec(actual), dec(expected)
    return a is not None and e is not None and abs(a - e) <= Decimal(tolerance)


class MultiSnapshot:
    """Merge several frozen source directories into one filings snapshot."""

    def __init__(self, directories):
        self.companies = {}
        self.files = {}
        self.reports_by_year = {}
        for directory in directories:
            companies = read_json(directory / "companies.json")
            self.companies.update({row["code"]: row for row in companies})
            inventory = read_json(directory / "inventory.json")
            omitted = _omitted_report_ids(inventory, lambda report: (
                directory / report["text"]).read_text(encoding="utf-8"))
            for row in inventory:
                reports = [report for report in row["reports"] if report["id"] not in omitted]
                if not reports:
                    continue
                row = row | {"reports": reports}
                key = (row["code"], row["year"])
                old = self.reports_by_year.get(key)
                if old is None or row.get("cutoff", "") > old[1].get("cutoff", ""):
                    self.reports_by_year[key] = (directory, row)
                for report in reports:
                    self.files[report["id"]] = (directory, report)

    def reports(self, code, year, as_of):
        if as_of < date(year + 1, 1, 1):
            return []
        found = self.reports_by_year.get((code, year))
        if found is None:
            return []
        _, row = found
        if as_of.isoformat() > row["cutoff"]:
            raise ValueError(f"公告快照未覆盖 {code} {year} 截至 {as_of}")
        return [Report.model_validate(report) for report in row["reports"]
                if report["published"] <= as_of.isoformat()]

    @lru_cache(maxsize=256)
    def pages(self, report_id):
        directory, row = self.files[report_id]
        pdf = (directory / row["pdf"]).read_bytes()
        if hashlib.sha256(pdf).hexdigest() != row["sha256"]:
            raise ValueError(f"公告快照哈希不匹配 {report_id}")
        return row["sha256"], (directory / row["text"]).read_text(encoding="utf-8").split("\f")


def plan_matches(case, plan):
    expected = case["expected_plan"]
    if not plan:
        return False
    if plan.get("mode") != expected["mode"] or plan.get("code") != expected["code"]:
        return False
    if str(plan.get("as_of")) != str(expected["as_of"]):
        return False
    if plan.get("company") not in (expected["company"], expected["code"]):
        return False
    if expected["mode"] == "lookup":
        return plan.get("metric") == expected["metric"] and plan.get("year") == expected["year"]
    if expected["mode"] == "ratio_change":
        return ((plan.get("years") or []) == expected["years"]
                and [s.get(k) for s in plan.get("steps") or [] for k in ("op", "left", "right")]
                == [s.get(k) for s in expected["steps"] for k in ("op", "left", "right")])
    return (
        sorted(plan.get("metrics") or []) == sorted(expected["metrics"])
        and (plan.get("years") or []) == expected["years"]
        and plan.get("operation") == expected["operation"]
        and (expected["mode"] != "verify_growth"
             or equal(plan.get("claimed_growth_pct"), expected["claimed_growth_pct"], "0.0001"))
    )


def evidence_matches(fact, cards):
    suffix = f"/{fact['announcement_id']}.pdf#page={fact['page']}".lower()
    return any(
        card["source_url"].lower().endswith(suffix)
        and any(metric["field"] == fact["metric"] and metric["unit"] == fact["unit"]
                and equal(metric["value"], fact["value"]) for metric in card["metrics"])
        for card in cards
    )


def answer_matches(case, answer):
    if answer is None:
        return False
    gold = case["gold"]
    category = case["category"]
    if category == "basic":
        return (equal(answer.get("original"), gold["value"])
                and answer.get("corrected") is None and answer.get("delta") is None
                and not answer.get("growth"))
    if category == "cross_period":
        rows = {row["metric"]: row for row in answer.get("growth") or []}
        metric = case["expected_plan"]["metrics"][0]
        row = rows.get(metric)
        return (row is not None and equal(row.get("prior"), gold["prior"])
                and equal(row.get("current"), gold["current"])
                and equal(row.get("growth_pct"), gold["growth_pct"], "0.01")
                and answer.get("claim_matches") is gold["claim_matches"])
    if category == "multi_step":
        return (equal(answer.get("prior_pct"), gold["prior_pct"], "0.01")
                and equal(answer.get("current_pct"), gold["current_pct"], "0.01")
                and equal(answer.get("delta_pp"), gold["delta_pp"], "0.01"))
    return (all(answer.get(k) is None for k in ("original", "corrected", "delta", "prior_pct", "current_pct", "delta_pp"))
            and not answer.get("growth"))


def grade(case, receipt):
    working = {(row["kind"], row["key"]): row["data"] for row in receipt["workspace"]}
    steps = [row["data"] for row in receipt["workspace"] if row["kind"] == "filing_tool"]
    cards = [step["result"]["card"] for step in steps if step.get("result", {}).get("card")]
    names = [step["tool"].removeprefix("filings.") for step in steps]
    run = working.get(("filing_run", "limits"), {})
    plan = run.get("failure_stage") != "plan" and plan_matches(case, working.get(("filing_plan", "request")))
    required = Counter(action.removeprefix("filings.") for action in case["expected_actions"])
    tools = not (required - Counter(names))
    tools = bool(tools) and all("error" not in step for step in steps)
    tools = bool(tools) and all(evidence_matches(fact, cards) for fact in case["gold"].get("facts") or [])
    if case["category"] == "anomaly":
        tools = bool(tools) and case["gold"]["stop_reason"] in run.get("stop_reason", "")
        visible = {report["id"] for step in steps if step["tool"] == "filings.list_reports"
                   for report in step.get("result", {}).get("reports", [])}
        tools = bool(tools) and visible == set(case["gold"]["visible_announcement_ids"])
    verified = working.get(("filing_answer", "verified"))
    answer_ok = answer_matches(case, verified)
    dossier = receipt.get("dossier", {}).get("dossier", {})
    expected_status = "partial" if case["category"] == "anomaly" else "committed"
    final_ok = bool(plan and tools and answer_ok and dossier.get("status") == expected_status)
    final_ok = final_ok and all(evidence_matches(fact, receipt.get("dossier", {}).get("evidence", []))
                                for fact in case["gold"].get("facts") or [])
    failure = None if plan else "plan"
    if plan and not tools:
        failure = "tools"
    elif plan and not final_ok:
        failure = "answer"
    return dict(plan_correct=plan, tools_correct=bool(plan and tools),
                result_correct=bool(plan and final_ok), answer_correct=answer_ok,
                failure=failure, steps=len(steps), stop_reason=run.get("stop_reason", ""))


def run_case(client, case, telemetry, timeout):
    def request(path, payload=None):
        response = client.post(path, json=payload) if payload is not None else client.get(path)
        response.raise_for_status()
        return response.json()

    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    task_id = request("/api/research", dict(question=case["question"], ticker=case["ticker"],
                                            as_of=case["query_date"]))["task_id"]
    root = f"/api/tasks/{task_id}"
    while True:
        task = request(root)
        if task["status"] in ("done", "failed", "cancelled", "waiting_approval"):
            break
        if time.monotonic() - started >= timeout:
            request(root + "/cancel", {})
            break
        time.sleep(0.2)
    receipt = dict(task=task, workspace=request(root + "/workspace"), audit=request(root + "/audit"),
                   started_utc=utc, elapsed_seconds=time.monotonic() - started,
                   model_responses=list(telemetry))
    if result := task.get("result"):
        if "dossier_key" in result:
            receipt["dossier"] = request(f"/api/dossiers/{result['dossier_key']}/{result['version']}")
    return receipt


def summarize(scores):
    def block(rows):
        return dict(total=len(rows),
                    plan_correct=sum(row["plan_correct"] for row in rows),
                    tools_correct=sum(row["tools_correct"] for row in rows),
                    result_correct=sum(row["result_correct"] for row in rows),
                    answer_correct=sum(row["answer_correct"] for row in rows),
                    failure_counts=dict(Counter(row["failure"] for row in rows if row["failure"])))

    return dict(all=block(scores),
                by_category={label: block([row for row in scores if row["category"] == label])
                             for label in sorted({row["category"] for row in scores})},
                by_language={label: block([row for row in scores if row["language"] == label])
                             for label in sorted({row["language"] for row in scores})})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sources", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:54409/v1")
    parser.add_argument("--model", default="qwen38-smoke")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--case", action="append")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = set(args.case or [])
    chosen = [case for case in cases if not wanted or case["task_id"] in wanted]
    if wanted and {case["task_id"] for case in chosen} != wanted:
        parser.error("指定的题号不在题库中")
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=str(args.dataset), dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                  model=args.model, sources=[str(path) for path in args.sources], timeout_seconds=args.timeout)
    config_path = args.output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        parser.error("输出目录的题库或配置发生变化")
    write_json(config_path, config)
    if args.score_only:
        scores = [dict(id=case["task_id"], category=case["category"], language=case["language"],
                       **grade(case, read_json(args.output / f"{case['task_id']}.json")))
                  for case in chosen if (args.output / f"{case['task_id']}.json").exists()]
        write_json(args.output / "scores.json", scores)
        write_json(args.output / "summary.json", summarize(scores))
        print(json.dumps(summarize(scores), ensure_ascii=False))
        return
    if not args.url:
        parser.error("运行案例需要 --url")
    snapshot = MultiSnapshot(args.sources)
    telemetry = []

    def response_hook(response):
        response.read()
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        telemetry.append(dict(status=response.status_code, model=payload.get("model"),
                              usage=payload.get("usage"), choices=payload.get("choices")))

    repo = Repository(mongomock.MongoClient(tz_aware=True)["g007_holdout"])
    repo.ensure_indexes()
    llm = DeepSeekClient(Settings(local_llm_base_url=args.url, local_llm_model=args.model))
    with httpx.Client(event_hooks={"response": [response_hook]}) as transport, patch.multiple(
        CNInfo,
        companies=lambda self: list(snapshot.companies.values()),
        reports=lambda self, code, year, as_of: snapshot.reports(code, year, as_of),
        pages=lambda self, report: snapshot.pages(report.id),
    ):
        llm._client = llm._client.with_options(http_client=transport)
        deps = build_deps(repo, llm, Policy.load(ROOT / "config"))
        with TestClient(create_app(deps, InMemorySaver())) as client:
            for case in chosen:
                path = args.output / f"{case['task_id']}.json"
                if path.exists():
                    continue
                telemetry.clear()
                receipt = run_case(client, case, telemetry, args.timeout)
                receipt["case"] = case
                write_json(path, receipt)
                print(case["task_id"], case["category"], case["language"], grade(case, receipt), flush=True)
    scores = [dict(id=case["task_id"], category=case["category"], language=case["language"],
                   **grade(case, read_json(args.output / f"{case['task_id']}.json")))
              for case in chosen if (args.output / f"{case['task_id']}.json").exists()]
    write_json(args.output / "scores.json", scores)
    write_json(args.output / "summary.json", summarize(scores))
    print(json.dumps(summarize(scores), ensure_ascii=False))


if __name__ == "__main__":
    main()
