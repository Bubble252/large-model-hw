"""Run frozen Chinese development cases through the workbench research API."""

import argparse
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time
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
from eval_results import performance, stats


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class FilingsSnapshot:
    def __init__(self, directory):
        self.directory = directory
        self.companies = read_json(directory / "companies.json")
        self.reports_by_year = {}
        self.files = {}
        for row in read_json(directory / "inventory.json"):
            if not row.get("error"):
                key = (row["code"], row["year"])
                old = self.reports_by_year.get(key)
                if old is None or row["cutoff"] > old["cutoff"]:
                    self.reports_by_year[key] = row
                self.files.update((report["id"], report) for report in row["reports"])

    def reports(self, code, year, as_of):
        if as_of < date(year + 1, 1, 1):
            return []
        row = self.reports_by_year.get((code, year))
        if row is None or as_of.isoformat() > row["cutoff"]:
            raise ValueError(f"公告快照未覆盖 {code} {year} 截至 {as_of}")
        return [Report.model_validate(report) for report in row["reports"] if report["published"] <= as_of.isoformat()]

    @lru_cache(maxsize=12)
    def pages(self, report):
        row = self.files[report]
        pdf = (self.directory / row["pdf"]).read_bytes()
        if hashlib.sha256(pdf).hexdigest() != row["sha256"]:
            raise ValueError(f"公告快照哈希不匹配 {report}")
        return row["sha256"], (self.directory / row["text"]).read_text(encoding="utf-8").split("\f")


def numeric_equal(actual, expected, tolerance="0"):
    if actual is None or expected is None:
        return actual is expected
    try:
        return abs(Decimal(str(actual)) - Decimal(str(expected))) <= Decimal(tolerance)
    except (InvalidOperation, ValueError):
        return False


def plan_matches(case, plan):
    if not plan or plan.get("code") != case["code"]:
        return False
    years = [case["previous_year"], case["year"]] if case.get("previous_year") else [case["year"]]
    mode = case["kind"]
    if mode == "missing":
        mode = case.get("mode", "growth" if len(years) == 2 else "lookup")
    metrics = plan.get("metrics") or [plan.get("metric")]
    return (
        plan.get("mode") == mode and plan.get("as_of") == case["query_date"]
        and plan.get("company") in (case["company"], case["code"])
        and (plan.get("years") or [plan.get("year")]) == years
        and sorted(metrics) == sorted(case["metrics"])
        and (len(years) == 1 or plan.get("operation") == "relative")
        and (mode != "verify_growth" or numeric_equal(plan.get("claimed_growth_pct"), case.get("claim_pct")))
    )


def evidence_matches(fact, cards):
    suffix = f"/{fact['announcement_id']}.pdf#page={fact['page']}".lower()
    return any(
        card["source_url"].lower().endswith(suffix)
        and any(
            metric["field"] == fact["metric"] and metric["unit"] == fact["unit"]
            and numeric_equal(metric["value"], fact["value"])
            for metric in card["metrics"]
        )
        for card in cards
    )


def answer_matches(case, answer):
    expected = case["expected"]
    if answer is None:
        return False
    if case["kind"] == "missing":
        return all(answer.get(k) is None for k in ("original", "corrected", "delta", "claim_matches",
                                                    "synchronized_growth")) and not answer.get("growth")
    if case["kind"] in ("lookup", "correction"):
        facts = {fact["version"]: fact["value"] for fact in expected["facts"]}
        return (
            numeric_equal(answer.get("original"), facts["original"])
            and numeric_equal(answer.get("corrected"), facts.get("after"))
            and numeric_equal(answer.get("delta"), expected.get("delta"))
        )
    growth = {row["metric"]: row for row in answer.get("growth", [])}
    if set(growth) != set(expected["growth_pct"]):
        return False
    facts = {(fact["year"], fact["metric"]): fact["value"] for fact in expected["facts"]}
    return (
        all(numeric_equal(growth[metric]["growth_pct"], value, "0.01")
            and numeric_equal(growth[metric]["prior"], facts[case["previous_year"], metric])
            and numeric_equal(growth[metric]["current"], facts[case["year"], metric])
            for metric, value in expected["growth_pct"].items())
        and answer.get("synchronized_growth") is expected.get("synchronous_growth")
        and answer.get("claim_matches") is expected.get("claim_valid")
    )


def grade(case, receipt):
    working = {(row["kind"], row["key"]): row["data"] for row in receipt["workspace"]}
    steps = [row["data"] for row in receipt["workspace"] if row["kind"] == "filing_tool"]
    cards = [step["result"]["card"] for step in steps if step.get("result", {}).get("card")]
    names = [step["tool"].removeprefix("filings.") for step in steps]
    run = working.get(("filing_run", "limits"), {})
    plan = run.get("failure_stage") != "plan" and plan_matches(case, working.get(("filing_plan", "request")))
    required = Counter(action.removeprefix("filings.") for action in case["expected_actions"])
    if case["kind"] in ("growth", "verify_growth"):
        required.update(align_values=len(case["metrics"]) - 1, compute_change=len(case["metrics"]) - 1)
    if case["kind"] == "verify_growth":
        required["verify_growth_claim"] = 1
    tools = not (required - Counter(names))
    tools &= all(evidence_matches(fact, cards) for fact in case["expected"]["facts"])
    tools &= all("error" not in step for step in steps)
    if case["kind"] == "missing":
        tools &= case["expected"]["stop_reason"] in run.get("stop_reason", "")
        visible = {report["id"] for step in steps if step["tool"] == "filings.list_reports"
                   for report in step.get("result", {}).get("reports", [])}
        tools &= visible == set(case["expected"]["visible_announcement_ids"])
    else:
        tools &= answer_matches(case, working.get(("filing_answer", "verified")))
    dossier = receipt.get("dossier", {}).get("dossier", {})
    model_ok = answer_matches(case, working.get(("filing_answer", "model")))
    final_ok = model_ok and tools and dossier.get("status") == (
        "partial" if case["kind"] == "missing" else "committed"
    )
    final_ok &= all(evidence_matches(fact, receipt.get("dossier", {}).get("evidence", []))
                    for fact in case["expected"]["facts"])
    failure = None
    if not plan:
        failure = "plan"
    elif not tools:
        failure = "tools"
    elif not final_ok:
        failure = "answer"
    return dict(plan_correct=plan, tools_correct=bool(plan and tools), result_correct=bool(plan and final_ok),
                failure=failure, steps=len(steps), stop_reason=run.get("stop_reason", ""))


def run_case(client, case, telemetry, timeout):
    def request(path, payload=None):
        response = client.post(path, json=payload) if payload is not None else client.get(path)
        response.raise_for_status()
        return response.json()

    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    task_id = request("/api/research", dict(question=case["question"], ticker=case["code"], as_of=case["query_date"]))["task_id"]
    root = f"/api/tasks/{task_id}"
    while True:
        task = request(root)
        if task["status"] in ("done", "failed", "cancelled", "waiting_approval"):
            break
        if time.monotonic() - started >= timeout:
            request(root + "/cancel", {})
            break
        time.sleep(0.20)
    receipt = dict(task=task, workspace=request(root + "/workspace"), audit=request(root + "/audit"),
                   started_utc=utc, elapsed_seconds=time.monotonic() - started, model_responses=list(telemetry))
    if result := task.get("result"):
        if "dossier_key" in result:
            receipt["dossier"] = request(f"/api/dossiers/{result['dossier_key']}/{result['version']}")
    return receipt


def summarize(scores, output):
    attempts = []
    retries = Counter()
    response_status = Counter()
    for score in scores:
        receipt = read_json(output / f"{score['id']}.json")
        for reply in receipt["model_responses"]:
            status = "ok" if reply.get("usage") and reply.get("timings") else "http_error"
            attempts.append(dict(status=status, case_seconds=0, seconds=0, reply=reply))
            for choice in reply.get("choices") or []:
                response_status[choice.get("finish_reason", "unknown")] += 1
        for row in receipt["audit"]:
            if row["kind"] == "llm":
                status = row["status"]
                retries[f"llm:{status}"] += 1
    categories = {}
    for label in ("all", *sorted({row["kind"] for row in scores})):
        selected = scores if label == "all" else [row for row in scores if row["kind"] == label]
        categories[label] = dict(total=len(selected),
                                 plan_correct=sum(row["plan_correct"] for row in selected),
                                 tools_correct=sum(row["tools_correct"] for row in selected),
                                 result_correct=sum(row["result_correct"] for row in selected),
                                 failure_counts=Counter(row["failure"] for row in selected if row["failure"]))
    perf = performance(attempts)
    for key in ("inference_seconds", "case_seconds", "request_seconds_stats"):
        perf.pop(key)
    return dict(categories=categories,
                tool_steps=stats([row["steps"] for row in scores]),
                latency_seconds=stats([row["elapsed_seconds"] for row in scores]),
                elapsed_sum_seconds=sum(row["elapsed_seconds"] for row in scores),
                framework_llm_status=retries, model_finish_reasons=response_status, inference=perf)


def save_scores(cases, output):
    scores = []
    for case in cases:
        path = output / f"{case['id']}.json"
        if path.exists():
            receipt = read_json(path)
            scores.append(dict(id=case["id"], kind=case["kind"], elapsed_seconds=receipt["elapsed_seconds"],
                               **grade(case, receipt)))
    write_json(output / "scores.json", scores)
    if scores:
        write_json(output / "summary.json", summarize(scores, output))
    print(f"{len(scores)} / {len(cases)} cases", flush=True)


def reference_plan(case):
    plan = dict(mode=case["mode"], company=case["company"], code=case["code"], as_of=case["query_date"])
    if case["previous_year"]:
        plan.update(years=[case["previous_year"], case["year"]], metrics=case["metrics"], operation="relative",
                    claimed_growth_pct=case["claim_pct"])
    else:
        plan.update(year=case["year"], metric=case["metrics"][0])
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--replay-from", type=Path, help="replay recorded model failures with a single corrected node")
    parser.add_argument("--model", default="qwen38-smoke")
    parser.add_argument("--case", action="append")
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_file = args.dataset / "cases.jsonl"
    cases = [json.loads(line) for line in dataset_file.read_text(encoding="utf-8").splitlines()]
    assert len({case["id"] for case in cases}) == len(cases)
    if args.score_only:
        save_scores(cases, args.output)
        return
    if not args.url:
        parser.error("运行案例需要 --url")
    wanted = set(args.case or [])
    chosen = [case for case in cases if not wanted or case["id"] in wanted]
    if not chosen or (wanted and {case["id"] for case in chosen} != wanted):
        parser.error("指定的题号不在题库中")
    config = dict(model=args.model, dataset_sha256=hashlib.sha256(dataset_file.read_bytes()).hexdigest(), route="auto",
                  timeout_seconds=args.timeout, evidence="CNInfo frozen snapshots", concurrency=1)
    if args.replay_from:
        config["replay_from"] = str(args.replay_from.resolve())
        if args.replay_from.resolve() == args.output.resolve():
            parser.error("纠正回放需要新目录")
    config_path = args.output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        parser.error("输出目录的题库或配置发生变化")
    write_json(config_path, config)
    snapshot = FilingsSnapshot(args.dataset)
    telemetry = []

    def response_hook(response):
        response.read()
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        telemetry.append(dict(status=response.status_code, model=payload.get("model"), usage=payload.get("usage"),
                              timings=payload.get("timings"), choices=payload.get("choices")))

    repo = Repository(mongomock.MongoClient(tz_aware=True)["g006_chinese_dev"])
    repo.ensure_indexes()
    llm = DeepSeekClient(Settings(local_llm_base_url=args.url, local_llm_model=args.model))
    intervention = {}
    original_json = llm.json

    def replay_json(role, system, user, schema):
        if schema.__name__ in intervention:
            return schema.model_validate(intervention[schema.__name__]), 0
        return original_json(role, system, user, schema)

    if args.replay_from:
        llm.json = replay_json
    with httpx.Client(event_hooks={"response": [response_hook]}) as transport, patch.multiple(
        CNInfo,
        companies=lambda self: snapshot.companies,
        reports=lambda self, code, year, as_of: snapshot.reports(code, year, as_of),
        pages=lambda self, report: snapshot.pages(report.id),
    ):
        llm._client = llm._client.with_options(http_client=transport)
        deps = build_deps(repo, llm, Policy.load(ROOT / "config"))
        with TestClient(create_app(deps, InMemorySaver())) as client:
            for case in chosen:
                path = args.output / f"{case['id']}.json"
                if path.exists():
                    continue
                intervention.clear()
                original_path = None
                if args.replay_from:
                    original_path = args.replay_from / path.name
                    if not original_path.is_file():
                        continue
                    original = read_json(original_path)
                    failure = grade(case, original)["failure"]
                    if failure == "plan":
                        intervention["FilingPlan"] = reference_plan(case)
                    elif failure == "answer":
                        verified = next(row["data"] for row in original["workspace"]
                                        if row["kind"] == "filing_answer" and row["key"] == "verified")
                        intervention["FilingAnswer"] = verified
                    else:
                        continue
                telemetry.clear()
                receipt = run_case(client, case, telemetry, args.timeout)
                receipt["case"] = case
                if original_path:
                    receipt["intervention"] = dict(original_receipt=str(original_path), fields=dict(intervention))
                write_json(path, receipt)
                print(case["id"], case["kind"], grade(case, receipt), flush=True)
    save_scores(cases, args.output)


if __name__ == "__main__":
    main()
