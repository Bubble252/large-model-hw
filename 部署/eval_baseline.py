"""Freeze public benchmark cases and run a resumable G006 baseline."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.error import HTTPError, URLError

from mtp_ab import case_payload, post_json, read_json, request_case, select_cases


COUNTS = {"FinDVer": 700, "FinQA": 883, "FinanceBench": 150}
PERCENT_UNITS = {"%", "percent", "percentage", "pct", "percentage points", "percent points", "pp"}


def answer_matches(value, unit, reference):
    if isinstance(reference, str):
        return isinstance(value, str) and value.strip().casefold() == reference.casefold()
    if type(value) not in (int, float, str):
        return False
    raw = str(value).strip().replace(",", "")
    percent = raw.endswith("%") or str(unit).strip().casefold() in PERCENT_UNITS
    try:
        number = float(raw.removesuffix("%"))
    except ValueError:
        return False
    return math.isclose(number / 100 if percent else number, reference, rel_tol=1e-4, abs_tol=1e-4)


def prepare(repos, destination):
    @lru_cache(maxsize=8)
    def paragraphs(report):
        return read_json(repos / "FinDVer/financial_reports" / report)["context"]

    cases = []
    for row in read_json(repos / "FinDVer/data/testmini.json"):
        evidence = [f"[{i}] {paragraphs(row['report'])[i]['context']}" for i in row["relevant_context"]]
        question = (row["statement"] + '\nDecide if the statement is supported. Return JSON with '
                    '"answer" (boolean), "citations" (list of paragraph IDs), and "reason" (one sentence).')
        cases.append(dict(suite="FinDVer", id=row["example_id"], question=question, evidence=evidence,
                          group=row["report"], stratum=row["subset"], reference=row["entailment_label"],
                          citation_ids=row["relevant_context"]))
    for row in read_json(repos / "FinQA/dataset/dev.json"):
        qa = row["qa"]
        evidence = row["pre_text"] + [" | ".join(cells) for cells in row["table"]] + row["post_text"]
        question = (qa["question"] + '\nReturn JSON with "answer" (number or yes/no), "unit", and '
                    '"calculation" (short expression). For a decimal ratio use unit "ratio"; for a '
                    'percentage such as 15% use numeric 15 and unit "%". Preserve the requested scale.')
        steps = qa["program"].count("(")
        cases.append(dict(suite="FinQA", id=row["id"], question=question, evidence=evidence,
                          group=row["id"].split("/")[0], stratum="3+" if steps >= 3 else str(steps),
                          reference=qa["exe_ans"], display_reference=qa.get("answer"), program=qa["program"]))
    fb = repos / "financebench/data/financebench_open_source.jsonl"
    for line in fb.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        evidence = [f"[{i}] {e['evidence_text']}" for i, e in enumerate(row["evidence"])]
        question = (row["question"] + '\nReturn JSON with "answer" (brief string with necessary '
                    'facts, units and explanation) and "citations" (list of evidence IDs).')
        cases.append(dict(suite="FinanceBench", id=row["financebench_id"], question=question, evidence=evidence,
                          group=row["company"], stratum=row["question_type"], reference=row["answer"],
                          document=row["doc_name"], justification=row.get("justification"),
                          citation_ids=list(range(len(evidence)))))
    assert Counter(case["suite"] for case in cases) == COUNTS
    assert len({case["id"] for case in cases}) == len(cases)
    pilot_ids = {case["id"] for case in select_cases(repos)}
    for case in cases:
        case["pilot"] = case["id"] in pilot_ids
    destination.write_text(json.dumps(cases, ensure_ascii=False) + "\n", encoding="utf-8")


def read_attempts(path):
    if not path.exists():
        return []
    with path.open("rb+") as stream:
        rows = []
        while line := stream.readline():
            try:
                rows.append(json.loads(line))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n"):
                    raise
                stream.truncate(stream.tell() - len(line))
            else:
                if not line.endswith(b"\n"):
                    stream.write(b"\n")
        return rows


def consume_case(port, case, context):
    stamp = time.time_ns()
    started = time.monotonic()
    payload = case_payload(case)
    prompt_tokens = None
    try:
        prompt = post_json(port, "/apply-template", payload)["prompt"]
        prompt_tokens = len(post_json(port, "/tokenize", {"content": prompt, "add_special": True})["tokens"])
        if prompt_tokens + payload["max_tokens"] + 8 > context:
            status, response = "over_budget", {}
        else:
            response = request_case(port, case)
            status = "ok"
    except HTTPError as error:
        status = "http_error"
        response = {"error": f"HTTP {error.code}: {error.read(2048).decode(errors='replace')}"}
    except (TimeoutError, URLError, ConnectionError, socket.timeout) as error:
        status, response = "transport_error", {"error": str(error)}
    return {
        "id": case["id"], "suite": case["suite"], "status": status,
        "context": context, "preflight_tokens": prompt_tokens,
        "case_started_ns": stamp, "case_ended_ns": time.time_ns(),
        "case_seconds": time.monotonic() - started, **response,
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"context": args.context, "gpu": args.gpu, "mtp": 2,
                "case_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "request_sha256": hashlib.sha256(Path(__file__).with_name("mtp_ab.py").read_bytes()).hexdigest(),
                "launcher_sha256": hashlib.sha256(Path(__file__).with_name("smoke.sh").read_bytes()).hexdigest()}
    manifest = args.output / "config.json"
    if manifest.exists() and read_json(manifest) != settings:
        raise ValueError("Existing output was created under a different evaluation configuration")
    if not manifest.exists():
        manifest.write_text(json.dumps(settings, indent=2) + "\n")

    cases = read_json(args.cases)
    if args.pilot:
        cases = [case for case in cases if case["pilot"]]
    if args.overflow_from:
        ids = {r["id"] for r in read_attempts(args.overflow_from) if r["status"] == "over_budget"}
        cases = [case for case in cases if case["id"] in ids]
    output = args.output / "attempts.jsonl"
    latest = {row["id"]: row for row in read_attempts(output)}
    pending = [case for case in cases if case["id"] not in latest or
               (latest[case["id"]]["status"] == "transport_error" and latest[case["id"]]["attempt"] < 2)]
    if not pending:
        print(f"Already complete: {len(cases)} cases", flush=True)
        return

    name = f"session-{time.time_ns()}"
    env = dict(os.environ, MTP_DRAFT_MAX="2", EVAL_CONTEXT_TOKENS=str(args.context),
               ALLOW_ALLOCATED_SHARED_GPU="0", GPU_TELEMETRY="1")
    with (args.output / f"{name}.log").open("w") as log, output.open("a", encoding="utf-8") as sink:
        launcher = subprocess.Popen(
            ["bash", str(Path(__file__).with_name("smoke.sh")), str(args.gpu), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
        )
        try:
            for line in launcher.stdout:
                log.write(line)
                log.flush()
                ready = re.search(r"Model ready on 127\.0\.0\.1:(\d+)", line)
                if ready:
                    port = int(ready.group(1))
                    break
            else:
                raise RuntimeError(f"Model failed to start. See {log.name}")
            warmup = {"id": "warmup", "suite": "warmup", "evidence": ["Revenue was 12."],
                      "question": 'Return JSON with an "answer" key.'}
            request_case(port, warmup)
            failures = 0
            for index, case in enumerate(pending, start=1):
                prior = latest.get(case["id"], {}).get("attempt", 0)
                for attempt in range(prior + 1, 3):
                    row = dict(consume_case(port, case, args.context), session=name, attempt=attempt)
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                    sink.flush()
                    if row["status"] != "transport_error":
                        break
                failures = failures + 1 if row["status"] in ("transport_error", "http_error") else 0
                if index == 1 or index == len(pending) or index % 25 == 0 or args.pilot:
                    print(f"{name} {index}/{len(pending)} {case['suite']} {row['status']}", flush=True)
                if failures >= 3:
                    raise RuntimeError("Three consecutive inference failures. Inspect server log before resuming.")
            time.sleep(1.1)
        finally:
            if launcher.poll() is None:
                launcher.stdin.write("\n")
                launcher.stdin.flush()
            stdout, _ = launcher.communicate(timeout=30)
            log.write(stdout)
        if launcher.returncode:
            raise RuntimeError(f"Launcher exited {launcher.returncode}. See {log.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("repos", type=Path)
    make.add_argument("destination", type=Path)
    evaluate = commands.add_parser("run")
    evaluate.add_argument("cases", type=Path)
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("gpu", type=int)
    evaluate.add_argument("--context", type=int, default=4096)
    evaluate.add_argument("--pilot", action="store_true")
    evaluate.add_argument("--overflow-from", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.repos, args.destination)
    else:
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        run(args)


if __name__ == "__main__":
    main()
