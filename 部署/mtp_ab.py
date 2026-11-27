"""Prepare and run a paired single-GPU MTP trial against the G005 server."""

import argparse
import json
import math
import os
import random
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from statistics import median
from urllib.request import ProxyHandler, Request, build_opener


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_cases(repos):
    rng = random.Random(6006)

    @lru_cache(maxsize=24)
    def report_context(report):
        return read_json(repos / "FinDVer/financial_reports" / report)["context"]

    cases = []
    seen_reports = set()
    fd_rows = read_json(repos / "FinDVer/data/testmini.json")
    for subset in ("ie", "numeric"):
        for label in (False, True):
            pool = [row for row in fd_rows if row["subset"] == subset and row["entailment_label"] is label]
            rng.shuffle(pool)
            group = []
            for row in pool:
                if row["report"] in seen_reports:
                    continue
                paragraphs = report_context(row["report"])
                evidence = [
                    f"[{index}] {paragraphs[index]['context']}" for index in row["relevant_context"]
                ]
                if sum(map(len, evidence)) > 8_000:
                    continue
                question = row["statement"] + (
                    '\nDecide whether the statement is supported. Return JSON with "answer" '
                    '(boolean), "citations" (list of paragraph IDs), and "reason" (one sentence).'
                )
                group.append(dict(suite="FinDVer", id=row["example_id"], question=question,
                                  evidence=evidence, reference=label, document=row["report"]))
                seen_reports.add(row["report"])
                if len(group) == 3:
                    break
            assert len(group) == 3, (subset, label)
            cases.extend(group)

    fq_rows = read_json(repos / "FinQA/dataset/dev.json")
    for steps in (1, 2, 3):
        pool = [row for row in fq_rows if min(row["qa"]["program"].count("("), 3) == steps
                and type(row["qa"]["exe_ans"]) in (int, float)]
        rng.shuffle(pool)
        for row in pool[:2]:
            evidence = row["pre_text"] + [" | ".join(cells) for cells in row["table"]] + row["post_text"]
            question = row["qa"]["question"] + (
                '\nReturn JSON with "answer" (numeric result, at the scale asked), '
                '"unit" (string), and "calculation" (short expression).'
            )
            cases.append(dict(suite="FinQA", id=row["id"], question=question,
                              evidence=evidence, reference=row["qa"]["exe_ans"],
                              document=row["id"].rsplit("-", 1)[0]))

    fb_path = repos / "financebench/data/financebench_open_source.jsonl"
    fb_rows = [json.loads(line) for line in fb_path.read_text(encoding="utf-8").splitlines() if line]
    seen_companies = set()
    for kind in ("metrics-generated", "domain-relevant", "novel-generated"):
        pool = [row for row in fb_rows if row["question_type"] == kind]
        rng.shuffle(pool)
        group = []
        for row in pool:
            if row["company"] in seen_companies:
                continue
            evidence = [f"[{i}] {item['evidence_text']}" for i, item in enumerate(row["evidence"])]
            if not evidence or sum(map(len, evidence)) > 8_000:
                continue
            question = row["question"] + (
                '\nReturn JSON with "answer" (brief string) and "citations" (list of evidence IDs).'
            )
            group.append(dict(suite="FinanceBench", id=row["financebench_id"], question=question,
                              evidence=evidence, reference=row["answer"], document=row["doc_name"]))
            seen_companies.add(row["company"])
            if len(group) == 2:
                break
        assert len(group) == 2, kind
        cases.extend(group)

    rng.shuffle(cases)
    return cases


def case_payload(case):
    return {
        "model": "qwen38-smoke",
        "messages": [
            {"role": "system", "content": "Use the supplied financial evidence. Output one JSON object."},
            {"role": "user", "content": "\n".join(case["evidence"]) + "\n\n" + case["question"]},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "max_tokens": 256,
        "seed": 6006,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def post_json(port, path, request_body):
    request = Request(f"http://127.0.0.1:{port}{path}",
                      json.dumps(request_body).encode(), {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=90) as response:
        return json.load(response)


def request_case(port, case):
    started_at_unix_ns = time.time_ns()
    start = time.monotonic()
    reply = post_json(port, "/v1/chat/completions", case_payload(case))
    return {
        "id": case["id"], "suite": case["suite"], "seconds": time.monotonic() - start,
        "started_at_unix_ns": started_at_unix_ns, "ended_at_unix_ns": time.time_ns(), "reply": reply,
    }


def run_arm(out, cases, gpu, label, draft_max):
    smoke = Path(__file__).with_name("smoke.sh")
    env = dict(os.environ, MTP_DRAFT_MAX=str(draft_max), ALLOW_ALLOCATED_SHARED_GPU="0", GPU_TELEMETRY="1")
    with (out / f"{label}-launcher.log").open("w", encoding="utf-8") as log:
        launcher = subprocess.Popen(
            ["bash", str(smoke), str(gpu), "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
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
                raise RuntimeError(f"{label}: model failed to start; see {log.name}")
            request_case(port, {"id": "warmup", "suite": "warmup", "evidence": ["Revenue was 12."],
                                "question": 'Return the revenue as JSON with an "answer" key.'})
            with (out / f"{label}.jsonl").open("w", encoding="utf-8") as result_file:
                for count, case in enumerate(cases, start=1):
                    result = request_case(port, case)
                    result_file.write(json.dumps(result) + "\n")
                    result_file.flush()
                    print(f"{label}: {count}/{len(cases)} {case['id']} {result['seconds']:.2f}s", flush=True)
        finally:
            if launcher.poll() is None:
                launcher.stdin.write("\n")
                launcher.stdin.flush()
            stdout, _ = launcher.communicate(timeout=30)
            log.write(stdout)
        if launcher.returncode:
            raise RuntimeError(f"{label} launcher exited {launcher.returncode}; see {log.name}")


def grade(case, row):
    choice = row["reply"]["choices"][0]
    try:
        answer = json.loads(choice["message"]["content"])
    except (json.JSONDecodeError, TypeError):
        return None, None
    if type(answer) is not dict or "answer" not in answer or choice["finish_reason"] != "stop":
        return None, None
    value = answer["answer"]
    if case["suite"] == "FinDVer" and type(value) is bool:
        return answer, value == case["reference"]
    if case["suite"] == "FinQA" and type(value) in (int, float):
        return answer, math.isclose(value, case["reference"], rel_tol=1e-4, abs_tol=1e-4)
    return answer, None


def summarize(cases, directory):
    arm_rows = {}
    for arm in ("off", "mtp2"):
        rows = [json.loads(line) for line in (directory / f"{arm}.jsonl").read_text().splitlines()]
        if [(row["suite"], row["id"]) for row in rows] != [
            (case["suite"], case["id"]) for case in cases
        ]:
            raise ValueError(f"{arm}: case IDs do not match the prepared cohort")
        arm_rows[arm] = rows

    stats = {}
    for suite in ("all", "FinDVer", "FinQA", "FinanceBench"):
        indices = [i for i, case in enumerate(cases) if suite in ("all", case["suite"])]
        stats[suite] = {}
        for arm, rows in arm_rows.items():
            selected = [rows[i] for i in indices]
            grades = [grade(cases[i], rows[i]) for i in indices]
            elapsed = [row["seconds"] for row in selected]
            timings = [row["reply"]["timings"] for row in selected]
            stats[suite][arm] = {
                "count": len(selected),
                "seconds": sum(elapsed),
                "median_seconds": median(elapsed),
                "json_completed": sum(answer is not None for answer, _ in grades),
                "strict_label_or_number_scored": sum(score is not None for _, score in grades),
                "strict_label_or_number_matches": sum(score is True for _, score in grades),
                "completion_tokens": sum(row["reply"]["usage"]["completion_tokens"] for row in selected),
                "decode_tok_s": 1000 * sum(timing["predicted_n"] for timing in timings)
                / sum(timing["predicted_ms"] for timing in timings),
                "draft_tokens": sum(timing.get("draft_n", 0) for timing in timings),
                "accepted_draft_tokens": sum(timing.get("draft_n_accepted", 0) for timing in timings),
            }
        stats[suite]["paired"] = {
            "mtp_faster_count": sum(arm_rows["mtp2"][i]["seconds"] < arm_rows["off"][i]["seconds"] for i in indices),
            "changed_json_count": sum(
                grade(cases[i], arm_rows["off"][i])[0] != grade(cases[i], arm_rows["mtp2"][i])[0]
                for i in indices
            ),
            "changed_strict_match_count": sum(
                grade(cases[i], arm_rows["off"][i])[1] != grade(cases[i], arm_rows["mtp2"][i])[1]
                for i in indices
            ),
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("repos", type=Path)
    prepare.add_argument("cases", type=Path)
    run = sub.add_parser("run")
    run.add_argument("cases", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("gpu", type=int)
    run.add_argument("--modes", nargs="+", choices=("off", "mtp2"), default=["off", "mtp2"])
    report = sub.add_parser("report")
    report.add_argument("cases", type=Path)
    report.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        args.cases.write_text(json.dumps(select_cases(args.repos), indent=2) + "\n", encoding="utf-8")
    elif args.command == "run":
        cases = read_json(args.cases)
        for mode in args.modes:
            run_arm(args.output, cases, args.gpu, mode, 2 if mode == "mtp2" else 0)
    else:
        print(json.dumps(summarize(read_json(args.cases), args.output), indent=2))


if __name__ == "__main__":
    main()
