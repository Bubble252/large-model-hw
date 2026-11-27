"""Score G006 attempts and aggregate request timings and GPU telemetry."""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from eval_baseline import answer_matches, read_attempts
from mtp_ab import read_json


def citation_sets(answer, case):
    cited = answer.get("citations")
    if not isinstance(cited, list):
        return set(), False
    ids = set()
    for item in cited:
        match = re.fullmatch(r"\[?(\d+)\]?", str(item).strip())
        if match is None:
            return ids, False
        ids.add(int(match.group(1)))
    return ids, bool(ids) and ids <= set(case["citation_ids"])


def judge(case, attempt, reviews):
    result = {key: case[key] for key in ("id", "suite", "group", "stratum", "reference")}
    result.update(status=attempt["status"] if attempt else "unrun", correct=None)
    if not attempt or attempt["status"] != "ok":
        return result
    choice = attempt["reply"]["choices"][0]
    if choice["finish_reason"] != "stop":
        result["status"] = "truncated" if choice["finish_reason"] == "length" else "nonstop"
        return result
    try:
        answer = json.loads(choice["message"]["content"])
    except (json.JSONDecodeError, TypeError):
        result["status"] = "invalid_json"
        return result
    if not isinstance(answer, dict) or "answer" not in answer:
        result["status"] = "invalid_schema"
        return result
    result["answer"] = answer
    value = answer["answer"]
    if case["suite"] == "FinDVer":
        if type(value) is not bool:
            result["status"] = "invalid_schema"
            return result
        result["correct"] = value == case["reference"]
    elif case["suite"] == "FinQA":
        result["correct"] = answer_matches(value, answer.get("unit"), case["reference"])
        result["display_reference"] = case["display_reference"]
        result["reference_program"] = case["program"]
    else:
        if not isinstance(value, str) or not value.strip():
            result["status"] = "invalid_schema"
            return result
        if case["id"] in reviews:
            result["review"], result["review_note"] = reviews[case["id"]]
            if result["review"] in ("correct", "partial", "wrong"):
                result["correct"] = result["review"] == "correct"

    if "citation_ids" in case:
        ids, valid = citation_sets(answer, case)
        gold = set(case["citation_ids"])
        result["citation_ids"] = sorted(ids)
        result["citations_valid"] = valid
        result["citation_recall"] = len(ids & gold) / len(gold) if gold else None
    return result


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "mean": fmean(values), "p50": ordered[math.ceil(len(ordered) * 0.50) - 1],
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1], "max": ordered[-1],
    }


def cluster_interval(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["correct"] is not None:
            groups[row["group"]].append(row["correct"])
    clusters = [(sum(values), len(values)) for values in groups.values()]
    if len(clusters) < 8:
        return {"clusters": len(clusters), "ci95": None}
    rng = random.Random(6006)
    fractions = []
    for _ in range(2000):
        draw = rng.choices(clusters, k=len(clusters))
        fractions.append(sum(x[0] for x in draw) / sum(x[1] for x in draw))
    fractions.sort()
    return {"clusters": len(clusters), "ci95": [fractions[49], fractions[1949]]}


def quality(rows):
    statuses = Counter(row["status"] for row in rows)
    reviews = Counter(row.get("review", "unreviewed") for row in rows
                      if row["suite"] == "FinanceBench" and row["status"] == "ok")
    scored = [r for r in rows if r["correct"] is not None]
    citation_rows = [r for r in rows if "citations_valid" in r]
    confusion = Counter(
        f"{str(r['reference']).lower()}->{str(r['answer']['answer']).lower()}"
        for r in scored if r["suite"] == "FinDVer"
    )
    return {
        "total": len(rows), "statuses": statuses, "correct": sum(r["correct"] for r in scored),
        "scored": len(scored), **cluster_interval(rows), "confusion": confusion,
        "reviews": reviews, "citation_id_valid": sum(r["citations_valid"] for r in citation_rows),
        "citation_id_scored": len(citation_rows),
        "mean_citation_recall": fmean(r["citation_recall"] for r in citation_rows) if citation_rows else None,
    }


def performance(attempts):
    completed = [r for r in attempts if r["status"] == "ok"]
    timings = [r["reply"]["timings"] for r in completed]
    usage = [r["reply"]["usage"] for r in completed]
    prompt_ms = sum(r["prompt_ms"] for r in timings)
    decode_ms = sum(r["predicted_ms"] for r in timings)
    drafts = sum(r.get("draft_n", 0) for r in timings)
    accepted = sum(r.get("draft_n_accepted", 0) for r in timings)
    return {
        "attempts": len(attempts), "requests": len(completed),
        "inference_seconds": sum(r["seconds"] for r in completed),
        "case_seconds": sum(r["case_seconds"] for r in attempts),
        "request_seconds_stats": stats([r["seconds"] for r in completed]),
        "prompt_ms_stats": stats([r["prompt_ms"] for r in timings]),
        "decode_ms_stats": stats([r["predicted_ms"] for r in timings]),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "processed_prompt_tokens": sum(r["prompt_n"] for r in timings),
        "cached_tokens": sum(u.get("prompt_tokens_details", {}).get("cached_tokens", 0) for u in usage),
        "output_tokens": sum(u["completion_tokens"] for u in usage),
        "prompt_token_stats": stats([u["prompt_tokens"] for u in usage]),
        "output_token_stats": stats([u["completion_tokens"] for u in usage]),
        "prompt_tok_s": 1000 * sum(r["prompt_n"] for r in timings) / prompt_ms if prompt_ms else None,
        "decode_tok_s": 1000 * sum(r["predicted_n"] for r in timings) / decode_ms if decode_ms else None,
        "draft_tokens": drafts, "accepted_draft_tokens": accepted,
        "mtp_acceptance": accepted / drafts if drafts else None,
    }


def integrate_power(samples, start, end):
    joules = covered = 0.0
    for (left, power_left), (right, power_right) in zip(samples, samples[1:]):
        if not 0 < right - left <= 3:
            continue
        a, b = max(left, start), min(right, end)
        if b <= a:
            continue
        slope = (power_right - power_left) / (right - left)
        joules += (b - a) * (power_left + slope * ((a + b) / 2 - left))
        covered += b - a
    return joules, covered


def gpu_resources(attempts, directory):
    by_session = defaultdict(list)
    for attempt in attempts:
        by_session[attempt["session"]].append(attempt)
    resources = {}
    for session, rows in by_session.items():
        launcher = (directory / f"{session}.log").read_text()
        run_dir = re.search(r"^Run directory: (.+)$", launcher, re.M)
        if not run_dir:
            continue
        raw = directory / "telemetry" / Path(run_dir[1]).name
        if not (raw / "gpu-telemetry.csv").is_file():
            continue
        with (raw / "gpu-telemetry.csv").open(newline="") as stream:
            samples = list(csv.DictReader(stream, skipinitialspace=True))
        for row in samples:
            row["epoch"] = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        start = min(r["case_started_ns"] for r in rows) / 1e9
        end = max(r["case_ended_ns"] for r in rows) / 1e9
        window = [r for r in samples if start <= r["epoch"] <= end]
        power = [(r["epoch"], float(r["power.draw [W]"])) for r in samples if r["power.draw [W]"] != "[N/A]"]
        joules, covered = integrate_power(power, start, end)
        fields = ("power.draw [W]", "utilization.gpu [%]", "utilization.memory [%]", "temperature.gpu",
                  "memory.used [MiB]", "clocks.current.sm [MHz]", "clocks.current.memory [MHz]")
        peak = re.search(r"Sampled server GPU peak \(MiB\): (\d+)", launcher)
        resources[session] = {
            "gpu_uuid": samples[0]["uuid"], "driver": samples[0]["driver_version"],
            "gpu_name": samples[0]["name"], "gpu_samples": len(window), "seconds": end - start,
            "launched_sample_seconds": samples[-1]["epoch"] - samples[0]["epoch"],
            "gpu_hours": (end - start) / 3600, "server_peak_mib": int(peak[1]) if peak else None,
            "joules": joules, "wh": joules / 3600, "power_coverage": covered / (end - start),
            "power_covered_seconds": covered,
            "sampling_interval_seconds": stats([b["epoch"] - a["epoch"] for a, b in zip(samples, samples[1:])]),
            "board_stats": {field: stats([float(r[field]) for r in window if r[field] != "[N/A]"]) for field in fields},
        }
    return resources


def report(cases, directory, reviews, stem):
    attempts = read_attempts(directory / "attempts.jsonl")
    latest = {r["id"]: r for r in attempts}
    rows = [judge(case, latest.get(case["id"]), reviews) for case in cases]
    suites = {}
    for suite in ("FinDVer", "FinQA", "FinanceBench"):
        selected = [r for r in rows if r["suite"] == suite]
        selected_attempts = [a for a in attempts if a["suite"] == suite]
        suites[suite] = {
            "quality": quality(selected),
            "strata": {key: quality([r for r in selected if r["stratum"] == key])
                       for key in sorted({r["stratum"] for r in selected})},
            "performance": performance(selected_attempts),
        }
    lengths = {}
    completed = [r for r in attempts if r["status"] == "ok"]
    for left, right in ((0, 768), (768, 1536), (1536, 2560), (2560, 4096), (4096, math.inf)):
        selected = [r for r in completed if left <= r["reply"]["usage"]["prompt_tokens"] < right]
        if selected:
            lengths[f"{left}-{right}"] = performance(selected)
    report_data = {
        "suites": suites, "performance": performance(attempts), "performance_by_prompt_length": lengths,
        "gpu": gpu_resources(attempts, directory),
    }
    (directory / f"{stem}-scores.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    (directory / f"{stem}-summary.json").write_text(json.dumps(report_data, indent=2) + "\n", encoding="utf-8")


def review_template(cases, attempts, destination):
    latest = {row["id"]: row for row in attempts}
    fields = ("id", "company", "question_type", "question", "reference", "justification",
              "evidence", "model_answer", "model_citations", "grade", "note")
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            if case["suite"] != "FinanceBench":
                continue
            attempt = latest.get(case["id"])
            answer = {}
            if attempt and attempt["status"] == "ok":
                try:
                    answer = json.loads(attempt["reply"]["choices"][0]["message"]["content"])
                except (json.JSONDecodeError, TypeError, KeyError, IndexError):
                    pass
            if not isinstance(answer, dict):
                answer = {}
            writer.writerow({
                "id": case["id"], "company": case["group"], "question_type": case["stratum"],
                "question": case["question"], "reference": case["reference"],
                "justification": case.get("justification") or "",
                "evidence": "\n".join(case["evidence"]), "model_answer": answer.get("answer", ""),
                "model_citations": json.dumps(answer.get("citations", []), ensure_ascii=False),
                "grade": "", "note": "",
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--only-attempted", action="store_true")
    parser.add_argument("--make-review-template", action="store_true")
    parser.add_argument("--stem", default="eval")
    args = parser.parse_args()
    reviews = {}
    if args.reviews:
        with args.reviews.open(newline="", encoding="utf-8-sig") as stream:
            reviews = {r["id"]: (r["grade"], r["note"]) for r in csv.DictReader(stream)}
    cases = read_json(args.cases)
    if args.only_attempted:
        ids = {r["id"] for r in read_attempts(args.directory / "attempts.jsonl")}
        cases = [case for case in cases if case["id"] in ids]
    if args.make_review_template:
        review_template(cases, read_attempts(args.directory / "attempts.jsonl"),
                        args.directory / "financebench-review.csv")
    report(cases, args.directory, reviews, args.stem)


if __name__ == "__main__":
    main()
