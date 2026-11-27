"""Export only verified plan-node messages. Run from the G006 worktree root."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import mongomock

import dev_cases as dev
from eval_chinese_dev import FilingsSnapshot, grade, read_json, reference_plan, evidence_matches
from advisor.graph.deps import build_deps
from advisor.graph.filing_ratio import FilingRatioPlan, ratio_steps
from advisor.graph.filing_review import FilingPlan, research_filings
from advisor.graph.nodes import Nodes
from advisor.harness import Budget, Policy
from advisor.llm.client import json_messages
from advisor.settings import ROOT
from advisor.skills.research.filing_source import CNInfo
from advisor.storage import Repository

GOLD_PATH = Path(__file__).with_name("chinese_sft_gold.tsv")
VALIDATION = set("002568 000423 000538 002714 002572 002508 000729 000799".split())
# Entire issuers reserved. Formal case generation and grading are a later stage.
HOLDOUT = "002304 002557 002507 002311 002100 000848 600690 600309 600585 600019 601899 601857 600050 601088 600900".split()


def dump(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def rounded(value):
    return str(value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def ratio_case(growth):
    company = growth["company"]
    prompt = (f"请查{company}2022年及2023年原年报，按各年经营活动产生的现金流量净额占营业收入的比例，"
              "计算两年各自的百分比，以及2023年相对2022年变化了多少个百分点。用未舍入的比例求差，各结果保留两位小数并附页码。")
    facts = growth["expected"]["facts"]
    values = {(r["year"], r["metric"]): Decimal(r["value"]) for r in facts}
    prior, current = [values[y, dev.CASH] * 100 / values[y, dev.REVENUE] for y in (2022, 2023)]
    result = dict(prior_pct=rounded(prior), current_pct=rounded(current), delta_pp=rounded(current-prior))
    return growth | dict(id=f'ratio-{growth["code"]}', question=prompt, kind="ratio_change", mode="ratio_change",
                         expected={"facts": facts, "ratios": result},
                         expected_actions=["resolve_company", "list_reports", "list_reports", *(["locate_table", "read_value", "verify_citation"]*4),
                                           "ratio_pct", "ratio_pct", "subtract_pp"])


def expected_answer(case):
    known = case["expected"]
    if case["kind"] == "ratio_change":
        return known["ratios"]
    if case["kind"] == "missing":
        return {}
    if case["kind"] in ("lookup", "correction"):
        by_version = {r["version"]: r["value"] for r in known["facts"]}
        return dict(original=by_version["original"], corrected=by_version.get("after"), delta=known.get("delta"))
    values = {(r["year"], r["metric"]): r["value"] for r in known["facts"]}
    return dict(growth=[dict(metric=m, prior=values[case["previous_year"], m], current=values[case["year"], m],
                             growth_pct=known["growth_pct"][m]) for m in case["metrics"]],
                synchronized_growth=known["synchronous_growth"], claim_matches=known["claim_valid"])


class Replay:
    def __init__(self, case, plan):
        self.plan, self.answer = plan, expected_answer(case)
        self.messages = None

    def json(self, role, system, user, schema):
        if schema in (FilingPlan, FilingRatioPlan):
            value = schema.model_validate(self.plan)
            self.messages = json_messages(system, user, schema) + [
                {"role": "assistant", "content": value.model_dump_json(exclude_none=True, exclude_defaults=True)}]
            return value, 0
        return schema.model_validate(self.answer), 0


def choose_plan(case, dev_dir):
    if case["kind"] == "ratio_change":
        years = [case["previous_year"], case["year"]]
        return dict(company=case["company"], code=case["code"], as_of=case["query_date"],
                    mode="ratio_change", years=years, steps=ratio_steps(years)), {}
    file = dev_dir / "smoke-v2" / (case["id"] + ".json")
    if not file.is_file():
        return reference_plan(case), {}
    receipt = read_json(file)
    original = next((r["data"] for r in receipt["workspace"] if r["kind"] == "filing_plan"), None)
    scores = grade(case, receipt)
    provenance = dict(baseline_file=str(file), baseline_sha256=sha256(file.read_bytes()).hexdigest(),
                      baseline_plan=original, baseline_scores=scores)
    if scores["plan_correct"]:
        return original, provenance
    corrected = dev_dir / "replay" / file.name
    replacement = read_json(corrected)["intervention"]["fields"]["FilingPlan"]
    return replacement, provenance | dict(correction_file=str(corrected), correction_sha256=sha256(corrected.read_bytes()).hexdigest())


def verify(case, snapshot, plan):
    replay = Replay(case, plan)
    repo = Repository(mongomock.MongoClient(tz_aware=True)["sft"])
    policy = Policy.load(ROOT / "config")
    state = dict(task_id=case["id"], ticker=case["code"], question=case["question"], as_of=case["query_date"],
                 company_name=case["company"], budget=Budget(limits=policy.route("quick").budget).to_dict())
    with patch.multiple(CNInfo, companies=lambda self: snapshot.companies,
                        reports=lambda self, code, year, as_of: snapshot.reports(code, year, as_of),
                        pages=lambda self, report: snapshot.pages(report.id)):
        result = research_filings(Nodes(build_deps(repo, replay, policy)), state)
    working = repo.list_working(case["id"])
    steps = [r["data"] for r in working if r["kind"] == "filing_tool"]
    limits = next(r["data"] for r in working if r["kind"] == "filing_run")
    if case["kind"] == "ratio_change":
        names = [s["tool"].removeprefix("filings.") for s in steps]
        verified = (Counter(names) == Counter(case["expected_actions"]) and not limits["failure_stage"]
                    and all(evidence_matches(f, result["evidence"].values()) for f in case["expected"]["facts"]))
    else:
        receipt = dict(workspace=working)
        verified = grade(case, receipt)["tools_correct"]
        if case["kind"] != "missing":
            verified &= not limits["failure_stage"]
    return verified, replay.messages, dict(steps=steps, limits=limits, summary=result["draft"]["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("runs/g006-chinese-dev"))
    parser.add_argument("--output", type=Path, default=Path("runs/g006-sft/chinese"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    source = args.output / "source"
    if args.fetch:
        source.mkdir(parents=True, exist_ok=True)
        codes = [l.split()[0] for l in GOLD_PATH.read_text().splitlines()]
        dev.collect(source, codes=codes, correction_codes=[])
    dev_snap, new_snap = FilingsSnapshot(args.dev), FilingsSnapshot(source)
    for pinned in read_json(GOLD_PATH.with_name("chinese_sft_sources.json")):
        report = new_snap.files.get(pinned["id"], {})
        if any(report.get(key) != value for key, value in pinned.items()):
            raise ValueError(f"original filing differs from pinned inventory: {pinned['id']}")
    base = [json.loads(l) for l in (args.dev/"cases.jsonl").read_text().splitlines()]
    extra, _, _, _ = dev.build(source, GOLD_PATH.read_text(), include_correction=False)
    for i, case in enumerate(extra):
        case["id"] = f'new-{case["code"]}-{i%5+1}'
    dev_cases = base + [ratio_case(c) for c in base if c["kind"] == "growth"]
    train_extra = [c for c in extra if c["code"] not in VALIDATION]
    # Interleave by question type to introduce multiple extra issuers before filling the quota.
    train_extra.sort(key=lambda c: c["id"][-1])
    train_extra = [ratio_case(c) for c in train_extra if c["kind"] == "growth"] + train_extra
    validation = [c for c in extra if c["code"] in VALIDATION and c["id"][-1] != "3"]
    validation += [ratio_case(c) for c in validation if c["kind"] == "growth"]
    jobs = {"train": [(c, dev_snap) for c in dev_cases]+[(c, new_snap) for c in train_extra],
            "validation": [(c, new_snap) for c in validation]}
    proof_dir = args.output/"proof"
    proof_dir.mkdir(parents=True, exist_ok=True)
    seen, companies, metadata, excluded = set(), {}, {}, []
    for split, cases in jobs.items():
        rows, ids, kinds, companies[split] = [], [], Counter(), set()
        for case, snapshot in cases:
            if len(rows) == {"train":150, "validation":40}[split]:
                break
            plan, origin = choose_plan(case, args.dev)
            ok, messages, proof = verify(case, snapshot, plan)
            if not ok:
                excluded.append({"id":case["id"], **proof["limits"]})
                continue
            assert case["question"] not in seen
            seen.add(case["question"])
            companies[split].add(case["code"])
            ids.append(case["id"])
            kinds[case["kind"]] += 1
            reports = {r["announcement_id"] for r in case["expected"]["facts"]}
            reports.update(case["expected"].get("visible_announcement_ids") or [])
            reports.update(r["id"] for r in snapshot.reports_by_year[case["code"],case["year"]]["reports"])
            proof.update(case=case, plan=plan, baseline=origin, split=split,
                         source_pdf_sha256={k:snapshot.files[k]["sha256"] for k in sorted(reports)})
            (proof_dir/(case["id"]+".json")).write_text(dump(proof)+"\n")
            rows.append(dump({"messages":messages}))
        content = ("\n".join(rows)+"\n").encode()
        metadata[split] = dict(count=len(rows), issuers=sorted(companies[split]), kinds=kinds,
                               ids=ids, sha256=sha256(content).hexdigest())
        (args.output/(split+".jsonl")).write_bytes(content)
    if companies["train"] & companies["validation"] or set(HOLDOUT) & set.union(*companies.values()):
        raise ValueError("issuer splits intersect")
    metadata.update(holdout_reserved_issuers=HOLDOUT, excluded=excluded)
    (args.output/"manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    print([(s, metadata[s]["count"], metadata[s]["kinds"]) for s in jobs], "excluded", excluded)
    if (metadata["train"]["count"],metadata["validation"]["count"]) != (150,40):
        raise ValueError("verified split target not reached")


if __name__ == "__main__":
    main()
