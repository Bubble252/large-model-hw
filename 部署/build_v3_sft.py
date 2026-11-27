"""Build v3 SFT rows from the v3 source pool.

Every row is one model call, matching inference: either a plan call or an answer call.
Answer rows carry the real tool receipts inside the user message.
"""

import argparse
import hashlib
import json
import pathlib
import subprocess
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch

import mongomock

from advisor.graph.deps import build_deps
from advisor.graph.filing_ratio import FilingRatioPlan, ratio_steps
from advisor.graph.filing_review import FilingPlan, research_filings
from advisor.graph.nodes import Nodes
from advisor.harness import Budget, Policy
from advisor.llm.client import json_messages
from advisor.settings import ROOT
from advisor.skills.research.filing_source import CNInfo, Report
from advisor.storage import Repository

CATEGORIES = ("basic", "cross_period", "multi_step", "anomaly")


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


class Snapshot:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.companies = read_json(self.root / "companies.json")
        self.groups = read_json(self.root / "inventory.json")
        self.files = {report["id"]: report for group in self.groups for report in group["reports"]}

    def reports(self, code, year, as_of):
        if as_of < date(year + 1, 1, 1):
            return []
        rows = [report for group in self.groups if group["code"] == code
                for report in group["reports"]
                if report["year"] == year and report["published"] <= as_of.isoformat()]
        return [Report.model_validate(row) for row in rows]

    def pages(self, report):
        row = self.files[report.id]
        pdf = (self.root / row["pdf"]).read_bytes()
        if hashlib.sha256(pdf).hexdigest() != row["sha256"]:
            raise ValueError(f"快照哈希不匹配：{report.id}")
        return row["sha256"], (self.root / row["text"]).read_text(encoding="utf-8").split("\f")


class Replay:
    """Return the reference plan and capture the exact prompt the runtime used."""

    def __init__(self, plan):
        self.plan = plan
        self.plan_messages = None
        self.answer_messages = None

    def json(self, role, system, user, schema):
        messages = json_messages(system, user, schema)
        if schema in (FilingPlan, FilingRatioPlan):
            self.plan_messages = messages
            return schema.model_validate(self.plan), 0
        self.answer_messages = messages
        return schema(), 0


def complete_groups(snapshot, limit):
    complete = set(read_json(snapshot.root / "progress.json")["groups"])
    groups = []
    for group in snapshot.groups:
        if group["code"] not in complete:
            continue
        by_year = {report["year"]: report for report in group["reports"] if report["kind"] == "original"}
        if not {2020, 2021} <= set(by_year):
            continue
        groups.append({"code": group["code"], "company": next(
            (row["zwjc"] for row in snapshot.companies if row["code"] == group["code"]), group["code"]),
            "reports": by_year})
        if limit and len(groups) >= limit:
            break
    return groups


def run_case(snapshot, case):
    replay = Replay(case["plan"])
    repo = Repository(mongomock.MongoClient(tz_aware=True)["v3"])
    policy = Policy.load(ROOT / "config")
    state = dict(task_id=case["case_id"], ticker=case["plan"]["code"], question=case["question"], as_of=case["as_of"],
                 company_name=case.get("company") or case["plan"]["company"],
                 budget=Budget(limits=policy.route("quick").budget).to_dict())
    with patch.multiple(
            CNInfo, companies=lambda self: snapshot.companies,
            reports=lambda self, code, year, as_of: snapshot.reports(code, year, as_of),
            pages=lambda self, report: snapshot.pages(report)):
        research_filings(Nodes(build_deps(repo, replay, policy)), state)
    working = repo.list_working(case["case_id"])
    verified = next((row["data"] for row in working if row["kind"] == "filing_answer" and row["key"] == "verified"), None)
    receipts = [row["data"] for row in working if row["kind"] == "filing_tool"]
    return replay, verified, receipts


GROUP_COUNT = 120
BILINGUAL_GROUPS = 100


def shape_plan(index):
    """Return (language, category, shape, variant) for one group in the 120-group matrix."""
    cases = [
        ("zh", "basic", "plan", "base"),
        ("zh", "cross_period", "plan_negative" if index < 25 else "trajectory", "base"),
        ("zh", "multi_step",
         "plan" if index < 50 else ("plan_negative" if index < 75 else "trajectory"), "base"),
        ("zh", "anomaly", "plan_negative" if index < 100 else "trajectory", "base"),
    ]
    if index < BILINGUAL_GROUPS:
        if index < 10:
            cases.append(("en", "basic", "plan", "base"))
        elif index < 15:
            cases.append(("en", "cross_period", "plan_negative", "base"))
        elif index < 30:
            cases.append(("en", "cross_period", "trajectory", "base"))
        elif index < 35:
            cases.append(("en", "multi_step", "plan", "base"))
        elif index < 50:
            cases.append(("en", "multi_step", "trajectory", "base"))
        elif index < 70:
            cases.append(("en", "anomaly", "plan", "base"))
        elif index < 95:
            cases.append(("en", "anomaly", "plan_negative", "base"))
        else:
            cases.append(("en", "anomaly", "trajectory", "base"))
    else:
        if index < 105:
            cases.append(("zh", "basic", "plan", "extra"))
        elif index < 110:
            cases.append(("zh", "cross_period", "trajectory", "extra"))
        elif index < 115:
            cases.append(("zh", "multi_step", "trajectory", "extra"))
        else:
            cases.append(("zh", "anomaly", "trajectory", "extra"))
    return cases


def make_cases(group, index):
    """Return one case dict per (language, category, shape, variant) slot."""
    code, name = group["code"], group["company"]
    current = group["reports"][2021]
    before = (date.fromisoformat(current["published"]) - timedelta(days=1)).isoformat()
    cases = []
    for language, category, shape, variant in shape_plan(index):
        suffix = "-extra" if variant == "extra" else ""
        case_id = f"v3-{code}-{category}-{language}{suffix}"
        if variant == "extra" and category == "basic":
            as_of = "2022-06-30"
            question = f"截至2022-06-30，{name} 2021年年报中加权平均净资产收益率的原值、单位和公告页码。"
            plan = dict(mode="lookup", company=name, code=code, metric="加权平均净资产收益率",
                        year=2021, as_of="2022-06-30", metrics=[], years=[])
        elif variant == "extra" and category == "cross_period":
            as_of = "2022-06-30"
            question = (f"请用{name} 2020 和 2021 年原年报，求 2021 年营业收入相对 2020 年的增长率，"
                        "并列出两年原值与计算式。")
            plan = dict(mode="growth", company=name, code=code, as_of=as_of,
                        metrics=["营业收入"], years=[2020, 2021], operation="relative")
        elif variant == "extra" and category == "multi_step":
            as_of = "2022-06-30"
            question = (f"请先分别计算{name} 2020 年和 2021 年经营活动现金流量净额占营业收入的比例，"
                        "再把 2021 年比例减去 2020 年比例，给出变化百分点。")
            plan = dict(mode="ratio_change", company=name, code=code, as_of=as_of,
                        years=[2020, 2021], steps=ratio_steps([2020, 2021]))
        elif variant == "extra" and category == "anomaly":
            as_of = "2022-06-30"
            question = (f"请核验“{name} 2021 年营业收入同比增长 9998.88%”这一说法，使用 2020 和 2021 年"
                        "原年报复算，并指出该说法是否成立。")
            plan = dict(mode="verify_growth", company=name, code=code, as_of=as_of,
                        metrics=["营业收入"], years=[2020, 2021], operation="relative",
                        claimed_growth_pct="9998.88")
        elif category == "basic":
            as_of = "2022-06-30"
            question = (f"截至2022-06-30，{name} 2021年年报中营业收入的原值、单位和公告页码。" if language == "zh"
                        else f"As of 2022-06-30, what is ticker {code}'s 2021 annual report revenue, "
                             "including the original value, unit, and page?")
            plan = dict(mode="lookup", company=name if language == "zh" else code, code=code,
                        metric="营业收入", year=2021, as_of="2022-06-30", metrics=[], years=[])
        elif category == "cross_period":
            if shape == "plan_negative":
                question = (f"截至{before}，请用{name} 2020 和 2021 年原年报计算 2021 年营业收入同比变化；"
                            "如果 2021 年报尚不可用，请说明缺少什么证据。" if language == "zh"
                            else f"As of {before}, compute ticker {code}'s 2021 revenue growth versus 2020 "
                                 "from the original annual reports; if the 2021 report is unavailable, "
                                 "state what evidence is missing.")
                as_of = before
            else:
                question = (f"请用{name} 2020 和 2021 年原年报，计算 2021 年营业收入相对 2020 年的同比变化，"
                            "列出两年原值和复算比例。" if language == "zh"
                            else f"Using ticker {code}'s original 2020 and 2021 annual reports, compute 2021 "
                                 "revenue growth versus 2020 and cite both source values.")
                as_of = "2022-06-30"
            plan = dict(mode="growth", company=name if language == "zh" else code, code=code, as_of=as_of,
                        metrics=["营业收入"], years=[2020, 2021], operation="relative")
        elif category == "multi_step":
            if shape == "plan_negative":
                question = (f"截至{before}，请用{name} 2020 和 2021 年原年报计算经营活动现金流量净额占营业收入"
                            "比例的变化；如果 2021 年报尚不可用，请说明缺少什么证据。" if language == "zh"
                            else f"As of {before}, compute ticker {code}'s change in operating cash flow / revenue "
                                 "ratio using the original 2020 and 2021 annual reports; if the 2021 report is "
                                 "unavailable, state what evidence is missing.")
                as_of = before
            else:
                question = (f"请用{name} 2020 和 2021 年原年报，分别计算经营活动现金流量净额占营业收入的比例，"
                            "再算 2021 年相较 2020 年变化了多少个百分点。" if language == "zh"
                            else f"Using ticker {code}'s original 2020 and 2021 annual reports, compute operating "
                                 "cash flow as a percentage of revenue for each year, then report the change in "
                                 "percentage points from 2020 to 2021.")
                as_of = "2022-06-30"
            plan = dict(mode="ratio_change", company=name if language == "zh" else code, code=code,
                        as_of=as_of, years=[2020, 2021], steps=ratio_steps([2020, 2021]))
        else:  # anomaly
            if shape == "trajectory":
                question = (f"请核验“{name} 2021 年营业收入同比增长 9999.99%”这一说法，使用 2020 和 2021 年"
                            "原年报复算，并指出该说法是否成立。" if language == "zh"
                            else f"Verify the claim that ticker {code}'s 2021 revenue grew 9999.99% versus 2020 "
                                 "using both original annual reports, and state whether the claim holds.")
                plan = dict(mode="verify_growth", company=name if language == "zh" else code, code=code,
                            as_of="2022-06-30", metrics=["营业收入"], years=[2020, 2021],
                            operation="relative", claimed_growth_pct="9999.99")
                as_of = "2022-06-30"
            else:
                question = (f"截至{before}，{name} 2021 年年报是否可用于核验营业收入？如果不可用，请说明缺少什么证据。"
                            if language == "zh" else
                            f"As of {before}, is ticker {code}'s 2021 annual report available to verify revenue? "
                            "If not, state what evidence is missing.")
                plan = dict(mode="lookup", company=name if language == "zh" else code, code=code,
                            metric="营业收入", year=2021, as_of=before, metrics=[], years=[])
                as_of = before
        cases.append(dict(case_id=case_id, language=language, category=category, shape=shape,
                          as_of=as_of, question=question, plan=plan,
                          translation="none" if language == "zh" else ("native" if category == "anomaly" else "manual")))
    return cases


def run_probe(snapshot, case):
    try:
        _, verified, _ = run_case(snapshot, case)
    except Exception:  # noqa: BLE001 - unsafe groups are a data property, not a crash
        return False
    return bool(isinstance(verified, dict) and any(
        verified.get(key) not in (None, [], {}) for key in
        ("growth", "prior_pct", "current_pct", "delta_pp")))


def probe_trajectory(snapshot, group):
    """Return True when the group can produce both a growth and a ratio answer."""
    code, name = group["code"], group["company"]
    growth = dict(case_id=f"probe-growth-{code}", language="zh", category="cross_period",
                  shape="trajectory", as_of="2022-06-30",
                  question=f"请用{name} 2020 和 2021 年原年报，计算 2021 年营业收入相对 2020 年的同比变化。",
                  plan=dict(mode="growth", company=name, code=code, as_of="2022-06-30",
                            metrics=["营业收入"], years=[2020, 2021], operation="relative"),
                  translation="none")
    ratio = dict(case_id=f"probe-ratio-{code}", language="zh", category="multi_step",
                 shape="trajectory", as_of="2022-06-30",
                 question=(f"请用{name} 2020 和 2021 年原年报，分别计算经营活动现金流量净额占营业收入的比例，"
                           "再算 2021 年相较 2020 年变化了多少个百分点。"),
                 plan=dict(mode="ratio_change", company=name, code=code, as_of="2022-06-30",
                           years=[2020, 2021], steps=ratio_steps([2020, 2021])),
                 translation="none")
    return run_probe(snapshot, growth) and run_probe(snapshot, ratio)


def trajectory_safe_map(snapshot, groups, cache_path):
    cache = {}
    if cache_path and cache_path.exists():
        cache = read_json(cache_path)
    changed = False
    for group in groups:
        if group["code"] not in cache:
            cache[group["code"]] = probe_trajectory(snapshot, group)
            changed = True
    if cache_path and changed:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return cache


def build_rows(snapshot, groups, tool_commit="unknown", safe_map=None):
    rows, failures = [], []
    safe_map = safe_map or {}
    groups = sorted(groups, key=lambda group: (safe_map.get(group["code"], True), group["code"]))
    for index, group in enumerate(groups):
        code, name = group["code"], group["company"]
        current = group["reports"][2021]
        for case in make_cases(group, index):
            try:
                replay, verified, receipts = run_case(snapshot, case)
            except Exception as error:  # noqa: BLE001 - record and keep building
                failures.append({"id": case["case_id"], "error": str(error)})
                continue
            if not replay.plan_messages:
                failures.append({"id": case["case_id"], "error": "缺少计划调用消息"})
                continue
            schema = FilingRatioPlan if case["plan"]["mode"] == "ratio_change" else FilingPlan
            plan_content = schema.model_validate(case["plan"]).model_dump_json(
                exclude_none=True, exclude_defaults=True)
            if case["shape"] == "plan":
                payloads = [("plan", plan_content, None)]
            else:
                if not replay.answer_messages or verified is None:
                    failures.append({"id": case["case_id"], "error": "缺少答案调用消息或已核验答案"})
                    continue
                payloads = [("plan", plan_content, None),
                            ("answer", json.dumps(verified, ensure_ascii=False, separators=(",", ":")), verified)]
            for row_kind, content, answer in payloads:
                messages = (replay.plan_messages if row_kind == "plan" else replay.answer_messages) + [
                    {"role": "assistant", "content": content}]
                gold = plan_content if row_kind == "plan" else answer
                rows.append({
                    "id": case["case_id"] + ("-plan" if row_kind == "plan" else "-answer"),
                    "messages": messages,
                    "meta": {"language": case["language"], "category": case["category"], "shape": case["shape"],
                             "case_id": case["case_id"], "row_kind": row_kind,
                             "translation": case["translation"],
                             "source_group": f"{code}:2020-2021",
                             "announcement_ids": [group["reports"][2020]["id"], current["id"]],
                             "gold_sha256": digest(gold), "receipts_sha256": digest(receipts),
                             "tool_commit": tool_commit},
                })
    return rows, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--tool-commit", default=None)
    parser.add_argument("--probe-cache", type=pathlib.Path, default=None)
    args = parser.parse_args()
    snapshot = Snapshot(args.pool)
    tool_commit = args.tool_commit
    if not tool_commit:
        try:
            tool_commit = subprocess.check_output(
                ["git", "rev-parse", "--short=7", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            tool_commit = "unknown"
    groups = complete_groups(snapshot, args.groups)
    safe_map = trajectory_safe_map(snapshot, groups, args.probe_cache or (args.pool / "trajectory_safe.json"))
    if len(groups) >= GROUP_COUNT:
        safe = sum(1 for group in groups if safe_map.get(group["code"]))
        if safe < 100:
            raise SystemExit(f"轨迹安全组只有 {safe} 个，少于 100 个，无法填满轨迹配额")
    rows, failures = build_rows(snapshot, groups, tool_commit, safe_map)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""), encoding="utf-8")
    (args.out / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "failures": len(failures)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
