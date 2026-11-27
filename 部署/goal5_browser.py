"""Drive and record the two G005 cases through the workbench."""
import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


CASES = (
    ("correction", "2025-05-30", "截至 2025 年 5 月 30 日，江波龙 2024 年加权平均净资产收益率更正了多少？"),
    ("lookup", "2025-03-20", "截至 2025 年 3 月 20 日，江波龙 2024 年年度报告披露的加权平均净资产收益率是多少？"),
)


def capture(page, base, output, label, cutoff, question, model):
    def get(path):
        response = page.request.get(base + path)
        assert response.ok, (path, response.status)
        return response.json()

    page.goto(base + "/new")
    page.locator("form textarea").fill(question)
    page.locator("form input[type=date]").fill(cutoff)
    with page.expect_response(lambda r: r.url.endswith("/api/research") and r.request.method == "POST") as submitted:
        page.get_by_role("button", name="开始研究").click()
    response = submitted.value
    assert response.ok, (response.status, response.text())
    task_id = response.json()["task_id"]
    api_task = f"/api/tasks/{task_id}"
    deadline = time.monotonic() + 240
    while True:
        task = get(api_task)
        if task["status"] in ("done", "failed", "cancelled", "waiting_approval") or time.monotonic() > deadline:
            break
        page.wait_for_timeout(1000)
    run = dict(expected_model=model, task=task, workspace=get(api_task + "/workspace"), audit=get(api_task + "/audit"))
    receipt = output / f"{label}-{task_id}.json"
    receipt.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    assert task["status"] == "done", task
    path = f"/dossiers/{task['result']['dossier_key']}/{task['result']['version']}"
    page.get_by_role("link", name=re.compile("查看底稿")).click()
    page.wait_for_url("**" + path)
    page.reload()
    dossier = get("/api" + path)
    run["dossier"] = dossier
    receipt.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = dossier["dossier"]["summary"]
    page.get_by_text(summary, exact=True).first.wait_for()
    if model:
        calls = {row["name"]: row for row in run["audit"] if row["kind"] == "llm"}
        for name in ("plan_filing_review", "answer_filing_review"):
            assert calls[name]["model"] == model and calls[name]["status"] == "ok"
    steps = sorted((r["data"] for r in run["workspace"] if r["kind"] == "filing_tool"), key=lambda r: r["step"])
    limits = next(r["data"] for r in run["workspace"] if r["kind"] == "filing_run")
    assert limits["tool_steps"] == len(steps) <= limits["max_tool_steps"] == 12
    assert limits["max_retries_per_tool"] == 2 and dossier["dossier"]["as_of"] == cutoff
    if label == "correction":
        assert all(text in summary for text in ("31.27%", "7.92%", "下降 23.35 个百分点")), summary
        assert len(steps) == 12
        assert steps[1]["result"]["reports"][0]["id"] == steps[2]["args"]["original_id"] == steps[3]["args"]["report_id"]
        assert steps[2]["result"]["matches"][0]["report"]["id"] == steps[5]["args"]["report_id"]
        assert steps[3]["result"]["location_id"] == steps[4]["args"]["location_id"]
        assert steps[4]["result"]["card"]["id"] == steps[7]["args"]["original_evidence_id"]
        assert steps[7]["result"]["alignment_id"] == steps[8]["args"]["alignment_id"]
        assert {e["source_url"].split("#")[-1] for e in dossier["evidence"]} == {"page=10", "page=2"}
        page.get_by_role("button", name=re.compile("^证据")).click()
        assert page.locator('a[href*="cninfo.com.cn/"][href*="#page="]').count() == 2
    else:
        assert cutoff in summary and "未找到该期年报" in summary, summary
        assert [s["tool"] for s in steps] == ["filings.resolve_company", "filings.list_reports"]
        assert steps[1]["result"]["reports"] == [] and not dossier["evidence"]
    page.screenshot(path=str(output / f"{label}-{task_id}.png"), full_page=True)
    print(f"{label} {task_id} {len(steps)} steps {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18657")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--browser", default="/usr/bin/microsoft-edge")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--expect-model")
    model.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.browser)
        page = browser.new_page()
        try:
            for label, cutoff, question in CASES:
                capture(page, args.url.rstrip("/"), args.output, label, cutoff, question, args.expect_model)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
