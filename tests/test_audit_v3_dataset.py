import json

from 部署.audit_v3_dataset import audit


def row(case_id="v3-zh-0001", language="zh", category="basic", shape="plan", row_kind="plan"):
    if row_kind == "plan":
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"问题 {case_id}"},
            {"role": "assistant", "content": json.dumps({"mode": "lookup"})},
        ]
    else:
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": json.dumps({"question": f"问题 {case_id}", "values": []})},
            {"role": "assistant", "content": json.dumps({"original": "1"})},
        ]
    return {
        "id": f"{case_id}-{row_kind}",
        "messages": messages,
        "meta": {
            "language": language, "category": category, "shape": shape,
            "case_id": case_id, "row_kind": row_kind,
            "translation": "none" if language == "zh" else ("native" if category == "anomaly" else "manual"),
            "source_group": f"{case_id}:2020-2021", "announcement_ids": ["a-" + case_id],
            "gold_sha256": "g", "receipts_sha256": "r", "tool_commit": "e181ac1",
        },
    }


def case(case_id="v3-zh-0001", language="zh", category="basic", shape="plan"):
    rows = [row(case_id, language, category, shape, "plan")]
    if shape != "plan":
        rows.append(row(case_id, language, category, shape, "answer"))
    return rows


def test_valid_partial_dataset_passes():
    rows = case() + case("v3-zh-0002", category="anomaly", shape="trajectory")
    report = audit(rows, partial=True)
    assert report["passed"], report["errors"]
    assert report["cases"] == 2
    assert report["languages"] == {"zh": 2}
    assert report["rows"] == {"zh:answer": 1, "zh:plan": 2}


def test_duplicate_question_and_id_are_rejected():
    first = row()
    second = row("v3-zh-0002")
    second["messages"][1]["content"] = first["messages"][1]["content"]
    report = audit([first, second], partial=True)
    assert any("重复" in error for error in report["errors"])


def test_leaked_group_and_announcement_are_rejected():
    item = row()
    report = audit([item], excluded_groups={item["meta"]["source_group"]},
                   excluded_announcements=set(item["meta"]["announcement_ids"]), partial=True)
    assert any("source_group" in error for error in report["errors"])
    assert any("公告" in error for error in report["errors"])


def test_plan_row_rejects_two_assistants():
    item = row()
    item["messages"].append({"role": "assistant", "content": "{}"})
    report = audit([item], partial=True)
    assert any("计划行只能有 1 条" in error for error in report["errors"])


def test_answer_row_requires_plan_row():
    report = audit([row(row_kind="answer", shape="trajectory")], partial=True)
    assert any("缺少计划行" in error for error in report["errors"])


def test_non_plan_case_requires_answer_row():
    report = audit([row(shape="trajectory")], partial=True)
    assert any("需要一条答案行" in error for error in report["errors"])


def test_double_plan_row_is_rejected():
    report = audit([row(), row()], partial=True)
    assert any("重复计划行" in error for error in report["errors"])


def test_trajectory_answer_must_not_be_empty():
    rows = case(shape="trajectory")
    rows[1]["messages"][-1]["content"] = json.dumps({"original": None, "growth": []})
    report = audit(rows, partial=True)
    assert any("trajectory 答案不应全空" in error for error in report["errors"])


def test_english_requires_translation_marker():
    item = row(language="en", category="anomaly", shape="plan")
    item["meta"]["translation"] = None
    report = audit([item], partial=True)
    assert any("translation" in error for error in report["errors"])


def test_non_json_assistant_is_rejected():
    item = row()
    item["messages"][-1]["content"] = "not json"
    report = audit([item], partial=True)
    assert any("不是合法 JSON" in error for error in report["errors"])


def test_full_quota_is_enforced_only_without_partial():
    report = audit([row()], partial=True)
    assert report["passed"]
    report = audit([row()], partial=False)
    assert not report["passed"]
    assert any("配额不符" in error for error in report["errors"])
    assert any("行数不符" in error for error in report["errors"])
