from 部署.eval_plan_holdout import parse_json, score_plan


def test_lookup_plan_scores_identity_fields():
    expected = {"mode": "lookup", "company": "示例酒业", "code": "600999", "as_of": "2024-06-30",
                "metric": "营业收入", "year": 2023}
    correct = {**expected, "company": "600999", "metric": "营业收入", "year": 2023}
    assert score_plan(expected, correct) == (True, [])
    assert score_plan(expected, {**correct, "year": 2022}) == (False, ["year"])


def test_growth_plan_ignores_metric_order_but_checks_period_and_operation():
    expected = {"mode": "growth", "company": "示例酒业", "code": "600999", "as_of": "2024-06-30",
                "metrics": ["营业收入", "经营活动产生的现金流量净额"], "years": [2022, 2023],
                "operation": "relative"}
    actual = {**expected, "metrics": list(reversed(expected["metrics"]))}
    assert score_plan(expected, actual)[0]
    assert score_plan(expected, {**actual, "years": [2023, 2022]})[1] == ["years"]
    assert score_plan(expected, {**actual, "operation": None})[1] == ["operation"]


def test_verify_growth_checks_claimed_percentage():
    expected = {"mode": "verify_growth", "company": "示例酒业", "code": "600999", "as_of": "2024-06-30",
                "metrics": ["营业收入"], "years": [2022, 2023], "operation": "relative",
                "claimed_growth_pct": "25.85"}
    assert score_plan(expected, {**expected, "claimed_growth_pct": "25.85001"})[0]
    assert score_plan(expected, {**expected, "claimed_growth_pct": "25.86"})[1] == ["claimed_growth_pct"]


def test_ratio_plan_checks_step_order_and_references():
    steps = [{"op": "ratio_pct", "left": "cash_2022", "right": "revenue_2022"},
             {"op": "ratio_pct", "left": "cash_2023", "right": "revenue_2023"},
             {"op": "subtract_pp", "left": "#1", "right": "#0"}]
    expected = {"mode": "ratio_change", "company": "示例酒业", "code": "600999", "as_of": "2024-06-30",
                "years": [2022, 2023], "steps": steps}
    assert score_plan(expected, {**expected, "steps": steps})[0]
    broken = [*steps[:2], {**steps[2], "left": "#0", "right": "#1"}]
    assert score_plan(expected, {**expected, "steps": broken})[1] == ["steps"]


def test_parse_json_accepts_fenced_and_plain_objects():
    assert parse_json('{"mode": "lookup"}') == {"mode": "lookup"}
    assert parse_json('```json\n{"mode": "lookup"}\n```') == {"mode": "lookup"}
    assert parse_json('说明如下：\n{"mode": "lookup"}\n') == {"mode": "lookup"}
