from collections import Counter

from 部署.build_v3_sft import GROUP_COUNT, make_cases, shape_plan


def matrix():
    return [item for index in range(GROUP_COUNT) for item in shape_plan(index)]


def test_shape_plan_builds_600_cases_and_990_rows():
    cases = matrix()
    assert len(cases) == 600
    assert sum(1 if shape == "plan" else 2 for _, _, shape, _ in cases) == 990
    assert all(len(shape_plan(index)) == 5 for index in range(GROUP_COUNT))


def test_shape_plan_matches_language_and_category_quota():
    cases = matrix()
    categories = Counter((language, category) for language, category, _, _ in cases)
    assert categories == Counter({
        ("zh", "basic"): 125, ("zh", "cross_period"): 125,
        ("zh", "multi_step"): 125, ("zh", "anomaly"): 125,
        ("en", "basic"): 10, ("en", "cross_period"): 20,
        ("en", "multi_step"): 20, ("en", "anomaly"): 50,
    })


def test_shape_plan_matches_shape_quota():
    cases = matrix()
    shapes = Counter((language, shape) for language, _, shape, _ in cases)
    assert shapes == Counter({
        ("zh", "plan"): 175, ("zh", "plan_negative"): 150, ("zh", "trajectory"): 175,
        ("en", "plan"): 35, ("en", "plan_negative"): 30, ("en", "trajectory"): 35,
    })


def test_last_twenty_groups_add_one_chinese_case_each():
    for index in range(100, GROUP_COUNT):
        languages = [language for language, _, _, _ in shape_plan(index)]
        assert languages.count("zh") == 5
        assert "en" not in languages


def test_make_cases_have_required_keys():
    group = {
        "code": "000006", "company": "测试公司",
        "reports": {2020: {"id": "a", "published": "2021-04-01"},
                    2021: {"id": "b", "published": "2022-04-01"}},
    }
    cases = make_cases(group, 0)
    assert len(cases) == 5
    assert all({"case_id", "question", "plan", "shape", "as_of"} <= set(case) for case in cases)


def test_extra_cases_have_distinct_ids_and_questions():
    group = {
        "code": "000006", "company": "测试公司",
        "reports": {2020: {"id": "a", "published": "2021-04-01"},
                    2021: {"id": "b", "published": "2022-04-01"}},
    }
    cases = make_cases(group, 100)
    ids = [case["case_id"] for case in cases]
    questions = [case["question"] for case in cases]
    assert len(ids) == len(set(ids)) == 5
    assert len(questions) == len(set(questions)) == 5
    assert any(case_id.endswith("-extra") for case_id in ids)
