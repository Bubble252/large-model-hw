from 部署.prepare_g006_training_data import (
    allocate_proportionally,
    replay_count,
    replay_step_quotas,
    select_balanced,
    stratified_select,
)


def record(identifier, source, steps, evidence="table"):
    return {
        "item": {"messages": [{"role": "user", "content": identifier}]},
        "audit": {
            "id": identifier,
            "source": source,
            "steps": steps,
            "evidence_type": evidence,
            "messages_sha256": f"hash-{identifier}",
        },
    }


def test_replay_is_twenty_percent_of_chinese_count():
    assert replay_count(150) == 30
    assert replay_count(151) == 31
    assert replay_count(0) == 0


def test_replay_step_quotas_scale_original_ratio():
    assert replay_step_quotas(30) == {"complex": 13, "two": 9, "one": 8}
    assert sum(replay_step_quotas(31).values()) == 31


def test_proportional_allocation_preserves_total_and_capacity():
    allocation = allocate_proportionally({"table": 80, "table-text": 20}, 53)

    assert allocation == {"table": 42, "table-text": 11}
    assert sum(allocation.values()) == 53


def test_stratified_selection_is_deterministic_and_keeps_evidence_mix():
    records = [record(f"table-{i}", "TAT-QA", 1, "table") for i in range(8)]
    records += [record(f"mixed-{i}", "TAT-QA", 1, "table-text") for i in range(2)]

    first = stratified_select(records, 5, seed=6006, namespace="one")
    second = stratified_select(list(reversed(records)), 5, seed=6006, namespace="one")

    assert [x["audit"]["id"] for x in first] == [x["audit"]["id"] for x in second]
    assert {x["audit"]["evidence_type"] for x in first} == {"table", "table-text"}


def test_balanced_selection_keeps_all_nontat_and_complex_tat():
    records = [record(f"finqa-{i}", "FinQA", 1) for i in range(3)]
    records += [record(f"conv-{i}", "ConvFinQA", 2) for i in range(2)]
    records += [record(f"complex-{i}", "TAT-QA", 3) for i in range(2)]
    records += [record(f"two-{i}", "TAT-QA", 2) for i in range(4)]
    records += [record(f"one-{i}", "TAT-QA", 1) for i in range(4)]

    selected = select_balanced(records, one_quota=2, two_quota=3, seed=6006)
    ids = {x["audit"]["id"] for x in selected}

    assert {"finqa-0", "finqa-1", "finqa-2", "conv-0", "conv-1"} <= ids
    assert {"complex-0", "complex-1"} <= ids
    assert sum(x["audit"]["source"] == "TAT-QA" and x["audit"]["steps"] == 1 for x in selected) == 2
    assert sum(x["audit"]["source"] == "TAT-QA" and x["audit"]["steps"] == 2 for x in selected) == 3
