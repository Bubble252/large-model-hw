from decimal import Decimal

import pytest

from 部署.build_public_sft_v2 import (
    Reject,
    _tat_source_positions,
    assign_rows,
    conv_turn_payload,
    dedupe_entries,
    normalize_conv_group,
    parse_tat_derivation,
)


def test_conv_followup_keeps_dialogue_context_and_normalized_group():
    turn = {
        "id": "Single_ACME/2020/page_4.pdf-2_2",
        "annotation": {
            "cur_type": "program_turn",
            "cur_program": "subtract(100, 80)",
            "cur_dial": ["revenue in 2020?", "what about 2019?", "what is the difference?"],
            "exe_ans": 20,
            "exe_ans_list": [100, 80, 20],
            "turn_ind": 2,
            "gold_ind": {"table_2": "revenue 2020 100 2019 80"},
        },
    }

    payload = conv_turn_payload(turn)

    assert payload["group"] == "ACME/2020"
    assert payload["question"] == "what is the difference?"
    assert payload["history"] == [
        {"question": "revenue in 2020?", "answer": 100},
        {"question": "what about 2019?", "answer": 80},
    ]
    assert payload["program"] == "subtract(100, 80)"


def test_conv_number_lookup_turn_is_not_misclassified_as_a_plan():
    turn = {
        "id": "Single_ACME/2020/page_4.pdf-2_1",
        "annotation": {"cur_type": "number_turn", "cur_program": "80", "cur_dial": ["what about 2019?"]},
    }

    with pytest.raises(Reject, match="not_program_turn"):
        conv_turn_payload(turn)


def test_tat_derivation_maps_evidence_and_reuses_prior_step():
    positions = {
        Decimal("74.5"): ["table_2.1@74.5"],
        Decimal("26.0"): ["table_2.2@26.0"],
    }

    steps, result = parse_tat_derivation("(74.5-26.0)/26.0", positions)

    assert steps == [
        {"op": "subtract", "left": "table_2.1@74.5", "right": "table_2.2@26.0"},
        {"op": "divide", "left": "#0", "right": "table_2.2@26.0"},
    ]
    assert result == "#1"


def test_tat_derivation_rejects_ambiguous_evidence_value():
    positions = {Decimal("10"): ["table_1.0@10", "table_3.0@10"]}

    with pytest.raises(Reject, match="ambiguous_operand"):
        parse_tat_derivation("10/2", positions)


def test_tat_derivation_handles_negative_compound_expression():
    positions = {
        Decimal("1.9"): ["table_4.2@1.9"],
        Decimal("5.6"): ["table_4.1@5.6"],
    }

    steps, result = parse_tat_derivation("-(1.9 + 5.6) / 2", positions)

    assert steps == [
        {"op": "add", "left": "table_4.2@1.9", "right": "table_4.1@5.6"},
        {"op": "multiply", "left": "const_-1", "right": "#0"},
        {"op": "divide", "left": "#1", "right": "const_2"},
    ]
    assert result == "#2"


def test_tat_unmapped_dev_context_uses_only_unique_literal_locations():
    document = {
        "table": {"uid": "doc-1", "table": [["year", "2020"], ["revenue", "25.0"]]},
        "paragraphs": [{"order": 1, "text": "Revenue was reported in millions."}],
    }

    _, positions = _tat_source_positions(document, {"facts": ["25.0"]})

    assert positions[Decimal("25.0")] == ["table_1.1@25.0"]


def test_group_assignment_never_splits_related_rows():
    rows = [
        {"group": "ACME/2020", "id": "a"},
        {"group": "ACME/2020", "id": "b"},
        {"group": "BETA/2020", "id": "c"},
    ]

    train, validation = assign_rows(rows, {"ACME/2020"})

    assert [row["id"] for row in train] == ["c"]
    assert [row["id"] for row in validation] == ["a", "b"]
    assert normalize_conv_group("Double_ACME/2020/page_4.pdf-2_1") == "ACME/2020"


def test_group_assignment_accepts_wrapped_build_records():
    rows = [
        {"item": {"id": "a"}, "audit": {"group": "ACME/2020"}},
        {"item": {"id": "b"}, "audit": {"group": "BETA/2020"}},
    ]

    train, validation = assign_rows(rows, {"ACME/2020"})

    assert [row["item"]["id"] for row in train] == ["b"]
    assert [row["item"]["id"] for row in validation] == ["a"]


def test_dedupe_entries_keeps_first_message_and_respects_blocked_hashes():
    entries = [
        {"item": {"messages": []}, "audit": {"id": "a", "messages_sha256": "same"}},
        {"item": {"messages": []}, "audit": {"id": "b", "messages_sha256": "same"}},
        {"item": {"messages": []}, "audit": {"id": "c", "messages_sha256": "blocked"}},
    ]

    kept, rejected = dedupe_entries(entries, {"blocked"})

    assert [row["audit"]["id"] for row in kept] == ["a"]
    assert rejected == 2
