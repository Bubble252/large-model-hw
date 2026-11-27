from pathlib import Path
import json

import pytest

from 部署.swift_plan_sft import ROOT, encode_or_skip, filter_dataset, stage_config


def test_english_stage_uses_balanced_data_and_confirmed_two_epoch_schedule():
    config = stage_config("finqa")

    assert config == {
        "data_dir": ROOT / "datasets/g006-sft-v2-balanced/finqa",
        "epochs": 2,
        "learning_rate": 1e-4,
        "warmup_steps": 5,
    }


@pytest.mark.parametrize("stage", ["chinese-only", "chinese-after-finqa"])
def test_chinese_stages_use_same_replay_mix_and_confirmed_schedule(stage):
    config = stage_config(stage)

    assert config == {
        "data_dir": ROOT / "datasets/g006-sft-v2-balanced/chinese",
        "epochs": 1,
        "learning_rate": 5e-5,
        "warmup_steps": 2,
    }


def test_unknown_stage_is_rejected():
    with pytest.raises(ValueError, match="未知训练阶段"):
        stage_config("unknown")


def test_encode_or_skip_only_skips_max_length_errors():
    class TooLong(Exception):
        pass

    class Template:
        def __init__(self, error=None):
            self.error = error

        def encode(self, row):
            if self.error:
                raise self.error("row too long")
            return row

    assert encode_or_skip(Template(), {"id": 1}, TooLong) == {"id": 1}
    assert encode_or_skip(Template(TooLong), {"id": 2}, TooLong) is None

    with pytest.raises(ValueError, match="row too long"):
        encode_or_skip(Template(ValueError), {"id": 3}, TooLong)


def test_filter_dataset_materializes_only_rows_within_context(tmp_path):
    class TooLong(Exception):
        pass

    class Template:
        class Tokenizer:
            eos_token = "<eos>"

            @staticmethod
            def decode(tokens, skip_special_tokens=False):
                return "target"

        tokenizer = Tokenizer()

        def encode(self, row):
            if row["id"] == 2:
                raise TooLong("too long")
            return {"input_ids": [1, 2], "labels": [-100, 2]}

    source = tmp_path / "source.jsonl"
    output = tmp_path / "filtered" / "train.jsonl"
    source.write_text(
        '{"id":1,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"target"}]}\n'
        '{"id":2,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"target"}]}\n'
        '{"id":3,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"target"}]}\n'
    )

    report, longest = filter_dataset(source, output, Template(), TooLong)

    assert {key: report[key] for key in ("source_count", "count", "deleted", "tokens", "supervised_tokens", "max_tokens")} == {
        "source_count": 3, "count": 2, "deleted": 1, "tokens": 4, "supervised_tokens": 2, "max_tokens": 2,
    }
    assert longest["input_ids"] == [1, 2]
    assert [json.loads(line)["id"] for line in output.read_text().splitlines()] == [1, 3]


def test_p7_stage_uses_a_replay_dataset_and_confirmed_low_lr(monkeypatch):
    monkeypatch.delenv("G006_P7_DATA", raising=False)

    config = stage_config("a-plus-v3")

    assert config == {
        "data_dir": ROOT / "datasets/g006-sft-v3-a-replay",
        "epochs": 1,
        "learning_rate": 2e-5,
        "warmup_steps": 2,
    }
