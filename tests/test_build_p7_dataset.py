import json
from pathlib import Path

import pytest

from 部署.build_p7_dataset import build


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def row(text):
    return {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}]}


def test_build_merges_and_shuffles_without_overlap(tmp_path):
    v3, replay, validation = tmp_path / "v3.jsonl", tmp_path / "a.jsonl", tmp_path / "val.jsonl"
    write(v3, [row(f"v3-{i}") for i in range(4)])
    write(replay, [row(f"a-{i}") for i in range(2)])
    write(validation, [row("val")])

    manifest = build(v3, replay, validation, tmp_path / "out", seed=6006)

    assert manifest["rows"] == 6
    assert manifest["v3_rows"] == 4
    assert manifest["replay_rows"] == 2
    assert manifest["exact_overlap"] == 0
    rows = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert {r["messages"][-1]["content"] for r in rows} == {f"v3-{i}" for i in range(4)} | {f"a-{i}" for i in range(2)}


def test_build_rejects_exact_overlap(tmp_path):
    v3, replay, validation = tmp_path / "v3.jsonl", tmp_path / "a.jsonl", tmp_path / "val.jsonl"
    write(v3, [row("same")])
    write(replay, [row("same")])
    write(validation, [row("val")])

    with pytest.raises(ValueError, match="完全相同"):
        build(v3, replay, validation, tmp_path / "out")
