import json
from pathlib import Path

import pytest

import 部署.g006_training_orchestrator as orchestrator
from 部署.g006_training_orchestrator import (
    build_train_command,
    validate_gpus,
    verify_resume_source,
    wait_for_stage1,
    verify_stage1_gate,
    verify_training_output,
)


def test_training_devices_exclude_reserved_cards():
    assert validate_gpus([0, 2, 3, 4]) == [0, 2, 3, 4]
    assert validate_gpus([5, 6]) == [5, 6]
    with pytest.raises(ValueError, match="禁止使用"):
        validate_gpus([7])


def test_training_devices_reject_duplicates_and_unapproved_cards():
    with pytest.raises(ValueError, match="重复"):
        validate_gpus([0, 0])
    with pytest.raises(ValueError, match="未获准"):
        validate_gpus([8])


def test_stage1_gate_requires_both_epoch_adapters_and_validation_losses(tmp_path, monkeypatch):
    _stage1_args(tmp_path, monkeypatch)
    for step in (525, 1050):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "adapter_model.safetensors").write_bytes(f"adapter-{step}".encode())
        (checkpoint / "trainer_state.json").write_text(json.dumps({
            "global_step": step,
            "log_history": [{"step": step, "eval_loss": 0.6 if step == 525 else 0.5}],
        }))

    result = verify_stage1_gate(tmp_path, expected_steps=(525, 1050))

    assert result["selected_checkpoint"] == str(tmp_path / "checkpoint-1050")
    assert result["validation_losses"] == {"525": 0.6, "1050": 0.5}
    assert result["checkpoint_sha256"]["1050"]


def test_stage1_gate_reads_trainer_state_from_checkpoint(tmp_path, monkeypatch):
    _stage1_args(tmp_path, monkeypatch)
    for step in (525, 1050):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
        (checkpoint / "trainer_state.json").write_text(json.dumps({
            "global_step": step,
            "log_history": [{"step": step, "eval_loss": 0.5}],
        }))

    result = verify_stage1_gate(tmp_path, expected_steps=(525, 1050))

    assert result["trainer_state_sha256"]


def test_training_output_reads_trainer_state_from_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint-23"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    (checkpoint / "trainer_state.json").write_text(json.dumps({
        "global_step": 23,
        "log_history": [{"step": 23, "eval_loss": 0.4}],
    }))

    result = verify_training_output(tmp_path, expected_steps=23)

    assert result["checkpoint"] == str(checkpoint)
    assert result["validation_losses"] == [{"step": 23, "eval_loss": 0.4}]


def test_stage1_gate_fails_closed_on_missing_checkpoint_or_eval(tmp_path, monkeypatch):
    _stage1_args(tmp_path, monkeypatch)
    checkpoint = tmp_path / "checkpoint-1050"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
    (tmp_path / "trainer_state.json").write_text(json.dumps({"global_step": 1050, "log_history": []}))

    with pytest.raises(RuntimeError, match="checkpoint-525"):
        verify_stage1_gate(tmp_path, expected_steps=(525, 1050))


def test_stage1_wait_fails_closed_on_nonzero_exit(tmp_path):
    exit_file = tmp_path / "exit"
    exit_file.write_text("137\n")

    with pytest.raises(RuntimeError, match="退出码 137"):
        wait_for_stage1(99999999, exit_file, {"events": []}, tmp_path / "state.json", poll_seconds=0)


def test_stage1_wait_rejects_a_pid_that_is_not_the_current_training_process(tmp_path):
    with pytest.raises(RuntimeError, match="不是预期的 G006 英文训练进程"):
        wait_for_stage1(99999999, tmp_path / "exit", {"events": []}, tmp_path / "state.json", poll_seconds=0)


def test_stage_command_carries_checkpoint_and_only_allowed_gpus():
    command = build_train_command(
        python="python", script="swift_plan_sft.py", stage="chinese-after-finqa",
        gpus=[0, 2, 3, 4], adapter="/runs/finqa/checkpoint-1050",
    )

    assert command == [
        "python", "swift_plan_sft.py", "train", "chinese-after-finqa",
        "--gpus", "0", "2", "3", "4", "--adapter", "/runs/finqa/checkpoint-1050",
    ]


def test_resume_requires_recorded_success_and_known_path_failure(tmp_path):
    stage1_dir = tmp_path / "stage1"
    exit_file = tmp_path / "stage1.exit"
    prior_state = tmp_path / "prior.json"
    exit_file.write_text("0\n")
    prior_state.write_text(json.dumps({
        "status": "failed_closed",
        "failure": f"RuntimeError: trainer_state.json 缺失: {stage1_dir / 'trainer_state.json'}",
        "stage1_dir": str(stage1_dir),
        "stage1_exit_file": str(exit_file),
        "events": [{"event": "stage1_exit_observed", "return_code": 0}],
    }))

    proof = verify_resume_source(prior_state, exit_file, stage1_dir)

    assert proof["prior_state_sha256"]


def test_resume_rejects_unrelated_previous_failure(tmp_path):
    stage1_dir = tmp_path / "stage1"
    exit_file = tmp_path / "stage1.exit"
    prior_state = tmp_path / "prior.json"
    exit_file.write_text("0\n")
    prior_state.write_text(json.dumps({
        "status": "failed_closed", "failure": "RuntimeError: arbitrary failure",
        "stage1_dir": str(stage1_dir), "stage1_exit_file": str(exit_file),
        "events": [{"event": "stage1_exit_observed", "return_code": 0}],
    }))

    with pytest.raises(RuntimeError, match="拒绝自动接续"):
        verify_resume_source(prior_state, exit_file, stage1_dir)


def _stage1_args(tmp_path, monkeypatch):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text('{"messages": []}\n' * 4194)
    validation.write_text('{"messages": []}\n' * 545)
    import hashlib
    monkeypatch.setattr(orchestrator, "EXPECTED_STAGE1_TRAIN_SHA256", hashlib.sha256(train.read_bytes()).hexdigest())
    monkeypatch.setattr(orchestrator, "EXPECTED_STAGE1_VALIDATION_SHA256", hashlib.sha256(validation.read_bytes()).hexdigest())
    (tmp_path / "args.json").write_text(json.dumps({
        "dataset": [str(train)], "val_dataset": [str(validation)],
        "num_train_epochs": 2, "learning_rate": 1e-4, "warmup_steps": 5,
        "lr_scheduler_type": "cosine", "gradient_accumulation_steps": 8,
        "max_length": 4096, "quant_method": "bnb", "quant_bits": 4,
        "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
    }))
