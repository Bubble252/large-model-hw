"""Wait for the current G006 English run, then run Chinese B and A sequentially."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


ROOT = Path(os.environ.get("G006_ROOT", str(Path(__file__).resolve().parents[1])))
# This run may use any card except the explicitly reserved GPU 7.  Runtime
# selection still checks current processes and free memory before launching.
ALLOWED_GPUS = set(range(7))
FORBIDDEN_GPUS = {7}
EXPECTED_CHINESE_TRAIN_SHA256 = "fe3f705750a47af2d03ba2ec09731f944cad50bda12099a32af5b15b11464b5b"
EXPECTED_CHINESE_VALIDATION_SHA256 = "b905fd4811eb55157e5a984d9ee39bd7d9dcbd9d896f21db50b6d5bf76c94d1a"
EXPECTED_STAGE1_TRAIN_SHA256 = "50dd03308d1a96f8167e6fb4f75be9191360d10426d581d268fcdeb5390301f0"
EXPECTED_STAGE1_VALIDATION_SHA256 = "2ad7c9820b0a443002a762c0d89c65e4c9296cf197e066cad618d80a2483b9fd"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_gpus(gpus):
    gpus = [int(gpu) for gpu in gpus]
    if len(gpus) != len(set(gpus)):
        raise ValueError("GPU 编号重复")
    forbidden = sorted(set(gpus) & FORBIDDEN_GPUS)
    if forbidden:
        raise ValueError(f"禁止使用 GPU {forbidden}")
    unapproved = sorted(set(gpus) - ALLOWED_GPUS)
    if unapproved:
        raise ValueError(f"GPU {unapproved} 未获准使用")
    if not gpus:
        raise ValueError("必须指定至少一张获准 GPU")
    return gpus


def build_train_command(python, script, stage, gpus, adapter=None, action="train"):
    gpus = validate_gpus(gpus)
    if stage == "chinese-after-finqa" and not adapter:
        raise ValueError("chinese-after-finqa 必须指定 stage1 adapter")
    if stage != "chinese-after-finqa" and adapter:
        raise ValueError("只有 chinese-after-finqa 才接受 adapter")
    command = [python, script, action, stage, "--gpus", *map(str, gpus)]
    if adapter:
        command.extend(["--adapter", str(adapter)])
    return command


def _adapter_file(checkpoint):
    checkpoint = Path(checkpoint)
    candidates = [checkpoint / "adapter_model.safetensors", checkpoint / "adapter_model.bin"]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size:
            return candidate
    raise RuntimeError(f"LoRA checkpoint 权重缺失或为空: {checkpoint}")


def verify_stage1_gate(stage1_dir, expected_steps=(525, 1050)):
    stage1_dir = Path(stage1_dir)
    args_path = stage1_dir / "args.json"
    if not args_path.is_file():
        raise RuntimeError(f"英文训练参数缺失: {args_path}")
    args = json.loads(args_path.read_text(encoding="utf-8"))
    expected_args = {
        "num_train_epochs": 2, "learning_rate": 1e-4, "warmup_steps": 5,
        "lr_scheduler_type": "cosine", "gradient_accumulation_steps": 8,
        "max_length": 4096, "quant_method": "bnb", "quant_bits": 4,
        "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True,
    }
    mismatched = {key: args.get(key) for key, expected in expected_args.items() if args.get(key) != expected}
    if mismatched:
        raise RuntimeError(f"英文训练参数与冻结方案不符: {mismatched}")
    datasets = args.get("dataset", [])
    validations = args.get("val_dataset", [])
    if len(datasets) != 1 or len(validations) != 1:
        raise RuntimeError("英文训练参数未唯一指定 train/validation 文件")
    train_data, validation_data = Path(datasets[0]), Path(validations[0])
    if not train_data.is_file() or not validation_data.is_file():
        raise RuntimeError("英文训练输入文件缺失")
    if sum(1 for line in train_data.open(encoding="utf-8") if line.strip()) != 4194:
        raise RuntimeError("英文训练物化文件不是预期的 4,194 条")
    if sum(1 for line in validation_data.open(encoding="utf-8") if line.strip()) != 545:
        raise RuntimeError("英文验证文件不是预期的 545 条")
    if sha256(train_data) != EXPECTED_STAGE1_TRAIN_SHA256:
        raise RuntimeError("英文训练物化数据 SHA-256 不符")
    if sha256(validation_data) != EXPECTED_STAGE1_VALIDATION_SHA256:
        raise RuntimeError("英文验证数据 SHA-256 不符")
    checkpoint_hashes = {}
    trainer_state_paths = {}
    eval_by_step = {}
    for step in expected_steps:
        checkpoint = stage1_dir / f"checkpoint-{step}"
        checkpoint_hashes[str(step)] = sha256(_adapter_file(checkpoint))
        state_path = checkpoint / "trainer_state.json"
        if not state_path.is_file():
            raise RuntimeError(f"trainer_state.json 缺失: {state_path}")
        trainer_state_paths[str(step)] = str(state_path)
        trainer_state = json.loads(state_path.read_text(encoding="utf-8"))
        if trainer_state.get("global_step") != step:
            raise RuntimeError(
                f"checkpoint-{step} 的 global_step={trainer_state.get('global_step')}，预期 {step}"
            )
        rows = [
            row for row in trainer_state.get("log_history", [])
            if int(row.get("step", -1)) == step and "eval_loss" in row
        ]
        if not rows:
            raise RuntimeError(f"checkpoint-{step} 缺少阶段验证记录")
        eval_by_step[step] = float(rows[-1]["eval_loss"])
    selected = stage1_dir / f"checkpoint-{expected_steps[-1]}"
    selected_state_path = selected / "trainer_state.json"
    return {
        "selected_checkpoint": str(selected),
        "validation_losses": {str(step): eval_by_step[step] for step in expected_steps},
        "checkpoint_sha256": checkpoint_hashes,
        "trainer_state_paths": trainer_state_paths,
        "trainer_state_sha256": sha256(selected_state_path),
        "args_sha256": sha256(args_path),
        "training_data_sha256": sha256(train_data),
        "validation_data_sha256": sha256(validation_data),
    }


def verify_training_output(run_dir, expected_steps):
    run_dir = Path(run_dir)
    checkpoint = run_dir / f"checkpoint-{expected_steps}"
    adapter = _adapter_file(checkpoint)
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise RuntimeError(f"训练状态文件缺失: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("global_step") != expected_steps:
        raise RuntimeError(f"训练 global_step={state.get('global_step')}，预期 {expected_steps}")
    eval_rows = [row for row in state.get("log_history", []) if "eval_loss" in row]
    if not eval_rows:
        raise RuntimeError(f"训练结束但没有验证 loss: {state_path}")
    return {
        "checkpoint": str(checkpoint),
        "adapter_sha256": sha256(adapter),
        "trainer_state_sha256": sha256(state_path),
        "validation_losses": eval_rows,
    }


def gpu_snapshot():
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    rows = []
    for line in query.stdout.splitlines():
        index, uuid, name, used, free, utilization = [field.strip() for field in line.split(",", 5)]
        rows.append({
            "index": int(index), "uuid": uuid, "name": name,
            "memory_used_mib": int(used), "memory_free_mib": int(free),
            "utilization_percent": int(utilization),
        })
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    process_rows = []
    for line in processes.stdout.splitlines():
        pid, process_name, memory, uuid = [field.strip() for field in line.split(",", 3)]
        process_rows.append({"pid": int(pid), "process_name": process_name,
                             "memory_used_mib": int(memory), "gpu_uuid": uuid})
    return {"devices": rows, "compute_processes": process_rows}


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _record(state, state_path, event, **fields):
    state["events"].append({"at": utc_now(), "event": event, **fields})
    state["updated_at"] = utc_now()
    _atomic_json(state_path, state)


def _run(command, log_path, state, state_path, label):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = gpu_snapshot()
    _record(state, state_path, "command_started", label=label, command=command, gpu_snapshot=snapshot)
    started = utc_now()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _record(state, state_path, "process_started", label=label, pid=process.pid, log=str(log_path), started_at=started)
        return_code = process.wait()
    _record(state, state_path, "command_finished", label=label, pid=process.pid,
            return_code=return_code, finished_at=utc_now(), log=str(log_path))
    if return_code != 0:
        raise RuntimeError(f"{label} 退出码为 {return_code}，详见 {log_path}")
    return log_path.read_text(encoding="utf-8", errors="replace")


def _run_dir_from_log(log_text):
    match = re.search(r"^RUN_DIR=(.+)$", log_text, re.MULTILINE)
    if not match:
        raise RuntimeError("命令日志缺少 RUN_DIR")
    run_dir = Path(match.group(1).strip()).resolve()
    if not run_dir.is_relative_to(ROOT / "runs"):
        raise RuntimeError(f"命令产物超出项目 runs 目录: {run_dir}")
    return run_dir


def _check_preflight(log_text, expected_gpus, expected_stage):
    run_dir = _run_dir_from_log(log_text)
    report_path = run_dir / "preflight.json"
    if not report_path.is_file():
        raise RuntimeError(f"GPU 预检报告缺失: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("optimizer_steps") != 0 or report.get("adapter_round_trip") is not True:
        raise RuntimeError(f"GPU 预检未通过: {report_path}")
    if report.get("stage") != expected_stage:
        raise RuntimeError(f"预检阶段错误: {report.get('stage')} != {expected_stage}")
    train_report = report.get("dataset", {}).get("train.jsonl", {})
    validation_report = report.get("dataset", {}).get("validation.jsonl", {})
    if expected_stage in {"chinese-only", "chinese-after-finqa"}:
        if (train_report.get("source_count"), train_report.get("count"), train_report.get("deleted")) != (180, 180, 0):
            raise RuntimeError(f"中文混合训练数据规模不符: {train_report}")
        if train_report.get("source_sha256") != EXPECTED_CHINESE_TRAIN_SHA256:
            raise RuntimeError("中文混合训练数据哈希不符")
        if validation_report.get("source_sha256") != EXPECTED_CHINESE_VALIDATION_SHA256:
            raise RuntimeError("中文验证数据哈希不符")
    visible = report.get("visible_gpus", "")
    rows = gpu_snapshot()["devices"]
    uuid_by_index = {row["index"]: row["uuid"] for row in rows}
    expected_uuids = [uuid_by_index[index] for index in expected_gpus]
    if visible.split(",") != expected_uuids:
        raise RuntimeError(f"预检 GPU UUID 不符: {visible.split(',')} != {expected_uuids}")
    return run_dir, report


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process_cmdline(pid):
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def wait_for_stage1(pid, exit_file, state, state_path, poll_seconds=30):
    exit_file = Path(exit_file)
    if not exit_file.exists():
        command_line = process_cmdline(pid)
        if "swift_plan_sft_g006_v2.py" not in command_line or "train finqa" not in command_line:
            raise RuntimeError(f"指定 PID 不是预期的 G006 英文训练进程: {command_line!r}")
        _record(state, state_path, "stage1_process_verified", stage1_pid=pid, command_line=command_line)
    while not exit_file.exists():
        if not _pid_alive(pid):
            raise RuntimeError(f"英文训练包装器 PID {pid} 已退出，但未写入退出状态 {exit_file}")
        _record(state, state_path, "waiting_for_stage1_exit", stage1_pid=pid)
        time.sleep(poll_seconds)
    raw_exit = exit_file.read_text(encoding="utf-8").strip()
    if not raw_exit.isdigit():
        raise RuntimeError(f"英文训练退出状态格式错误: {raw_exit!r}")
    return_code = int(raw_exit)
    _record(state, state_path, "stage1_exit_observed", stage1_pid=pid, return_code=return_code)
    if return_code != 0:
        raise RuntimeError(f"英文第一阶段失败，退出码 {return_code}")


def verify_resume_source(prior_state_path, stage1_exit_file, stage1_dir):
    prior_path = Path(prior_state_path)
    if not prior_path.is_file():
        raise RuntimeError(f"接续所需的旧状态文件缺失: {prior_path}")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if Path(prior.get("stage1_exit_file", "")).resolve() != Path(stage1_exit_file).resolve():
        raise RuntimeError("旧状态记录的第一阶段退出文件与接续参数不一致")
    if Path(prior.get("stage1_dir", "")).resolve() != Path(stage1_dir).resolve():
        raise RuntimeError("旧状态记录的第一阶段产物目录与接续参数不一致")
    exit_path = Path(stage1_exit_file)
    if not exit_path.is_file() or exit_path.read_text(encoding="utf-8").strip() != "0":
        raise RuntimeError("第一阶段没有可验证的成功退出标记")
    if not any(
        event.get("event") == "stage1_exit_observed" and event.get("return_code") == 0
        for event in prior.get("events", [])
    ):
        raise RuntimeError("旧状态未记录第一阶段成功退出")
    failure_prefix = "RuntimeError: trainer_state.json 缺失: "
    failure = prior.get("failure", "")
    failure_path = Path(failure.removeprefix(failure_prefix)) if failure.startswith(failure_prefix) else None
    expected_state_path = Path(stage1_dir) / "trainer_state.json"
    if (prior.get("status") != "failed_closed" or failure_path is None or
            failure_path.resolve() != expected_state_path.resolve()):
        raise RuntimeError("旧编排器不是因已知的 trainer_state 路径问题停止，拒绝自动接续")
    return {"prior_state": str(prior_path.resolve()), "prior_state_sha256": sha256(prior_path)}


def run_pipeline(args):
    gpus = validate_gpus(args.gpus)
    output_dir = Path(args.output_dir).resolve()
    if not output_dir.is_relative_to(ROOT / "runs"):
        raise ValueError(f"状态目录必须位于 {ROOT / 'runs'} 下")
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / "orchestrator.lock"
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise FileExistsError(f"已有编排器持有锁: {lock_path}") from exc
    state_path = output_dir / "state.json"
    if state_path.exists():
        raise FileExistsError(f"状态文件已存在，拒绝覆盖: {state_path}")
    resume_proof = None
    if args.resume_after_stage1:
        resume_proof = verify_resume_source(args.prior_state_file, args.stage1_exit_file, args.stage1_dir)
    elif Path(args.stage1_exit_file).exists():
        raise FileExistsError(f"英文训练退出状态已存在，拒绝误用旧状态: {args.stage1_exit_file}")

    script = Path(args.training_script).resolve()
    state = {
        "schema_version": 1,
        "status": "waiting_for_stage1",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "stage1_pid": args.stage1_pid,
        "stage1_exit_file": str(Path(args.stage1_exit_file).resolve()),
        "stage1_dir": str(Path(args.stage1_dir).resolve()),
        "selected_gpus": gpus,
        "forbidden_gpus": sorted(FORBIDDEN_GPUS),
        "training_script": str(script),
        "training_script_sha256": sha256(script),
        "source_commit": args.source_commit,
        "resume_proof": resume_proof,
        "balanced_manifest_sha256": sha256(ROOT / "datasets/g006-sft-v2-balanced/manifest.json"),
        "chinese_train_sha256": sha256(ROOT / "datasets/g006-sft-v2-balanced/chinese/train.jsonl"),
        "chinese_validation_sha256": sha256(ROOT / "datasets/g006-sft-v2-balanced/chinese/validation.jsonl"),
        "events": [],
    }
    _atomic_json(state_path, state)
    try:
        wait_for_stage1(args.stage1_pid, args.stage1_exit_file, state, state_path, args.poll_seconds)
        gate = verify_stage1_gate(args.stage1_dir)
        state["stage1_gate"] = gate
        state["status"] = "stage1_gate_passed"
        _record(state, state_path, "stage1_gate_passed", **gate)

        expected_steps = {"chinese-after-finqa": 23, "chinese-only": 23}
        python = str(ROOT / "envs/g006-swift/bin/python")
        for stage in ("chinese-after-finqa", "chinese-only"):
            adapter = gate["selected_checkpoint"] if stage == "chinese-after-finqa" else None
            command = build_train_command(python, str(script), stage, gpus, adapter, action="preflight")
            log_path = output_dir / f"{stage}-preflight.log"
            preflight_text = _run(command, log_path, state, state_path, f"{stage}-preflight")
            preflight_dir, preflight_report = _check_preflight(preflight_text, gpus, stage)
            state.setdefault("stages", {})[stage] = {
                "preflight_dir": str(preflight_dir), "preflight": preflight_report,
                "status": "preflight_passed",
            }
            _record(state, state_path, "preflight_passed", stage=stage,
                    preflight_dir=str(preflight_dir), preflight=preflight_report)

            command = build_train_command(python, str(script), stage, gpus, adapter, action="train")
            log_path = output_dir / f"{stage}-train.log"
            train_text = _run(command, log_path, state, state_path, f"{stage}-train")
            run_dir = _run_dir_from_log(train_text)
            artifact = verify_training_output(run_dir, expected_steps[stage])
            state["stages"][stage].update(status="completed", run_dir=str(run_dir), artifacts=artifact)
            _record(state, state_path, "stage_completed", stage=stage, run_dir=str(run_dir), artifacts=artifact)

        state["status"] = "completed"
        _record(state, state_path, "all_chinese_stages_completed")
    except Exception as exc:
        state["status"] = "failed_closed"
        state["failure"] = f"{type(exc).__name__}: {exc}"
        _record(state, state_path, "pipeline_stopped", failure=state["failure"])
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-pid", type=int, required=True)
    parser.add_argument("--stage1-exit-file", required=True)
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--training-script", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 2, 3, 4])
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--resume-after-stage1", action="store_true")
    parser.add_argument("--prior-state-file")
    args = parser.parse_args()
    if args.resume_after_stage1 and not args.prior_state_file:
        parser.error("--resume-after-stage1 需要 --prior-state-file")
    os.umask(0o077)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
