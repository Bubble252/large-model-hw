"""Preflight or train the G006 plan adapter with a single ms-swift configuration."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


ROOT = Path(os.environ.get("G006_ROOT", str(Path(__file__).resolve().parents[1])))
DATA_ROOT = Path(os.environ.get("G006_DATA_ROOT", ROOT / "datasets" / "g006-sft-v2-balanced"))


def stage_config(stage):
    if stage == "v3":
        return {
            "data_dir": DATA_ROOT,
            "epochs": 1,
            "learning_rate": 5e-5,
            "warmup_steps": 2,
        }
    if stage == "finqa":
        return {
            "data_dir": DATA_ROOT / "finqa",
            "epochs": 2,
            "learning_rate": 1e-4,
            "warmup_steps": 5,
        }
    if stage in {"chinese-only", "chinese-after-finqa"}:
        return {
            "data_dir": DATA_ROOT / "chinese",
            "epochs": 1,
            "learning_rate": 5e-5,
            "warmup_steps": 2,
        }
    if stage == "a-plus-v3":
        return {
            "data_dir": Path(os.environ.get("G006_P7_DATA", ROOT / "datasets/g006-sft-v3-a-replay")),
            "epochs": 1,
            "learning_rate": 2e-5,
            "warmup_steps": 2,
        }
    raise ValueError(f"未知训练阶段: {stage}")


def encode_or_skip(template, row, max_length_error):
    try:
        return template.encode(row)
    except max_length_error:
        return None


def filter_dataset(source, destination, template, max_length_error):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {"source_count": 0, "count": 0, "deleted": 0, "tokens": 0, "supervised_tokens": 0}
    longest = None
    with Path(source).open(encoding="utf-8") as source_file, destination.open("w", encoding="utf-8") as output:
        for row_number, line in enumerate(source_file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            report["source_count"] += 1
            encoded = encode_or_skip(template, row, max_length_error)
            if encoded is None:
                report["deleted"] += 1
                continue
            labels = encoded["labels"]
            tokens = encoded["input_ids"]
            supervised = [token for token in labels if token != -100]
            expected = row["messages"][-1]
            rendered = template.tokenizer.decode(supervised, skip_special_tokens=False)
            prefix, found, suffix = rendered.partition(expected["content"].strip())
            for marker in ("<think>", "</think>", "<|im_end|>", template.tokenizer.eos_token):
                if marker:
                    prefix = prefix.replace(marker, "")
                    suffix = suffix.replace(marker, "")
            if (not found or prefix.strip() or suffix.strip() or not supervised or len(supervised) == len(tokens) or
                    labels[0] != -100 or expected["role"] != "assistant" or
                    any(label != -100 and label != token for label, token in zip(labels, tokens))):
                raise ValueError(f"错误监督范围: {Path(source).name} row {row_number}")
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            report["count"] += 1
            report["tokens"] += len(tokens)
            report["supervised_tokens"] += len(supervised)
            report["max_tokens"] = max(report.get("max_tokens", 0), len(tokens))
            if longest is None or len(tokens) > len(longest["input_ids"]):
                longest = encoded
    report["source_sha256"] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    report["training_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    return report, longest


def environment():
    for key, folder in {
        "HF_HOME": "cache/huggingface", "MODELSCOPE_CACHE": "cache/modelscope", "XDG_CACHE_HOME": "cache",
        "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "cache/extensions", "TRITON_CACHE_DIR": "cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "cache/inductor", "CUDA_CACHE_PATH": "cache/cuda", "TMPDIR": "tmp",
        "MPLCONFIGDIR": "cache/matplotlib", "NUMBA_CACHE_DIR": "cache/numba",
    }.items():
        path = ROOT / folder
        path.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")


def available_memory(devices):
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"
    ], text=True).splitlines()
    devices_by_index = {int(index): (uuid.strip(), int(mib)) for index, uuid, mib in (row.split(",") for row in rows)}
    if len(set(devices)) != len(devices):
        raise ValueError("重复的 GPU 编号")
    # Keep space for activations, CUDA workspaces, and other allocated jobs.
    budget = {i: (devices_by_index[gpu][1] - 6144) // 1024 for i, gpu in enumerate(devices)}
    if min(budget.values()) < 2 or sum(budget.values()) < 20:
        raise ValueError(f"模型可用空间不足，各卡扣除 6 GiB 余量后为 {budget} GiB")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices_by_index[gpu][0] for gpu in devices)
    return {i: f"{gib}GiB" for i, gib in budget.items()} | {"cpu": "0GiB"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "preflight", "train"])
    parser.add_argument("stage", choices=["v3", "finqa", "chinese-only", "chinese-after-finqa", "a-plus-v3"])
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--adapter", type=Path, help="第一阶段导出的 LoRA checkpoint")
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    needs_adapter = args.stage in {"chinese-after-finqa", "a-plus-v3"}
    if bool(args.adapter) != needs_adapter:
        parser.error("该阶段需要且只接受一个适配器 checkpoint")
    if args.action != "validate" and not args.gpus:
        parser.error("请选择本次分配的 GPU")
    started = time.monotonic()
    os.umask(0o077)
    environment()
    if args.action == "validate":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        memory = None
    else:
        memory = available_memory(args.gpus)

    import torch
    if memory:
        for index in range(torch.cuda.device_count()):
            total = torch.cuda.get_device_properties(index).total_memory
            # Allow activations another 3 GiB while preserving space for other jobs.
            cap = (int(memory[index][:-3]) + 3) * 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), index)
    from swift.arguments import SftArguments
    from swift.pipelines.train.sft import SwiftSft
    from swift.template.base import MaxLengthError

    settings = stage_config(args.stage)
    data = settings["data_dir"]
    train, val = (data / f"{split}.jsonl" for split in ("train", "validation"))
    run_dir = Path(tempfile.mkdtemp(prefix=f"g006-{args.action}-{args.stage}-", dir=ROOT / "runs"))
    print(f"RUN_DIR={run_dir}", flush=True)
    cfg = SftArguments(
        model=str(ROOT / "models/Qwen3.8-27B-source"), model_type="qwen3_5", template="qwen3_8",
        dataset=[str(train)], val_dataset=[str(val)], split_dataset_ratio=0, strict=True,
        tuner_type="lora", quant_method="bnb", quant_bits=4, bnb_4bit_compute_dtype="bfloat16",
        torch_dtype="bfloat16", bf16=args.action != "validate", attn_impl="sdpa", device_map="auto",
        max_memory=memory, target_modules=["all-linear"], lora_rank=8, lora_alpha=16, lora_dropout=0,
        freeze_vit=True, freeze_aligner=True, adapters=[str(args.adapter)] if args.adapter else [],
        max_length=args.max_length, truncation_strategy="delete", enable_thinking=False, add_non_thinking_prefix=True,
        loss_scale="last_round", num_train_epochs=settings["epochs"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=8, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=settings["learning_rate"],
        warmup_steps=settings["warmup_steps"], lr_scheduler_type="cosine", optim="adamw_torch_fused",
        adam_beta1=0.9, adam_beta2=0.95, weight_decay=0.1, max_grad_norm=1.0,
        eval_strategy="epoch", save_strategy="epoch", logging_steps=5, dataloader_num_workers=0,
        seed=6006, data_seed=6006, report_to=["none"], output_dir=str(run_dir), add_version=False,
    )
    template = cfg.get_template()
    template.set_mode("train")
    counts = {}
    longest = None
    for path in (train, val):
        filtered_path = run_dir / "data" / path.name
        counts_for_path, path_longest = filter_dataset(path, filtered_path, template, MaxLengthError)
        if not counts_for_path["count"]:
            raise ValueError(f"空数据集 {path}")
        if path == train:
            longest = path_longest
        counts[path.name] = counts_for_path
        if path == train:
            cfg.dataset = [str(filtered_path)]
        else:
            cfg.val_dataset = [str(filtered_path)]
    cfg.save_args()

    if args.action == "train":
        SwiftSft(cfg).main()
        return

    # Explicitly stop before Trainer.train() or any optimizer update.
    if args.action == "preflight":
        pipeline = SwiftSft(cfg)
        template = pipeline.template
    report = dict(dataset=counts, stage=args.stage, action=args.action, optimizer_steps=0)
    if args.action == "preflight":
        from swift.trainers import TrainerFactory

        train_dataset, val_dataset = pipeline._prepare_dataset()
        if (len(train_dataset), len(val_dataset)) != (counts[train.name]["count"], counts[val.name]["count"]):
            raise ValueError("训练器加载的样本数与冻结清单不符")
        model = pipeline.prepare_model(cfg, pipeline.model, template=template, train_dataset=train_dataset)
        device_map = getattr(model, "hf_device_map", {})
        if any(str(device) in {"cpu", "disk"} for device in device_map.values()):
            raise ValueError(f"权重未完整分配至所选 GPU: {device_map}")
        trainer = TrainerFactory.get_trainer_cls(cfg)(
            model=model, args=cfg.training_args, template=template,
            train_dataset=train_dataset, eval_dataset=val_dataset,
        )
        base_model = template.get_base_model(trainer.accelerator.unwrap_model(model))
        trainer._prepare_gradient_checkpointing(base_model)
        template.register_post_encode_hook([trainer.accelerator.unwrap_model(model)])
        model.train()
        step_started = time.monotonic()
        try:
            batch = trainer._prepare_inputs(trainer.data_collator([longest]))
            with template.forward_context(model, batch), trainer.compute_loss_context_manager():
                loss = trainer.compute_loss(model, batch)
            if not torch.isfinite(loss):
                raise ValueError("非有限 loss")
            loss.backward()
        finally:
            template.remove_post_encode_hook()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in name for name, _ in trainable):
            raise ValueError("存在非 LoRA 可训练参数或未挂载适配器")
        missing = [n for n, p in trainable if p.grad is None]
        if missing:
            raise ValueError(f"{len(missing)} 个可训练参数未收到梯度，示例 {missing[:3]}")
        grads = [p.grad for _, p in trainable]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
            raise ValueError("适配器没有有效梯度")
        report.update(loss=loss.item(), gradient_tensors=len(grads),
                      step_seconds=round(time.monotonic()-step_started, 2), visible_gpus=os.environ["CUDA_VISIBLE_DEVICES"],
                      weight_memory_budgets=memory, trainable_params=sum(p.numel() for _, p in trainable),
                      device_map=device_map, peak_allocated_mib=[round(torch.cuda.max_memory_allocated(i) / 2**20)
                                                               for i in range(torch.cuda.device_count())])
        adapter = run_dir / "untrained-adapter"
        model.zero_grad(set_to_none=True)
        model.save_pretrained(adapter)
        model.load_adapter(str(adapter), adapter_name="reloaded_preflight")
        from peft import get_peft_model_state_dict

        initial = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
        loaded = get_peft_model_state_dict(model, adapter_name="reloaded_preflight", save_embedding_layers=False)
        report["adapter_round_trip"] = initial.keys() == loaded.keys() and all(
            torch.equal(value, loaded[key]) for key, value in initial.items()
        )
        if not report["adapter_round_trip"]:
            raise ValueError("适配器未重载")
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    report_path = run_dir / "preflight.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(report_path.read_text(), flush=True)


if __name__ == "__main__":
    main()
