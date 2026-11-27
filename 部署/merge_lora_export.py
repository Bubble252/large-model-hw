"""Merge one or more LoRA adapters into base weights and save an HF export."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import safe_open
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_preserved_tensors(model_dir, prefix):
    """Load checkpoint tensors that the HF model class does not materialize."""
    index_path = Path(model_dir) / "model.safetensors.index.json"
    if not index_path.exists() or not prefix:
        return {}
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    by_shard = {}
    for name, shard in weight_map.items():
        if name.startswith(prefix):
            by_shard.setdefault(shard, []).append(name)
    tensors = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(Path(model_dir) / shard, framework="pt", device="cpu") as handle:
            for name in names:
                tensors[name] = handle.get_tensor(name)
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", action="append", required=True,
                        help="adapter path in application order; repeat for sequential LoRA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16"))
    parser.add_argument("--preserve-prefix", default="mtp.",
                        help="copy matching base checkpoint tensors into the export; empty disables")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    print(f"config {type(config).__name__}", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True)
    model.eval()
    chain = []
    for adapter in args.adapter:
        print(f"merging {adapter}", flush=True)
        chain.append(dict(path=adapter,
                          weights_sha256=sha256(Path(adapter) / "adapter_model.safetensors")))
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
        model.eval()

    args.output.mkdir(parents=True, exist_ok=True)
    preserved = load_preserved_tensors(args.model, args.preserve_prefix)
    if preserved:
        state = model.state_dict()
        state.update(preserved)
        model.save_pretrained(args.output, state_dict=state, safe_serialization=True, max_shard_size="4GB")
    else:
        model.save_pretrained(args.output, safe_serialization=True, max_shard_size="4GB")
    for loader, name in ((AutoTokenizer, "tokenizer"), (AutoProcessor, "processor")):
        try:
            component = loader.from_pretrained(args.model, trust_remote_code=True)
            component.save_pretrained(args.output)
            print(f"saved {name}", flush=True)
        except Exception as error:  # noqa: BLE001 - tokenizer or processor may not exist
            print(f"{name} skipped: {error}", flush=True)
    for name in ("generation_config.json", "chat_template.jinja", "merges.txt", "vocab.json"):
        source = Path(args.model) / name
        if source.exists() and not (args.output / name).exists():
            shutil.copy2(source, args.output / name)
    (args.output / "g006_export.json").write_text(json.dumps({
        "base": args.model, "adapters": chain, "dtype": args.dtype,
        "preserved_prefix": args.preserve_prefix, "preserved_tensors": len(preserved),
        "note": "adapters applied in order; sequential merge equals additive LoRA deltas",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
