#!/usr/bin/env bash
set -eu
umask 077
root=${G006_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
model="${MODEL_PATH:-$root/models/Qwen3.8-27B-UD-Q4_K_M.gguf}"
alias="${MODEL_ALIAS:-qwen38-smoke}"
engine="$root/envs/llama-b12651"
lib="$engine/sysroot/usr/lib/x86_64-linux-gnu"
here=$(cd "$(dirname "$0")" && pwd)
gpus=${1:?pass allocated GPU indices, separated by commas}
if [[ ! "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected comma-separated GPU indices." >&2
    exit 2
fi
IFS=, read -r -a indices <<<"$gpus"
uuids=()
for gpu in "${indices[@]}"; do
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    for selected in "${uuids[@]}"; do
        if [[ "$uuid" == "$selected" ]]; then
            echo "Duplicate GPU index $gpu." >&2
            exit 2
        fi
    done
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$apps" ]] && { (( ${#indices[@]} > 1 )) || [[ "${ALLOW_ALLOCATED_SHARED_GPU:-0}" != 1 ]]; }; then
        echo "GPU $gpu has active compute processes." >&2
        exit 2
    fi
    uuids+=("$uuid")
done
visible=$(IFS=,; echo "${uuids[*]}")
test -s "$model"
run=$(mktemp -d "$root/runs/qwen38-smoke-XXXXXXXX")
echo "Run directory: $run"
printf "%s\n" "${uuids[@]}" >"$run/gpu-uuid.txt"
nvidia-smi -i "$gpus" --query-gpu=index,uuid,memory.free --format=csv >"$run/gpu-before.csv"
export CUDA_VISIBLE_DEVICES="$visible" CUDA_CACHE_PATH="$root/cache/cuda"
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp"
mkdir -p "$CUDA_CACHE_PATH"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
cd "$engine"
split=()
if (( ${#indices[@]} > 1 )); then
    split=(--split-mode layer)
fi
spec=()
mtp_default=0
if [[ ${2:-} == --serve && ${#indices[@]} -eq 1 ]]; then
    mtp_default=2
fi
draft_max=${MTP_DRAFT_MAX:-$mtp_default}
if [[ $draft_max != 0 ]]; then
    spec=(--spec-type draft-mtp --spec-draft-n-max "$draft_max")
fi
"$lib/ld-linux-x86-64.so.2" --library-path "$engine:$lib:/usr/local/cuda/lib64" \
    "$engine/llama-server" -m "$model" -ngl 99 -c "${EVAL_CONTEXT_TOKENS:-4096}" -np 1 -t 4 "${split[@]}" "${spec[@]}" \
    --host 127.0.0.1 --port "$port" --alias "$alias" --jinja >"$run/server.log" 2>&1 &
pid=$!
monitor=
gpu_monitor=
cleanup() {
    if [[ -n "$gpu_monitor" ]]; then
        kill "$gpu_monitor" 2>/dev/null || true
        wait "$gpu_monitor" 2>/dev/null || true
    fi
    if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
nvidia-smi -i "$gpus" --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv,noheader,nounits -l 1 >"$run/memory.csv" &
monitor=$!
if [[ ${GPU_TELEMETRY:-0} == 1 ]]; then
    TZ=UTC nvidia-smi -i "$gpus" \
        --query-gpu=timestamp,index,uuid,name,driver_version,pstate,power.draw,power.limit,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv,nounits -l 1 >"$run/gpu-telemetry.csv" 2>"$run/gpu-telemetry.stderr" &
    gpu_monitor=$!
fi
for ((i=0; i<240; i++)); do
    kill -0 "$pid" || { tail -30 "$run/server.log"; exit 1; }
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >"$run/health.json" 2>/dev/null; then break; fi
    sleep 1
done
if [[ ${2:-} == --serve ]]; then
    curl --noproxy '*' -fsS "http://127.0.0.1:$port/health" >"$run/health.json"
    echo "Model ready on 127.0.0.1:$port (GPU $visible). Press Enter to release."
    read -r _ || true
elif [[ ${2:-} == --web-query ]]; then
    python3 "$here/../agent/online.py" "$port" "$run"
elif [[ $# -gt 1 ]]; then
    python3 "$here/../agent/ask.py" --port "$port" --trace "$run/trace.jsonl" "$2"
else
    python3 "$here/smoke_client.py" "$port" "$run"
fi
awk -F, -v pid="$pid" '
    $2+0 == pid && $3+0 > peak[$1] {peak[$1]=$3+0}
    END {
        for (gpu in peak)
            print "Sampled server GPU peak (MiB):", peak[gpu], gpu
        exit (!length(peak))
    }
' "$run/memory.csv"
