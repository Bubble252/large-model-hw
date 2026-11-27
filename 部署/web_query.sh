#!/usr/bin/env bash
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=${G006_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
exec 9>"$root/runs/web-query.lock"
flock -n 9 || { echo '本项目已有查询，请稍后重试。' >&2; exit 2; }
unset ALLOW_ALLOCATED_SHARED_GPU
for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -z "$apps" ]]; then
        exec bash "$here/smoke.sh" "$gpu" --web-query
    fi
done
echo '当前无空闲 GPU，请稍后重试。' >&2
exit 2
