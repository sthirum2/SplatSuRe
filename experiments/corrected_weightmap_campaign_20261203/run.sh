#!/usr/bin/env bash
set -euo pipefail
e="$PWD/experiments/corrected_weightmap_campaign_20261203"
a="$PWD/analysis/corrected_weightmap_campaign_20261203"
p=/home/guest-user/miniconda3/envs/splatsure-sm120/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
test -s "$e/preflight.json"
(
 while true; do
  date -Is
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
  df -Pk .
  du -sk "$e"
  find .git/objects/pack -maxdepth 1 -name 'tmp_pack*' -printf '%f %s\n'
  sleep 30
 done
) > "$e/logs/health_$$.log" 2>&1 &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
if (( $# == 0 )); then
 set -- '2 A' '2 DE' '3 A' '4 A' '3 D' '4 D' '3 E' '4 E'
fi
for key in "$@"; do
 read -r stage arm <<< "$key"
 if (( $(df -Pk . | awk 'NR==2 {print $4}') < 104857600 )); then
  echo "Storage below 100 GiB before stage $stage $arm"
  exit 1
 fi
 "$p" -B "$e/campaign.py" "$stage" "$arm"
 "$p" -B "$a/evaluate.py" "$stage" "$arm"
done
