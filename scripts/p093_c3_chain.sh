#!/usr/bin/env bash
# PROP-093 C3・C9: engine 2 を本線 (base)・g ≡ 0 (g0)・本当の g (live) で回し、p084 の保存物と比べる (各段は p093_e2.py が assert)。
#   nohup scripts/notify_run.sh <tag> <log> -- scripts/p093_c3_chain.sh [--stub] "e180_400 g0" "e180_400 live" ... &
# 段の既定: e180_400 base / g0 / live → mb116 g0 / live。GPU は段ごとに gpu_pick で取る。
set -euo pipefail
cd "$(dirname "$0")/.."
STUB=""
if [ "${1:-}" = "--stub" ]; then STUB="--stub"; shift; fi
if [ "$#" -eq 0 ]; then set -- "e180_400 base" "e180_400 g0" "e180_400 live" "mb116 g0" "mb116 live"; fi
for spec in "$@"; do
  read -r panel mode <<<"$spec"
  extra=""; [ "$mode" != "base" ] && extra="$STUB"
  gpu=$(scripts/gpu_pick.sh)
  echo "=== $(date +%H:%M) $panel $mode $extra (GPU $gpu)"
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
    scripts/p093_e2.py --panel "$panel" --mode "$mode" $extra
done
echo "=== C3 chain DONE $(date +%H:%M)"
