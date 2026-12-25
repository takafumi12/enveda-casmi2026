#!/usr/bin/env bash
# PROP-074 gate 0 の後段: engine 2 の 9 本 (3 cfg × 3 panel) がそろうのを待ち → 候補 → GL/ICE の点付け (GPU) → 全段の再生 (3 panel 並走) → 採点
#   nohup scripts/notify_run.sh p074-g0 data/processed/p074/logs/g0_chain.log -- bash scripts/p074_g0_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
PANELS="mb116 e180_400 e180_rest1172"
need() { for c in bag bagalt basealt; do for p in $PANELS; do [ -s data/processed/p074/e2/$c/$p/eng_lists.json ] || return 1; done; done; }
# engine 2 の chain (p074-e2) が走っている間だけ待つ。chain が消えて成果物が欠けていたら失敗
for i in $(seq 1 480); do
  need && break
  pgrep -f "p074_e2_chain.sh" > /dev/null || { sleep 30; need && break; echo "engine 2 の chain が成果物なしで終わった"; exit 1; }
  sleep 30
done
need
echo "e2 ready $(date +%T)"
CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p074_replay.py --stage cands
CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p074_replay.py --stage gpu
pids=(); first=40
for p in $PANELS; do
  CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=$first CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p074_replay.py \
    --stage replay --panel $p > data/processed/p074/logs/replay_$p.log 2>&1 & pids+=($!)
  first=$((first + 8))
done
rc=0; for pid in "${pids[@]}"; do wait $pid || rc=$?; done
[ $rc -eq 0 ] || { echo "replay failed rc=$rc"; tail -5 data/processed/p074/logs/replay_*.log; exit 1; }
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p074_replay.py --stage score
echo "G0 DONE"
