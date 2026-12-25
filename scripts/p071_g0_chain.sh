#!/usr/bin/env bash
# PROP-071 gate 0 の E180 の後段: engine 2 (p071_e2_chain) の完了を成果物で待つ → engine 2 の比較 → 候補 → GL/ICE (GPU 1) → 再生 → (MB116 の再生を待って) 採点
#   nohup scripts/notify_run.sh p071-g0 data/processed/p071/logs/g0_chain.log -- bash scripts/p071_g0_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for b in new old; do for p in mb116 e180_400 e180_rest1172; do
  until [ -s data/processed/p071/e2/$b/$p/eng_lists.json ]; do
    grep -qi "Traceback\|AssertionError" data/processed/p071/logs/e2_${b}_$p.log 2>/dev/null && { echo "engine 2 失敗 $b $p"; exit 1; }
    sleep 30; done; done; done
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_e2cmp.py
for p in e180_400 e180_rest1172; do
  CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage cands --panel $p
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p071_replay.py --stage gpu --panel $p
  CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage replay --panel $p
done
until [ -s data/processed/p071/g0/mb116/p071_meta.json ]; do
  grep -q "Traceback" data/processed/p071/logs/replay_mb116.log && { echo "MB116 の再生が失敗"; exit 1; }
  sleep 30; done
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_replay.py --stage score
echo "G0 DONE"
