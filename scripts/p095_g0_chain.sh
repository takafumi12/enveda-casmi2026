#!/usr/bin/env bash
# PROP-095 段 0: 5 本の z で PubChem 経路を回す (E180 400・MB116・E180 1,172 の順、GPU 1 枚で logits、CPU 20 コアで worker) → 採点
# 起動: nohup scripts/notify_run.sh p095-g0 data/processed/p095/logs/g0_chain.log -- bash scripts/p095_g0_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/processed/p095/g0 data/processed/p095/logs
G=${P095_GPU:-$(scripts/gpu_pick.sh)}
for p in e180_400 mb116 e180_rest1172; do
  if [ -s "data/processed/p095/g0/$p.json" ]; then echo "[p095-g0] $p は既にある → 飛ばす"; continue; fi
  echo "[p095-g0] $(date +%T) $p start (gpu $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=20 scripts/run_limited.sh --cores 20 .venv_fwd/bin/python scripts/p095_pcdiag.py --panel "$p" > "data/processed/p095/logs/g0_$p.log" 2>&1
  tail -n 1 "data/processed/p095/logs/g0_$p.log" | cut -c1-400
done
for p in e180_400 mb116 e180_rest1172; do test -s "data/processed/p095/g0/$p.json"; done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p095_g0_score.py > data/processed/p095/logs/g0_score.log 2>&1
tail -n 5 data/processed/p095/logs/g0_score.log
test -s experiments/evidence/p095-g0/g0.json
echo "[p095-g0] DONE"
