#!/usr/bin/env bash
# PROP-046: E180 の再生 (2 panel) → g-C・g-pc の採点 → 段ごとの残存率。MB116 の再生は済み (data/processed/p046/replay/mb116)。
# 起動: nohup scripts/notify_run.sh p046-chain data/processed/p046/logs/chain.log -- bash scripts/p046_chain.sh &
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
for p in e180_400 e180_rest1172; do
  if [ -s data/processed/p046/replay/$p/p046_replay_meta.json ]; then echo "[p046] $p 再生済み"; continue; fi
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p046_replay.py $p
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p046_score.py
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p046_survival.py
test -s experiments/evidence/p046-gC/gC_pc.json && test -s experiments/evidence/p046-gB/survival.json
echo "[p046] chain DONE"
