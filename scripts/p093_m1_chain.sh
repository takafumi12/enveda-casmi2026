#!/usr/bin/env bash
# PROP-093 M1 (最終の再生による拒否の判定): rest1172 の engine 2 (live) の終わりを待ち → cands (rest1172) → gpu (3 panel) → replay (3 panel) → score。
#   nohup scripts/notify_run.sh p093-m1 data/processed/p093/logs/m1.log -- scripts/p093_m1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
CHK=data/processed/p093/e2/live/e2k25/e180_rest1172/p093_check.json
for i in $(seq 1 360); do [ -f "$CHK" ] && break; sleep 30; done
[ -f "$CHK" ] || { echo "rest1172 の engine 2 が 3 h で終わらない"; exit 1; }
grep -q '"ok": true' "$CHK" || { echo "rest1172 の engine 2 の check が ok でない"; exit 1; }
echo "=== $(date +%H:%M) cands rest1172"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_replay.py --stage cands --panel e180_rest1172
gpu=""
for i in $(seq 1 120); do gpu=$(scripts/gpu_pick.sh 2>/dev/null || true); [ -n "$gpu" ] && break; sleep 60; done
[ -n "$gpu" ] || { echo "GPU が 2 h 空かない"; exit 1; }
echo "=== $(date +%H:%M) gpu (GPU $gpu)"
CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p093_replay.py --stage gpu
echo "=== $(date +%H:%M) replay"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_replay.py --stage replay
echo "=== $(date +%H:%M) score"
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p093_replay.py --stage score
echo "=== M1 chain DONE $(date +%H:%M)"
