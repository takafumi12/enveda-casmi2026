#!/usr/bin/env bash
# PROP-084 ④ U7: engine 2 (+PCL) の完了を成果物で待つ → 候補 → GL/ICE (GPU 1) → 再生 → 採点 (§3.1 の規則で拒否・区分)
# 済んだ段 (cands_meta.json・gpu_meta.json・p084_meta.json がある) は飛ばす (2026-10-19 の再開用)
#   nohup scripts/notify_run.sh p084-u7 data/processed/p084/logs/u7_chain.log -- bash scripts/p084_u7_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
PANELS="mb116 e180_400 e180_rest1172"
for p in $PANELS; do
  until [ -s data/processed/p084/e2/pcl/$p/eng_lists.json ]; do
    grep -qi "Traceback\|AssertionError" data/processed/p084/logs/e2_pcl_$p.log 2>/dev/null && { echo "engine 2 失敗 $p"; exit 1; }
    sleep 30; done; done
for p in $PANELS; do
  d=data/processed/p084/g0/$p
  [ -s $d/cands_meta.json ] || CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p084_replay.py --stage cands --panel $p
  [ -s $d/gpu_meta.json ] || CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p084_replay.py --stage gpu --panel $p
  [ -s $d/p084_meta.json ] || CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p084_replay.py --stage replay --panel $p
  echo "replay done $p $(date +%T)"
done
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=12 scripts/run_limited.sh --cores 12 .venv/bin/python scripts/p084_replay.py --stage score
echo "U7 DONE"
