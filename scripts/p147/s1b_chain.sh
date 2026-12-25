#!/usr/bin/env bash
# PROP-147 段 1 の記述の腕 B1ns (B1 − H′ の兄弟の hx の問い 486、addenda p147-rule-b1ns): p147-s1 の DONE を待つ → 腕 10 本 (NPX の交差 10 本、8 seed、
# 16 スレッド × 2 本並行) → fit_b.py --stage score を回し直す (score.json に B1ns-B1・B1ns-A が入る)。完了 = log の最後が "p147-s1b DONE"
#   python3 scripts/attention.py claim p147-s1b --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-s1b data/processed/p147/logs/s1b.log -- bash scripts/p147/s1b_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s1; mkdir -p $L
w=$(bash scripts/wait_tag.sh p147-s1 --deadline-min 2880 2>&1 || true)
echo "$w"   # p147-s1 の終端は ack しない (段 1 の判定のために担当 runner を起こす)
tail -1 data/processed/p147/logs/s1.log | grep -q "p147-s1 DONE" || { echo "$(date '+%F %T') CHAIN_FAILED: p147-s1 が DONE でない"; exit 1; }
for r in r1 r2 r3 r4 r6; do for h in h0 h1; do echo B1ns_${r}_${h}; done; done | \
  xargs -P 2 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage arm --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED arm {}"; exit 255; }'
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage score > $L/score_s1b.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: score"; exit 1; }
echo "$(date '+%F %T') p147-s1b DONE"
