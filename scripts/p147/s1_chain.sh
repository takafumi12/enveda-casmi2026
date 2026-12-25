#!/usr/bin/env bash
# PROP-147 段 1 の腕: 注入 p147-inj の DONE を待つ → hx の行の表 (prep_hx) → 腕 40 本 (B1・B1e・B1h・B1all × NPX の交差 10 本、8 seed、
# 16 スレッド × 2 本並行、A_0 の DONE も待つ) → 採点の一次 (evidence p147-s1/score.json)。完了 = log の最後が "p147-s1 DONE"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s1; mkdir -p $L
w=$(bash scripts/wait_tag.sh p147-inj p147-a0 --deadline-min 2160 2>&1 || true)
echo "$w"
tail -1 data/processed/p147/logs/inj.log | grep -q "p147-inj DONE" || { echo "$(date '+%F %T') CHAIN_FAILED: 注入 p147-inj が DONE でない"; exit 1; }
[ -f experiments/evidence/p147-s0/a0_ident.json ] && grep -q '"pass_": true' experiments/evidence/p147-s0/a0_ident.json || { echo "$(date '+%F %T') CHAIN_FAILED: A_0 が通っていない"; exit 1; }
[ -f data/processed/p147/feat_r/hx.parquet ] || { echo "$(date '+%F %T') CHAIN_FAILED: feat_r/hx.parquet が無い"; exit 1; }
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage prep_hx > $L/prep_hx.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: prep_hx"; exit 1; }
for st in B1 B1e B1h B1all; do for r in r1 r2 r3 r4 r6; do for h in h0 h1; do echo ${st}_${r}_${h}; done; done; done | \
  xargs -P 2 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage arm --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED arm {}"; exit 255; }'
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage score > $L/score.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: score"; exit 1; }
echo "$(date '+%F %T') p147-s1 DONE"
