#!/usr/bin/env bash
# PROP-147 段 2 の chain (tag p147-s2): ranker_m_b の学習 p147-rkb の DONE を待つ → H・hx の窓の点を B の割りの OOF で作り直し
# (e1w_b --stage wh、W1 identity が通らなければ止まる、W5 を記録) → e1_all (e1w_b --stage eall、退化の線で B2a・B2b の可否)
# → 既定の経路の identity (fit_b --stage ident2 の evidence が pass) → 腕 (B2・B2e・B2a・B2b・B3 × NPX の交差 10 本、8 seed、
# 16 スレッド × 3 本並行。B2a・B2b は e1all.json の defined が true のときだけ) → 採点の一次 (evidence p147-s2/score.json)。
# 完了 = log の最後が "p147-s2 DONE"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s2; mkdir -p $L
EV=experiments/evidence/p147-s2
w=$(bash scripts/wait_tag.sh p147-rkb --deadline-min 600 2>&1 || true)
echo "$w"
tail -1 data/processed/p147/logs/rkb.log | grep -q "p147-rkb DONE" || { echo "$(date '+%F %T') CHAIN_FAILED: p147-rkb が DONE でない"; exit 1; }
if [ ! -s $EV/e1w_b.json ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/e1w_b.py --stage wh > $L/e1w_b.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: e1w_b wh (W1 か配線)"; exit 1; }
fi
grep -q '"W1_pass": true' $EV/e1w_b.json || { echo "$(date '+%F %T') CHAIN_FAILED: W1 が通っていない"; exit 1; }
echo "$(date '+%F %T') e1w_b 済み (W1 pass)"
if [ ! -s $EV/e1all.json ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/e1w_b.py --stage eall > $L/e1all.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: e1w_b eall"; exit 1; }
fi
grep -q '"pass": true' $EV/ident_default.json || { echo "$(date '+%F %T') CHAIN_FAILED: 既定の経路の identity (ident_default.json) が pass でない"; exit 1; }
SETS="B2 B2e"
if grep -q '"defined": true' $EV/e1all.json; then SETS="$SETS B2a B2b"; else echo "$(date '+%F %T') B2a・B2b は定義できず (e1all.json の over_line)、腕を回さない"; fi
SETS="$SETS B3"
echo "$(date '+%F %T') 腕: $SETS"
for st in $SETS; do for r in r1 r2 r3 r4 r6; do for h in h0 h1; do
  [ -s data/processed/p147/fit_b/arms/${st}_${r}_${h}/pred.pkl ] || echo ${st}_${r}_${h}
done; done; done | \
  xargs -P 3 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage arm --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED arm {}"; exit 255; }; echo "$(date "+%F %T") arm {} 済み"'
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage score2 > $L/score.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: score2"; exit 1; }
echo "$(date '+%F %T') p147-s2 DONE"
