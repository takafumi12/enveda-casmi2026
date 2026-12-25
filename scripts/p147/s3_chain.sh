#!/usr/bin/env bash
# PROP-147 段 3 の chain (tag p147-s3): lane rm を C の学習の行に (scripts/p147/rm_rows.py) → 腕 B3mn・B3me・B3mc × NPX の交差 10 本
# (8 seed、16 スレッド × 3 本並行、B3mn から) → 採点の一次 (fit_b --stage score3 → experiments/evidence/p147-s3/score.json)。
# 前段: rm_rows.py --stage hprime (H′ の兄弟の差し替え、experiments/evidence/p147-s3/hprime_fold_rm.json) が済んでいること。
# 見込みと規則は値の前に rule.json の addenda p147-rule-s3fc。各段は出力があれば飛ぶ。完了 = log の最後が "p147-s3 DONE"
#   python3 scripts/attention.py claim p147-s3 --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-s3 data/processed/p147/logs/s3.log -- bash scripts/p147/s3_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/s3; mkdir -p $L
EV=experiments/evidence/p147-s3
FB=data/processed/p147/fit_b
grep -q '"p147-rule-s3fc"' experiments/evidence/p147-rule/rule.json || { echo "$(date '+%F %T') CHAIN_FAILED: 見込みの登録し直し (p147-rule-s3fc) が無い"; exit 1; }
[ -s $EV/hprime_fold_rm.json ] && [ -s $FB/hprime_fold_rm.parquet ] || { echo "$(date '+%F %T') CHAIN_FAILED: H′ の兄弟の差し替え (rm_rows --stage hprime) が済んでいない"; exit 1; }
if [ ! -s $FB/rm_rows.parquet ]; then
  scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/rm_rows.py --stage rows > $L/rows.log 2>&1 || { tail -n 5 $L/rows.log | cut -c1-600; echo "$(date '+%F %T') CHAIN_FAILED: rm_rows rows"; exit 1; }
fi
echo "$(date '+%F %T') rm の行 済み: $(grep -a 'done rows' $L/rows.log | tail -1 | cut -c1-300)"
if [ ! -s data/processed/p147/e1w_b/rm_w.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/rm_rows.py --stage e1w > $L/e1w.log 2>&1 || { tail -n 5 $L/e1w.log | cut -c1-600; echo "$(date '+%F %T') CHAIN_FAILED: rm_rows e1w"; exit 1; }
fi
echo "$(date '+%F %T') rm の stk の源 済み: $(grep -a 'done e1w' $L/e1w.log | tail -1 | cut -c1-400)"
for st in B3mn B3me B3mc; do for r in r1 r2 r3 r4 r6; do for h in h0 h1; do
  [ -s $FB/arms/${st}_${r}_${h}/pred.pkl ] || echo ${st}_${r}_${h}
done; done; done | \
  xargs -P 3 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage arm --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED arm {}"; tail -n 5 '$L'/{}.log | cut -c1-600; exit 255; }; echo "$(date "+%F %T") arm {} 済み"'
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage score3 > $L/score.log 2>&1 || { tail -n 5 $L/score.log | cut -c1-600; echo "$(date '+%F %T') CHAIN_FAILED: score3"; exit 1; }
grep -a "score" $L/score.log | tail -1 | cut -c1-600
echo "$(date '+%F %T') p147-s3 DONE"
