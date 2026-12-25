#!/usr/bin/env bash
# PROP-124 (C) 段 1b の後半: v5_J−′ の再生 (lane × 腕 26 本、p114_replay、CPU 8 コア × 並列 P=4、memo は lane で共有) → 採点 (R1・H14・H13′) → 第 0 歩 (p124_s0.py)。
# prep (p124_v5jp.py --stage prep) は済んでいる前提。済んだ再生 (rows.parquet) は飛ばす。
# usage: CASMI_OWNER=PROP-124 nohup scripts/notify_run.sh p124-v5jp data/processed/p124/logs/v5jp.log -- bash scripts/p124_v5jp_chain.sh [P] &
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:-4}; TAG=t0
L=$(realpath data)/processed/p124/logs; mkdir -p $L/v5jp
OUT=$(realpath data)/processed/p124/p114/replay
one() {
  local s=$1
  [ -f $OUT/$s/$TAG/rows.parquet ] && { echo "skip $s"; return 0; }
  rm -rf $OUT/$s/$TAG
  ( flock 9; sleep 10 ) 9>$L/v5jp/.start.lock   # 起動をずらす (同時に起動すると run_limited が同じコアを選ぶ、11-03 実測)
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_v5jp_replay.py --spec $s --arms promote_rel_x1.0 --tag $TAG \
    > $L/v5jp/$s.log 2>&1 || { echo "replay $s FAILED (log $L/v5jp/$s.log)"; tail -n 3 $L/v5jp/$s.log | cut -c1-600; return 1; }
  echo "$(date '+%T') $(grep -h 'CHECK' $L/v5jp/$s.log | cut -c1-300)"
}
export -f one; export OUT TAG L
# 先頭 4 本は lane が別 (各 lane の metric_identity の memo を 1 回だけ作る、p124_v5jp_replay)
SPECS="v5jp_j_c1np_xf v5jp_j_c1x_base v5jp_mm2a_0_base v5jp_mm2a_1_base v5jp_mm2a_2_base v5jp_j_c1np_base"
for a in f0 f1 f2 f3 f4; do SPECS="$SPECS v5jp_j_c1x_$a"; done
for ln in mm2a_0 mm2a_1 mm2a_2; do for a in f0 f1 f2 f3 f4; do SPECS="$SPECS v5jp_${ln}_$a"; done; done
echo $SPECS | tr ' ' '\n' | xargs -P $P -I{} bash -c 'one {}' || { echo "CHAIN_FAILED replay"; exit 1; }
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p124_v5jp.py --stage score --tag $TAG > $L/v5jp_score.log 2>&1 \
  || { echo "CHAIN_FAILED score (log $L/v5jp_score.log)"; tail -n 5 $L/v5jp_score.log | cut -c1-800; exit 1; }
grep -h "p124 v5jp" $L/v5jp_score.log | cut -c1-600
# 第 0 歩 (v5_J−′ の per_mol を基準に使う)
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p124_s0.py > $L/s0.log 2>&1 \
  || { echo "CHAIN_FAILED s0 (log $L/s0.log)"; tail -n 5 $L/s0.log | cut -c1-800; exit 1; }
grep -h "p124 s0.*\(gate0\|identity\|branch_main\|DONE\)" $L/s0.log | cut -c1-600
echo "p124 v5jp chain ALL DONE $(date '+%F %T')"
