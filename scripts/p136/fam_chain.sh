#!/usr/bin/env bash
# PROP-136 段 3 (23 人目): (1) S3-5 提出用の C NP_full@R (16 seed・OOF・final_train で台帳に) → θ (2) S3-4 の記述の腕: R の列を族ごとに O へ戻した
# NPX の 10 本 × 族 5 つ (fz・views・fragnet・frag2・el = 元素 5 列を外す) を 10 コアずつ 3 本並べて学ぶ → 族ごとの採点 (evidence p136-s3/s3_4_fam/)
# 済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-fam <log> -- scripts/run_limited.sh --cores 30 bash scripts/p136/fam_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=10 PYTHONPATH=$PWD/src PYTHONHASHSEED=0
EVB=experiments/evidence/p136-s3/fit_xr
LG=data/processed/p136/logs/fam
mkdir -p $LG
FAMS="fz views fragnet frag2 el"
arm() {  # arm <VAR> <name> [args]
  local v=$1 a=$2; shift 2
  if [ -f $EVB/$v/arms/$a.json ]; then echo "== skip $v $a (済み)"; return 0; fi
  echo "== arm $v $a $(date)"
  P136XR_VAR=$v .venv/bin/python scripts/p136/fit_xr.py --stage arm --arm $a "$@"
}
for f in $FAMS; do
  if [ ! -f data/processed/p136/fit_xr/R-$f/p133/train.parquet ]; then
    [ $f = el ] || P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage featx > $LG/featx_$f.log 2>&1
    P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage prep > $LG/prep_$f.log 2>&1
  fi
done
ARMS=(NPX_r1_h0 NPX_r1_h1 NPX_r2_h0 NPX_r2_h1 NPX_r3_h0 NPX_r3_h1 NPX_r4_h0 NPX_r4_h1 NPX_r6_h0 NPX_r6_h1)
JOBS=()
for f in $FAMS; do for a in "${ARMS[@]}"; do JOBS+=("R-$f $a"); done; done
worker() {  # worker <k>  (k = 0..2、NP_full は worker 0 の先頭)
  local k=$1 i=0
  if [ $k -eq 0 ]; then P136XR_REG=1 arm R NP_full --nseed 16; fi
  for j in "${JOBS[@]}"; do
    if [ $((i % 3)) -eq $k ]; then arm $j --nseed 8; fi
    i=$((i + 1))
  done
  echo "== worker $k done $(date)"
}
worker 0 > $LG/w0.log 2>&1 & p0=$!
worker 1 > $LG/w1.log 2>&1 & p1=$!
worker 2 > $LG/w2.log 2>&1 & p2=$!
rc=0
wait $p0 || rc=1
wait $p1 || rc=$((rc + 2))
wait $p2 || rc=$((rc + 4))
tail -n 2 $LG/w0.log $LG/w1.log $LG/w2.log
[ $rc -eq 0 ] || { echo "FAM_CHAIN_FAILED rc=$rc"; exit 1; }
export CASMI_MAX_WORKERS=8
P136XR_VAR=R .venv/bin/python scripts/p136/fit_xr.py --stage final_theta > $LG/final_theta.log 2>&1
for f in $FAMS; do
  [ -f experiments/evidence/p136-s3/s3_4_fam/$f.json ] || P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage score_fam > $LG/score_$f.log 2>&1
done
tail -n 1 $LG/final_theta.log $LG/score_*.log
echo "FAM_CHAIN_DONE $(date)"
