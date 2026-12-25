#!/usr/bin/env bash
# PROP-143 段 0a (記述): fz の族の中を分けた 3 腕 (fzx = 掛け合わせ 5 列だけ O / fzc = 残り 17 列だけ O / fz2 = 2 族を並べる 177 列) の
# NPX 10 本 × 8 seed を 8 コアずつ 2 本並べて学ぶ → EV1 の族の採点 (score_fam、evidence p143-s0a/s3_4_fam/) → H の OOF (s0a_oof.py)
# 器は scripts/p136/fit_xr.py (PROP-136 の族の腕と同じ経路)。済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-143 nohup scripts/notify_run.sh p143-s0a <log> -- scripts/run_limited.sh --cores 16 bash scripts/p143/s0a_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=8 PYTHONPATH=$PWD/src PYTHONHASHSEED=0
EVB=experiments/evidence/p143-s0a/fit_xr
LG=data/processed/p143/logs/s0a
mkdir -p $LG
FAMS="fzx fzc fz2"
arm() {  # arm <VAR> <name> [args]
  local v=$1 a=$2; shift 2
  if [ -f $EVB/$v/arms/$a.json ]; then echo "== skip $v $a (済み)"; return 0; fi
  echo "== arm $v $a $(date)"
  P136XR_VAR=$v .venv/bin/python scripts/p136/fit_xr.py --stage arm --arm $a "$@"
}
for f in $FAMS; do
  if [ ! -f data/processed/p143/fit_xr/R-$f/p133/train.parquet ]; then
    P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage featx > $LG/featx_$f.log 2>&1
    P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage prep > $LG/prep_$f.log 2>&1
  fi
done
echo "== featx・prep 済み $(date)"
ARMS=(NPX_r1_h0 NPX_r1_h1 NPX_r2_h0 NPX_r2_h1 NPX_r3_h0 NPX_r3_h1 NPX_r4_h0 NPX_r4_h1 NPX_r6_h0 NPX_r6_h1)
JOBS=()
for f in $FAMS; do for a in "${ARMS[@]}"; do JOBS+=("R-$f $a"); done; done
worker() {  # worker <k>  (k = 0..1)
  local k=$1 i=0
  for j in "${JOBS[@]}"; do
    if [ $((i % 2)) -eq $k ]; then arm $j --nseed 8; fi
    i=$((i + 1))
  done
  echo "== worker $k done $(date)"
}
worker 0 > $LG/w0.log 2>&1 & p0=$!
worker 1 > $LG/w1.log 2>&1 & p1=$!
rc=0
wait $p0 || rc=1
wait $p1 || rc=$((rc + 2))
tail -n 2 $LG/w0.log $LG/w1.log
[ $rc -eq 0 ] || { echo "S0A_CHAIN_FAILED rc=$rc"; exit 1; }
export CASMI_MAX_WORKERS=16
for f in $FAMS; do
  [ -f experiments/evidence/p143-s0a/s3_4_fam/$f.json ] || P136XR_VAR=R-$f .venv/bin/python scripts/p136/fit_xr.py --stage score_fam > $LG/score_$f.log 2>&1
done
.venv/bin/python scripts/p143/s0a_oof.py > $LG/oof.log 2>&1
tail -n 1 $LG/score_*.log $LG/oof.log
echo "S0A_CHAIN_DONE $(date)"
