#!/usr/bin/env bash
# PROP-136 段 3 S3-4 の主: (1) O の版の identity の腕 NPX_r2_h0 → 137 の保存物と全桁一致 (ident) → (2) NPX@R の 10 本 (8 seed・OOF つき) を
# 16 コアずつ 2 本並べて学ぶ → (3) 採点 (score、evidence p136-s3/s3_4.json)。済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s34 <log> -- scripts/run_limited.sh --cores 32 bash scripts/p136/fit_xr_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src PYTHONHASHSEED=0
EVB=experiments/evidence/p136-s3/fit_xr
LG=data/processed/p136/logs/s34
mkdir -p $LG
arm() {  # arm <VAR> <name>
  local v=$1 a=$2
  if [ -f $EVB/$v/arms/$a.json ]; then echo "== skip $v $a (済み)"; return 0; fi
  echo "== arm $v $a $(date)"
  P136XR_VAR=$v .venv/bin/python scripts/p136/fit_xr.py --stage arm --arm $a --nseed 8
}
test -f data/processed/p136/fit_xr/O/p133/train.parquet
test -f data/processed/p136/fit_xr/R/p133/train.parquet
arm O NPX_r2_h0 > $LG/O_ident.log 2>&1
P136XR_VAR=O .venv/bin/python scripts/p136/fit_xr.py --stage ident
chainA() { for a in NPX_r1_h0 NPX_r1_h1 NPX_r2_h0 NPX_r2_h1 NPX_r3_h0; do arm R $a; done; echo "== A done $(date)"; }
chainB() { for a in NPX_r3_h1 NPX_r4_h0 NPX_r4_h1 NPX_r6_h0 NPX_r6_h1; do arm R $a; done; echo "== B done $(date)"; }
chainA > $LG/R_A.log 2>&1 &
pa=$!
chainB > $LG/R_B.log 2>&1 &
pb=$!
rc=0
wait $pa || rc=1
wait $pb || rc=$((rc + 2))
tail -n 3 $LG/R_A.log $LG/R_B.log
[ $rc -eq 0 ] || { echo "S34_CHAIN_FAILED rc=$rc"; exit 1; }
export CASMI_MAX_WORKERS=8
P136XR_VAR=R .venv/bin/python scripts/p136/fit_xr.py --stage score
echo "S34_CHAIN_DONE $(date)"
