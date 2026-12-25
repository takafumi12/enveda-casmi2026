#!/usr/bin/env bash
# PROP-137 段 2 の学習と記述の腕 NPX_glp の学習 (採点はしない)。2 本を 16 コアずつ並べる (32 コアの run_limited の中)
#   (a) NP_full (土台 A′ の H 1,137 + np の 241、final_train) を 16 seed・OOF つき → NP_full_det (同じ物を 8 seed・OOF なしで学び直す、
#       決定性の確かめ。台帳に足さない)
#   (b) NPXG_<r>_h<0|1> (NPX と同じ問い、np の学習の行の GLACIER・ICEBERG の 8 列を問いの中で並べ替え) を割り 5 × 2 本、8 seed・OOF つき
# 済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-137 nohup scripts/notify_run.sh p137-s2arms <log> -- scripts/run_limited.sh --cores 32 bash scripts/p137/s2arms_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src
test -f data/processed/p137/fit/np_rows.parquet
arm() {  # arm <name> <args...>
  local a=$1; shift
  if [ -f experiments/evidence/p137-s0/arms/$a.json ]; then echo "== skip $a (済み)"; return 0; fi
  echo "== arm $a $(date)"
  .venv/bin/python scripts/p137/fit_x.py --stage arm --arm $a "$@"
}
chainA() { arm NP_full --nseed 16; arm NP_full_det --nseed 8 --no-oof; echo "== A done $(date)"; }
chainB() { for r in r1 r2 r3 r4 r6; do for h in 0 1; do arm NPXG_${r}_h${h} --nseed 8; done; done; echo "== B done $(date)"; }
chainA > data/processed/p137/logs/s2arms_A.log 2>&1 &
pa=$!
chainB > data/processed/p137/logs/s2arms_B.log 2>&1 &
pb=$!
rc=0
wait $pa || rc=1
wait $pb || rc=$((rc + 2))
tail -n 3 data/processed/p137/logs/s2arms_A.log data/processed/p137/logs/s2arms_B.log
[ $rc -eq 0 ] || { echo "S2ARMS_CHAIN_FAILED rc=$rc"; exit 1; }
echo "S2ARMS_CHAIN_DONE $(date)"
