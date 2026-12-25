#!/usr/bin/env bash
# PROP-137 考察レビュー 1 巡目 M1 の記述の腕 2 つの学習と採点 (11-11)。2 本を 16 コアずつ並べる (32 コアの run_limited の中)
#   (a) E180C1 = A′ + enveda-180 の C1 の正例 2,168 問い (133 の D_T と同じ wq・層 C1 の中の割合 t 0.25)、8 seed・OOF つき
#   (b) NPXN_<r>_h<0|1> (= NPX@nA′、NPX と同じ問いで木を A′ の 224 に固定、早期停止と OOF なし) を割り 5 × 2 本、8 seed
#   → 両方済んだら fit_x.py --stage m1 (採点、experiments/evidence/p137-m1/m1.json)
# 済んだ腕は飛ばす (落ちたら同じ命令で再開できる)
# usage: CASMI_OWNER=PROP-137 nohup scripts/notify_run.sh p137-m1 <log> -- scripts/run_limited.sh --cores 32 bash scripts/p137/m1arms_chain.sh &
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
chainA() { arm E180C1 --nseed 8; echo "== A done $(date)"; }
chainB() { for r in r1 r2 r3 r4 r6; do for h in 0 1; do arm NPXN_${r}_h${h} --nseed 8 --no-oof; done; done; echo "== B done $(date)"; }
chainA > data/processed/p137/logs/m1arms_A.log 2>&1 &
pa=$!
chainB > data/processed/p137/logs/m1arms_B.log 2>&1 &
pb=$!
rc=0
wait $pa || rc=1
wait $pb || rc=$((rc + 2))
tail -n 3 data/processed/p137/logs/m1arms_A.log data/processed/p137/logs/m1arms_B.log
[ $rc -eq 0 ] || { echo "M1ARMS_CHAIN_FAILED rc=$rc"; exit 1; }
if [ ! -f experiments/evidence/p137-m1/m1.json ]; then
  CASMI_MAX_WORKERS=8 .venv/bin/python scripts/p137/fit_x.py --stage m1
fi
echo "M1ARMS_CHAIN_DONE $(date)"
