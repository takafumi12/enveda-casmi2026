#!/usr/bin/env bash
# PROP-136 段 1 (表): 学び直す 2 つ = fragnet の stageA/B と derivation の prior_tables を R_s・R_m で作る (README §2.4・§2.5)。
#   record 表 3 種は tables_v1/res を再利用 (司令の決め 11-10、§2.1 の注記)。根は scripts/p136/prep_tables.py s|m が作る
#   fragnet: sets --nspec 32000 --seed 0 → countA → featB → fitA → fitB (rec は再利用なので回さない)
#   derivation: priors_build.py build 30000 → tables → prior_tables.pkl を res/derivation に写す
#     (res_derivation.py の parity は模擬の問いの ctx を読むので、模擬の問いの後に回す)
#   R_m は sets に P136_ROW_EXCL (up1 の外す行)。最後に prep_tables.py check で件数と封印 (R_m は assert_upstream_sealed)
#   python3 scripts/attention.py claim p136-s1t --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-s1t data/processed/p136/logs/s1t.log -- scripts/p136/s1_tables_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
L=$P/logs
PY=$WT/.venv_p136/bin/python

lane() {   # lane <name>
  local w=$1 R=$P/tab_$1
  local RES=$R/work/analysis/fe_v4/res
  test -s $WT/experiments/evidence/p136-s1/prep_tab_$w.json
  local envx=(P136_ROOT=$R PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=1)
  [ "$w" = m ] && envx+=(P136_ROW_EXCL=$R/work/row_excl.npy)
  run() { ( cd $R && env "${envx[@]}" CASMI_MAX_WORKERS=6 $WT/scripts/run_limited.sh --cores 6 $PY "$@" ); }
  if [ ! -s $RES/fragnet/stageB.txt ]; then
    echo "=== $(date '+%F %T') $w fragnet"
    run work/analysis/fe_v4/res_fragnet.py --step sets --nspec 32000 --seed 0
    run work/analysis/fe_v4/res_fragnet.py --step countA --procs 4
    run work/analysis/fe_v4/res_fragnet.py --step featB --procs 4
    run work/analysis/fe_v4/res_fragnet.py --step fitA
    run work/analysis/fe_v4/res_fragnet.py --step fitB --procs 4
    test -s $RES/fragnet/stageA.npz && test -s $RES/fragnet/stageB.txt
  fi
  if [ ! -s $RES/derivation/prior_tables.pkl ]; then
    echo "=== $(date '+%F %T') $w derivation"
    run work/analysis/class3_v2/priors_build.py build 30000
    run work/analysis/class3_v2/priors_build.py tables
    test -s $R/work/analysis/class3_v2/prior_tables.pkl
    cp $R/work/analysis/class3_v2/prior_tables.pkl $RES/derivation/prior_tables.pkl
  fi
  ( cd $WT && scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/prep_tables.py check $w )
  echo "=== $(date '+%F %T') $w DONE"
}

lane s > $L/tab_s.log 2>&1 & ps=$!
sleep 30
lane m > $L/tab_m.log 2>&1 & pm=$!
fail=0
wait $ps || { echo "tab_s FAILED"; tail -n 30 $L/tab_s.log; fail=1; }
wait $pm || { echo "tab_m FAILED"; tail -n 30 $L/tab_m.log; fail=1; }
[ $fail = 0 ] || exit 1
echo "p136-s1t ALL DONE"
