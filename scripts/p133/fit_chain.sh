#!/usr/bin/env bash
# PROP-133 段 2 (CPU): 学習の表 → A′ のビット一致 → A′・K-LC の腕 (Ar71・Ar50) → P3 の計算し直し (fc) → 残りの腕。
# 判定の集計 (EV1・守り・梯子) は別の段 (この chain は腕の予測までを作る)。済んだ段 (evidence の有無) は飛ばす。
# 腕は 2 本ずつ (16 コア × 2)、job の一覧を先着で取る。D_nC・D_minus_nCm は C・C_minus の木の数を待つ。
#   python3 scripts/attention.py claim p133-fit --owner PROP-133
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-fit data/processed/p133/logs/fit.log -- bash scripts/p133/fit_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; L=$D/p133/logs/fit; CL=$L/claim; EV=experiments/evidence/p133-s2
mkdir -p $L; rm -rf $CL; mkdir -p $CL/a $CL/b
PY=".venv/bin/python scripts/p133/fit_arms.py"
run() { CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 $PY "$@"; }
echo "=== $(date '+%F %T') p133-fit start"
[ -s $D/p133/fit/train.parquet ] && [ -s $D/p133/fit/arms.pkl ] && [ -s $EV/prep.json ] || { run --stage prep > $L/prep.log 2>&1 || { tail -20 $L/prep.log; echo "CHAIN_FAILED: prep"; exit 1; }; }
[ -s $EV/bit.json ] || { run --stage bit > $L/bit.log 2>&1 || { tail -20 $L/bit.log; echo "CHAIN_FAILED: bit (A′ のビット一致)"; exit 1; }; }
grep -q '"pass": true' $EV/bit.json || { echo "CHAIN_FAILED: bit.json が pass でない"; exit 1; }
arm_job() {   # $1 = 腕
  local a=$1
  [ -s $EV/arms/$a.json ] && { echo "skip $a"; return 0; }
  case $a in D_nC) dep=C ;; D_minus_nCm) dep=C_minus ;; *) dep= ;; esac
  if [ -n "$dep" ]; then
    for k in $(seq 1 600); do [ -s $EV/arms/$dep.json ] && break; sleep 60; done
    [ -s $EV/arms/$dep.json ] || { echo "$a: $dep の木の数が来ない"; return 1; }
  fi
  echo "--- $(date '+%F %T') arm $a"
  run --stage arm --arm $a > $L/arm_$a.log 2>&1 || { tail -20 $L/arm_$a.log; echo "arm $a FAILED"; return 1; }
  tail -1 $L/arm_$a.log
}
pool2() {   # $1 = claim の dir、残り = 腕
  local cl=$1; shift; local J=("$@")
  worker() { local i=0; for j in "${J[@]}"; do i=$((i + 1)); mkdir $cl/$i 2>/dev/null || continue; arm_job $j || return 1; done; }
  worker > $L/$(basename $cl)_w1.log 2>&1 & local p1=$!; sleep 20
  worker > $L/$(basename $cl)_w2.log 2>&1 & local p2=$!
  wait $p1; local r1=$?; wait $p2; local r2=$?
  cat $L/$(basename $cl)_w1.log $L/$(basename $cl)_w2.log
  [ $r1 -eq 0 ] && [ $r2 -eq 0 ]
}
pool2 $CL/a A_prime Ar71 Ar50 || { echo "CHAIN_FAILED: A′・Ar"; exit 1; }
[ -s experiments/evidence/p133-rule/forecast_p3.json ] || { run --stage fc > $L/fc.log 2>&1 || { tail -20 $L/fc.log; echo "CHAIN_FAILED: fc"; exit 1; }; }
echo "=== $(date '+%F %T') fc done (P3 は experiments/evidence/p133-rule/forecast_p3.json、腕の差の前に ledger へ)"
pool2 $CL/b C C_minus X D D_minus D_T D_T_minus_c1 B B_s C_c1 C_a C_b C_a_minus C_b_minus X_nH X_nA D_nC D_minus_nCm \
  || { echo "CHAIN_FAILED: 腕"; exit 1; }
echo "=== $(date '+%F %T') p133-fit done (腕 $(ls $EV/arms/*.json | wc -l) 本)"
