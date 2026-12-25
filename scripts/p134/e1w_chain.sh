#!/usr/bin/env bash
# PROP-134 段 3 (a) 案 (i) (司令の判断 11-08): engine 1 自身の窓 (pool の窓 + 生成) を up1 の部品・up1 の除きで作り直す
# (scripts/p134/hinj.py --mode identity、GPU 3 本の worker が同じ順の job を先着で取る、hinj_chain.sh の型)
# → 9c′ の点を窓に当て上位 60 を δ の表の行に mkey で (scripts/p134/e1_up1.py --stage wlanes、守り 6 lane と EV1)
# → H・h_c1 は 9c′ の経路の 5 割りの OOF を同じ窓に (--stage wh、CPU 16)。済んだ段 (出力の有無) は飛ばす。
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-e1w data/processed/p134/logs/e1w.log -- bash scripts/p134/e1w_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p134; L=$P/logs; CL=$L/e1w_claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p134-e1w start"
# 1 job ≤ ~45 分 (smoke の秒/問い: mm2a 3.95・e180 3.42・ev1 7.75・h 9.17、e1w_smoke_*.log)。守りと EV1 を先に、H を後に
JOBS=()
for s in mm2a_0 mm2a_1 mm2a_2 mb32 e180_400; do JOBS+=("$s 0 1"); done
for k in 0 1; do JOBS+=("e180_rest1172 $k 2"); done
for k in 0 1 2 3 4; do JOBS+=("ev1 $k 5"); done
for k in 0 1 2 3 4 5 6 7; do JOBS+=("h $k 8"); done
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 k=$2 n=$3 tag=e1w_${1}_c$2of$3; local out=$P/hfeat/${1}_up1_e1w/c${2}of${3}.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=identity CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --mode identity --set $s --chunk $k/$n > $L/$tag.log 2>&1 \
    || { tail -n 5 $L/$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $out ] || { tail -n 5 $L/$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
  grep -a "\[p134 hinj\] DONE" $L/$tag.log | tail -n 1 | cut -c1-300
}
worker() {
  local i=0
  for j in "${JOBS[@]}"; do
    i=$((i + 1))
    mkdir $CL/$i 2>/dev/null || continue
    gjob $j || return 1
  done
}
echo "=== $(date '+%F %T') GPU start (${#JOBS[@]} jobs)"
worker > $L/e1w_wA.log 2>&1 & pa=$!
sleep 90
worker > $L/e1w_wB.log 2>&1 & pb=$!
sleep 90
worker > $L/e1w_wC.log 2>&1 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
cat $L/e1w_wA.log $L/e1w_wB.log $L/e1w_wC.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb / C $rc"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
# ---- CPU: 9c′ の点 → δ の表の行
if [ ! -s experiments/evidence/p134-base/e1_up1_wlanes.json ]; then
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/e1_up1.py --stage wlanes > $L/e1w_lanes.log 2>&1 \
    || { tail -n 5 $L/e1w_lanes.log | cut -c1-600; echo "CHAIN_FAILED: wlanes"; exit 1; }
fi
grep -a "\[p134 e1" $L/e1w_lanes.log | cut -c1-500
if [ ! -s experiments/evidence/p134-base/e1_up1_wh.json ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/e1_up1.py --stage wh > $L/e1w_h.log 2>&1 \
    || { tail -n 5 $L/e1w_h.log | cut -c1-600; echo "CHAIN_FAILED: wh"; exit 1; }
fi
grep -a "\[p134 e1" $L/e1w_h.log | cut -c1-500
echo "=== $(date '+%F %T') p134-e1w DONE"
