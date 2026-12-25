#!/usr/bin/env bash
# PROP-134 段 2 (f): δ の e1 の注入 (scripts/p134/hinj.py、up1 の部品と up1 の除き、GPU 3 本の worker が同じ順の job を先着で取り、job ごとに gpu_pick)
# → δ の 150 列の表 (scripts/p134/delta_tab.py --stage table、CPU)。候補の表 (--stage cands) は先に作ってある前提。glice_chain.sh の型。
# 済んだ段 (出力の有無) は飛ばす。
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-hinj data/processed/p134/logs/hinj.log -- bash scripts/p134/hinj_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p134; L=$P/logs; CL=$L/hinj_claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p134-hinj start"
for s in h ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do
  [ -s $P/cands/$s.parquet ] || { echo "CHAIN_FAILED: 候補の表 $s が無い"; exit 1; }
done
# set と chunk の数 (H 6.5 s/問い・J 型 1〜4 s/問い・lane 17〜30 分 / 400 分子 の実測から、1 job ≤ ~45 分)
JOBS=()
for k in 0 1 2 3 4 5; do JOBS+=("h $k 6"); done
for k in 0 1 2; do JOBS+=("ev1 $k 3"); done
for k in 0 1; do JOBS+=("e180_rest1172 $k 2"); done
for s in mm2a_0 mm2a_1 mm2a_2 e180_400 mb32; do JOBS+=("$s 0 1"); done
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 k=$2 n=$3 tag=${1}_c$2of$3; local out=$P/hfeat/${1}_up1/c${2}of${3}.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --set $s --chunk $k/$n > $L/hinj_$tag.log 2>&1 \
    || { tail -n 5 $L/hinj_$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $out ] || { tail -n 5 $L/hinj_$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
  grep -a "\[p134 hinj\] DONE" $L/hinj_$tag.log | tail -n 1 | cut -c1-600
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
worker > $L/hinj_wA.log 2>&1 & pa=$!
sleep 90
worker > $L/hinj_wB.log 2>&1 & pb=$!
sleep 90
worker > $L/hinj_wC.log 2>&1 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
cat $L/hinj_wA.log $L/hinj_wB.log $L/hinj_wC.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb / C $rc"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
# ---- CPU: δ の 150 列の表
miss=""; for s in h h_c1 ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do [ -s $P/feat/$s.parquet ] || miss="$miss,$s"; done; miss=${miss#,}
if [ -n "$miss" ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/delta_tab.py --stage table --lanes $miss > $L/delta_tab.log 2>&1 \
    || { tail -n 5 $L/delta_tab.log | cut -c1-600; echo "CHAIN_FAILED: table"; exit 1; }
fi
grep -a "\[p134 tab\]" $L/delta_tab.log | cut -c1-600
echo "=== $(date '+%F %T') p134-hinj DONE"
