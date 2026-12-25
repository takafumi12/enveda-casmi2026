#!/usr/bin/env bash
# PROP-136 段 3 S3-3: δ_R の e1 の列の注入 (scripts/p136/hinj_m.py --mode set、R_m の一式、.venv_fwd) → δ_R の 155 列の表 (scripts/p136/delta_tab_r.py、CPU)。
# p134/hinj_chain.sh の型 (GPU 3 本の worker が同じ順の job を先着で取り、job ごとに gpu_pick)。済んだ chunk (出力の pkl の有無) は飛ぶ。
# 注入は PYTHONHASHSEED=0 で回す (engine.py の merge_spectra の後の付加イオンの選び方が同点のとき set の順で替わる、injid_cmp.py の所見)。
# 最後に p136-repro (2) の a_ctl を .venv_fwd の窓で出し直す用の bank B_m の窓 (守りの 5 lane、記述) を足し、e1_up1_m.py --stage ctl まで。
#   python3 scripts/attention.py claim p136-injm --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-injm data/processed/p136/logs/injm.log -- bash scripts/p136/inj_m_chain.sh &
set -uo pipefail
VENV=.venv_fwd
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p136; L=$P/logs/injm; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p136-injm start"
for s in h ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do
  test -s $P/hfeat_m/jobs/$s.pkl || { echo "CHAIN_FAILED: jobs $s が無い"; exit 1; }
  test -s $D/p134/cands/$s.parquet || { echo "CHAIN_FAILED: 候補の表 $s が無い"; exit 1; }
done
# 1 job ≤ ~45 分 (smoke: EV1 の set 6 問いで 3.4 秒/問い、O の H は 6.5 秒/問い)
JOBS=()
for k in 0 1 2 3 4 5; do JOBS+=("h $k 6 set"); done
for k in 0 1 2; do JOBS+=("ev1 $k 3 set"); done
for k in 0 1; do JOBS+=("e180_rest1172 $k 2 set"); done
for s in mm2a_0 mm2a_1 mm2a_2 e180_400 mb32; do JOBS+=("$s 0 1 set"); done
for s in e180_400 mb32 mm2a_0 mm2a_1 mm2a_2; do JOBS+=("$s 0 1 bkb"); done
NSET=16
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 k=$2 n=$3 m=$4 tag out args
  if [ $m = set ]; then
    tag=injm_${s}_c${k}of${n}; out=$P/hfeat_m/${s}_up1_inj/c${k}of${n}.pkl; args="--mode set"; hs=0
  else
    tag=e1wm_${s}_bkb_c${k}of${n}; out=$P/hfeat_m/${s}_up1_e1w_bkb/c${k}of${n}.pkl; args="--mode window --bank b"; hs=random
  fi
  [ -s $out ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 PYTHONHASHSEED=$hs P136_NUMBA_CACHE=$P/numba_cache_hinj_m_${VENV#.} scripts/run_limited.sh --cores 6 $VENV/bin/python scripts/p136/hinj_m.py \
      --stage run --set $s --chunk $k/$n $args > $L/$tag.log 2>&1 \
    || { tail -n 5 $L/$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $out ] || { tail -n 5 $L/$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
  grep -a "\[p136 hinj_m\] DONE" $L/$tag.log | tail -n 1 | cut -c1-200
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
worker > $L/wA.log 2>&1 & pa=$!
sleep 90
worker > $L/wB.log 2>&1 & pb=$!
sleep 90
worker > $L/wC.log 2>&1 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
cat $L/wA.log $L/wB.log $L/wC.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb / C $rc"; exit 1; }
n=$(ls $P/hfeat_m/*_up1_inj/c*of*.pkl | wc -l)
[ "$n" -eq "$NSET" ] || { echo "CHAIN_FAILED: 注入の pkl $n / $NSET"; exit 1; }
echo "=== $(date '+%F %T') GPU DONE ($n pkl + bkb 5)"
# ---- CPU: δ_R の 155 列の表
miss=""; for s in h h_c1 ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do [ -s $P/feat_r/$s.parquet ] || miss="$miss,$s"; done; miss=${miss#,}
if [ -n "$miss" ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/delta_tab_r.py --lanes $miss > $L/tab_r.log 2>&1 \
    || { tail -n 5 $L/tab_r.log | cut -c1-900; echo "CHAIN_FAILED: tab_r"; exit 1; }
fi
grep -a "\[p136 tab_r\]" $L/tab_r.log | cut -c1-600
# ---- CPU: p136-repro (2) の a_ctl (.venv_fwd の窓、記述)
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/e1_up1_m.py --stage ctl --sets e180_400,mb32,mm2a_0,mm2a_1,mm2a_2 > $L/ctl.log 2>&1 \
  || { tail -n 5 $L/ctl.log | cut -c1-600; echo "CHAIN_FAILED: ctl (表は済み)"; exit 1; }
echo "=== $(date '+%F %T') p136-injm DONE ($n pkl、表 9、ctl)"
