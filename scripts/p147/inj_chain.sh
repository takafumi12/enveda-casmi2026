#!/usr/bin/env bash
# PROP-147 段 1: lane hx (PROP-133 の HOLDX の問い 9,700) の R_m の注入 (hinj_m.py --mode set) と engine 1 の窓 (--mode window、段 2 の e1_raw・守りの相手)
# → δ_R の 155 列の表 (scripts/p147/tab_r_hx.py、CPU)。scripts/p136/inj_m_chain.sh の型 (GPU 3 本の worker が同じ順の job を先着で取り、job ごとに gpu_pick)。
# 済んだ chunk (出力の pkl の有無) は飛ぶ。注入は PYTHONHASHSEED=0 (p136 の所見)。窓は .venv_fwd (p136-s3-ident-venv)。
#   python3 scripts/attention.py claim p147-inj --owner PROP-147
#   CASMI_OWNER=PROP-147 nohup scripts/notify_run.sh p147-inj data/processed/p147/logs/inj.log -- bash scripts/p147/inj_chain.sh &
set -uo pipefail
VENV=.venv_fwd
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p147; P6=$D/p136; L=$P/logs/inj; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p147-inj start"
test -s $P/hfeat_m/jobs/hx.pkl || { echo "CHAIN_FAILED: jobs hx が無い"; exit 1; }
test -s $D/p133/cands/hx.parquet || { echo "CHAIN_FAILED: 候補の表 hx が無い"; exit 1; }
# 1 job ~405 問い (smoke: set 7 秒/問い (最初の compile 込み)、O の hx は 3.7 秒/問い)。set を先に (表が段 1 の腕に要る)
JOBS=()
for k in $(seq 0 23); do JOBS+=("$k set"); done
for k in $(seq 0 23); do JOBS+=("$k window"); done
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local k=$1 m=$2 tag out hs
  if [ $m = set ]; then tag=injm_hx_c${k}of24; out=$P/hfeat_m/hx_up1_inj/c${k}of24.pkl; hs=0
  else tag=e1wm_hx_c${k}of24; out=$P/hfeat_m/hx_up1_e1w/c${k}of24.pkl; hs=random; fi
  [ -s $out ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 PYTHONHASHSEED=$hs P136_NUMBA_CACHE=$P6/numba_cache_hinj_m_${VENV#.} scripts/run_limited.sh --cores 6 $VENV/bin/python scripts/p136/hinj_m.py \
      --stage run --set hx --chunk $k/24 --mode $m > $L/$tag.log 2>&1 \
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
n1=$(ls $P/hfeat_m/hx_up1_inj/c*of24.pkl | wc -l); n2=$(ls $P/hfeat_m/hx_up1_e1w/c*of24.pkl | wc -l)
[ "$n1" -eq 24 ] && [ "$n2" -eq 24 ] || { echo "CHAIN_FAILED: pkl set $n1 / window $n2 (24 ずつ)"; exit 1; }
echo "=== $(date '+%F %T') GPU DONE (set $n1・window $n2)"
if [ ! -s $P/feat_r/hx.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/tab_r_hx.py > $L/tab_r_hx.log 2>&1 \
    || { tail -n 5 $L/tab_r_hx.log | cut -c1-900; echo "CHAIN_FAILED: tab_r_hx"; exit 1; }
fi
grep -a "\[p147 tab_r_hx\]" $L/tab_r_hx.log | cut -c1-600
echo "=== $(date '+%F %T') p147-inj DONE (表 data/processed/p147/feat_r/hx.parquet)"
