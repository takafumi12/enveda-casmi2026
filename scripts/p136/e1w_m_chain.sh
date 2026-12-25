#!/usr/bin/env bash
# PROP-136 段 3 S3-1: R_m の engine 1 自身の窓 (scripts/p136/hinj_m.py --stage run、p134/e1w_chain.sh の GPU の段の型)。
# GPU 3 本の worker が同じ順の job を先着で取る。済んだ chunk (出力の pkl の有無) は飛ばす。
#   守り 6 lane と EV1 を先に、H を後に、最後に bank を B_m に替えた版 (EV1・MM2-A、p136-repro (2) の a_ctl)
# 先に jobs (scripts/p136/hinj_m.py --stage jobs --set <S>、.venv_fwd) が data/processed/p136/hfeat_m/jobs/ に要る。
#   python3 scripts/attention.py claim p136-e1wm --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-e1wm data/processed/p136/logs/e1wm.log -- bash scripts/p136/e1w_m_chain.sh &
# 点を当てる段 (ranker_m・塊の OOF → δ の表の行) は E1WM_POST=1 のときだけ最後に回す
# 11-12 (20 人目、p136-s3-ident-venv): 窓は NB・p134 の O と同じ .venv_fwd (rdkit 2025.03.6・torch 2.6) で作る。
#   .venv_p136 (torch 2.14) では FP の model の出力が違い、C の e1 の 32 列が NB とずれた。前の窓は data/processed/p136/hfeat_m/venv_p136/
#   既定 = E1WM_VENV=.venv_fwd・E1WM_MAIN_ONLY=1 (bank を B_m に替えた版は記述なので作らない)・E1WM_POST=1
#   python3 scripts/attention.py claim p136-e1wf --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-e1wf data/processed/p136/logs/e1wf.log -- bash scripts/p136/e1w_m_chain.sh &
set -uo pipefail
VENV=${E1WM_VENV:-.venv_fwd}; MAIN_ONLY=${E1WM_MAIN_ONLY:-1}; POST=${E1WM_POST:-1}
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p136; L=$P/logs/e1wm; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p136-e1wm start (venv $VENV、main_only $MAIN_ONLY、post $POST)"
for s in h ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do
  test -s $P/hfeat_m/jobs/$s.pkl || { echo "CHAIN_FAILED: jobs $s が無い"; exit 1; }
done
# 1 job ≤ ~45 分 (smoke: EV1 6 問いで 1〜3 秒/問い、最初の 1 問いは numba の compile で 20 秒)
JOBS=()
for s in mm2a_0 mm2a_1 mm2a_2 mb32 e180_400; do JOBS+=("$s 0 1 a"); done
for k in 0 1; do JOBS+=("e180_rest1172 $k 2 a"); done
for k in 0 1 2; do JOBS+=("ev1 $k 3 a"); done
for k in 0 1 2 3; do JOBS+=("h $k 4 a"); done
if [ "$MAIN_ONLY" != 1 ]; then
  for k in 0 1 2; do JOBS+=("ev1 $k 3 b"); done
  for s in mm2a_0 mm2a_1 mm2a_2; do JOBS+=("$s 0 1 b"); done
fi
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 k=$2 n=$3 b=$4; local sub=$([ $b = b ] && echo _bkb || echo '')
  local tag=e1wm_${s}${sub}_c${k}of${n}; local out=$P/hfeat_m/${s}_up1_e1w${sub}/c${k}of${n}.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P136_NUMBA_CACHE=$P/numba_cache_hinj_m_${VENV#.} scripts/run_limited.sh --cores 6 $VENV/bin/python scripts/p136/hinj_m.py \
      --stage run --set $s --chunk $k/$n --bank $b > $L/$tag.log 2>&1 \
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
n=$(ls $P/hfeat_m/*_up1_e1w*/c*of*.pkl | grep -v smoke | wc -l)
[ "$n" -eq "${#JOBS[@]}" ] || { echo "CHAIN_FAILED: pkl $n / ${#JOBS[@]}"; exit 1; }
echo "=== $(date '+%F %T') GPU DONE ($n pkl)"
if [ "$POST" = 1 ]; then
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136/e1_up1_m.py --stage wlanes > $L/wlanes.log 2>&1 \
    || { tail -n 5 $L/wlanes.log; echo "CHAIN_FAILED: wlanes"; exit 1; }
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p136/e1_up1_m.py --stage wh > $L/wh.log 2>&1 \
    || { tail -n 5 $L/wh.log; echo "CHAIN_FAILED: wh"; exit 1; }
  m=$(ls $P/e1_up1_m/*_w.parquet | wc -l)
  [ "$m" -eq 9 ] || { echo "CHAIN_FAILED: e1_up1_m の表 $m / 9"; exit 1; }
fi
echo "=== $(date '+%F %T') p136-e1wm DONE ($n pkl、post $POST)"
