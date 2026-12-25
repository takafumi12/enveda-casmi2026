#!/usr/bin/env bash
# PROP-130 段 1 の特徴 (GPU): J (c2) 3 set (j_alt・j_e180・j_np、集合に正解の分子) の GL/ICE (p120_glice、chunk ごと) と e1 の注入 (p130_h) →
# CPU の frag (p120_frag) → 共通 23 列 (p120_feat) → δ の表 (p130_s1 --stage table)。p128_feat_chain.sh の型:
#   2 本の worker が同じ順の job の一覧を先着で取り (claim の dir)、job ごとに gpu_pick で空きを取る (取れなければ 60 秒ごとに最大 6 時間待つ)。
#   済んだ job (出力の有無) は飛ばす。前提 (CPU、済み): p130_s1 --stage aout・p120_smi (redirect)・p130_s1 --stage cands
#   CASMI_OWNER=PROP-130 nohup scripts/notify_run.sh p130-feat data/processed/p130/logs/feat.log -- bash scripts/p130_feat_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/p130_redirect.env
D=$(realpath data)/processed; P=$D/p130; L=$P/logs; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
# ---- CPU の前段: SMILES の表 (p120_smi、redirect) → 注入の候補の表 (p130_s1 --stage cands)。a_out の絞り (--stage aout) は済みの前提
for s in j_alt j_e180 j_np; do [ -s $P/a_out/$s.parquet ] || { echo "CHAIN_FAILED: $s の a_out (p130_s1 --stage aout) が無い"; exit 1; }; done
if [ ! -s $P/smi/j_np.parquet ] || [ ! -s $P/smi/j_e180.parquet ] || [ ! -s $P/smi/j_alt.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_smi.py --lanes j_alt,j_e180,j_np > $L/smi.log 2>&1 \
    || { tail -n 5 $L/smi.log; echo "CHAIN_FAILED: smi"; exit 1; }
fi
grep -a "\[p120 smi\] j_" $L/smi.log | cut -c1-300
if [ ! -s $P/cands/j_np.parquet ]; then
  scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p130_s1.py --stage cands > $L/cands.log 2>&1 || { tail -n 5 $L/cands.log; echo "CHAIN_FAILED: cands"; exit 1; }
fi
cat $L/cands.log
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
ejob() {   # e1 の注入: set chunk(k/n)
  local s=$1 c=$2 tag=e1_${1}_${2/\//of}; local out=$P/hfeat/$1/c${2/\//of}.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  rm -rf $P/hfeat/$1/work_c${2/\//of}
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p130_h.py --set $s --chunk $c > $L/feat_$tag.log 2>&1 \
    || { tail -n 5 $L/feat_$tag.log; echo "CHAIN_FAILED: $tag"; return 1; }
  tail -n 1 $L/feat_$tag.log | cut -c1-400
}
gjob() {   # GL/ICE: set chunk の番号 k / chunk の数 n (P120G_SHARD=k/n → chunk c<k> だけ)
  local s=$1 k=$2 n=$3 tag=gl_${1}_c$2; local done_=$P/glice/$1/c$(printf %02d $2)/control.json
  [ -s $done_ ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P120G_SHARD=$k/$n CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p120_glice.py --lanes $s > $L/feat_$tag.log 2>&1 \
    || { tail -n 5 $L/feat_$tag.log; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $done_ ] || { tail -n 5 $L/feat_$tag.log; echo "CHAIN_FAILED: $tag の control.json が無い"; return 1; }
  grep -a "\[p120 glice\] {" $L/feat_$tag.log | tail -n 1 | cut -c1-300
}
nch() { .venv/bin/python -c "import pandas as pd,math;print(math.ceil(pd.read_parquet('$P/smi/$1.parquet',columns=['molecule_id']).molecule_id.nunique()/400))"; }
NA=$(nch j_alt); NE=$(nch j_e180); NN=$(nch j_np)
JOBS=("e j_e180 0/2" "g j_e180 0 $NE" "e j_e180 1/2" "g j_e180 1 $NE" "e j_alt 0/2" "g j_alt 0 $NA")
for k in $(seq 2 $((NE - 1))); do JOBS+=("g j_e180 $k $NE"); done
JOBS+=("e j_alt 1/2" "g j_alt 1 $NA")
for k in $(seq 2 $((NA - 1))); do JOBS+=("g j_alt $k $NA"); done
JOBS+=("e j_np 0/1")
for k in $(seq 0 $((NN - 1))); do JOBS+=("g j_np $k $NN"); done
worker() {
  local i=0
  for j in "${JOBS[@]}"; do
    i=$((i + 1))
    mkdir $CL/$i 2>/dev/null || continue     # 先着で取る
    set -- $j
    if [ $1 = e ]; then ejob $2 $3 || return 1; else gjob $2 $3 $4 || return 1; fi
  done
}
echo "=== $(date '+%F %T') p130-feat start (${#JOBS[@]} jobs、glice の chunk j_alt $NA・j_e180 $NE・j_np $NN)"
worker > $L/feat_wA.log 2>&1 & pa=$!
sleep 90
worker > $L/feat_wB.log 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
cat $L/feat_wA.log $L/feat_wB.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
# ---- CPU: frag → 共通 23 列 → δ の表
for s in j_alt j_e180 j_np; do
  if [ ! -s $P/frag/$s.json ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes $s > $L/frag_$s.log 2>&1 \
      || { tail -n 5 $L/frag_$s.log; echo "CHAIN_FAILED: frag $s"; exit 1; }
  fi
  grep -a "\[p120 frag\]" $L/frag_$s.log | tail -n 1 | cut -c1-300
  if [ ! -s $P/feat120/$s.parquet ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes $s > $L/feat120_$s.log 2>&1 \
      || { tail -n 5 $L/feat120_$s.log; echo "CHAIN_FAILED: feat120 $s"; exit 1; }
  fi
  tail -n 1 $L/feat120_$s.log | cut -c1-300
  if [ ! -s $P/feat/$s.parquet ]; then
    scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_s1.py --stage table --sets $s > $L/table_$s.log 2>&1 \
      || { tail -n 5 $L/table_$s.log; echo "CHAIN_FAILED: table $s"; exit 1; }
  fi
  tail -n 1 $L/table_$s.log | cut -c1-400
done
echo "=== $(date '+%F %T') p130-feat done"
