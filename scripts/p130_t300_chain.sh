#!/usr/bin/env bash
# PROP-130 段 1: tims300 の δ の表 (rules_pre_v5)。済んだ段 (出力の有無) は飛ばす。
#   CASMI_OWNER=PROP-130 nohup scripts/notify_run.sh p130-t300 data/processed/p130/logs/t300.log -- bash scripts/p130_t300_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed; W=$D/p130/tims300; L=$D/p130/logs
mkdir -p $W $L
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
st() {   # 段 venv cores 出力 [GPU]
  local s=$1 v=$2 c=$3 out=$4 gpu=${5:-}
  [ -s $out ] && { echo "skip $s"; return 0; }
  local env=(CUDA_VISIBLE_DEVICES=)
  if [ -n "$gpu" ]; then G=$(pick) || { echo "CHAIN_FAILED: GPU $s"; return 1; }; env=(CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0); fi
  echo "=== $(date '+%F %T') $s ${env[*]}"
  env "${env[@]}" CASMI_MAX_WORKERS=$c scripts/run_limited.sh --cores $c $v/bin/python scripts/p130_t300.py --stage $s > $L/t300_$s.log 2>&1 \
    || { tail -n 8 $L/t300_$s.log; echo "CHAIN_FAILED: $s"; return 1; }
  tail -n 1 $L/t300_$s.log | cut -c1-600
}
echo "=== $(date '+%F %T') p130-t300 start"
st z .venv_gpu 4 $W/z.npz gpu || exit 1
st base .venv 8 $W/base.pkl || exit 1
st a .venv_fwd 24 $W/A/mm2a_2.parquet || exit 1
st cands .venv 4 $W/cands.parquet || exit 1
out=$W/lane/kroot/kaggle/working/p111_feats.pkl
if [ -s $out ]; then echo "skip nb"; else
  rm -rf $W/lane
  G=$(pick) || { echo "CHAIN_FAILED: GPU nb"; exit 1; }
  echo "=== $(date '+%F %T') nb GPU $G"
  P128_MODE=set P128_CANDS=$W/cands.parquet CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python \
    scripts/p103_s3_nbrun.py --nb $D/p128/nb/p128_e1.ipynb --comp $D/p110/panels/mm2a_tims300 --work $W/lane --stop-after '# [p111 書き出し]' > $L/t300_nb.log 2>&1 \
    || { tail -n 8 $L/t300_nb.log; echo "CHAIN_FAILED: nb"; exit 1; }
  [ -s $out ] || { echo "CHAIN_FAILED: nb の p111_feats.pkl が無い"; exit 1; }
  grep -a "\[p111\] feats" $L/t300_nb.log | tail -n 1 | cut -c1-300
fi
st table .venv 8 $D/p130/feat/tims300.parquet || exit 1
echo "=== $(date '+%F %T') p130-t300 done"
