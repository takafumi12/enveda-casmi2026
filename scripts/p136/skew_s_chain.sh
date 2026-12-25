#!/usr/bin/env bash
# PROP-136 段 3 S3-5 (24 人目): 測る版と提出用の特徴のずれの検査 (論点 11) の表。δ の C の候補に提出用の R_s の e1 の列を注入
# (hinj_m.py --ident s --mode set、NB と同じ隠しなし、.venv_fwd・PYTHONHASHSEED=0 = S3-3 の R_m の注入と同じ) → delta_tab_r.py --side s
# lane は問いの spectrum が train に無い 4 つ (mm2a_0〜2・mb32)。出力 data/processed/p136/skew_s/ (C の学習の器は読まない)、evidence p136-s3/table_rs.json
#   python3 scripts/attention.py claim p136-skew --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-skew data/processed/p136/logs/skew.log -- bash scripts/p136/skew_s_chain.sh &
set -uo pipefail
VENV=.venv_fwd
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p136; L=$P/logs/skew
mkdir -p $L
SETS="mm2a_0 mm2a_1 mm2a_2 mb32"
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 out=$P/skew_s/hfeat/${1}_inj_s/c0of1.pkl
  [ -s $out ] && { echo "skip $s"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $s"; return 1; }
  echo "=== $(date '+%F %T') $s GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 PYTHONHASHSEED=0 P136_NUMBA_CACHE=$P/numba_cache_hinj_m_venv_fwd scripts/run_limited.sh --cores 6 $VENV/bin/python \
      scripts/p136/hinj_m.py --stage run --set $s --chunk 0/1 --mode set --ident s > $L/inj_$s.log 2>&1 \
    || { tail -n 5 $L/inj_$s.log | cut -c1-600; echo "CHAIN_FAILED: $s"; return 1; }
  [ -s $out ] || { echo "CHAIN_FAILED: $s の pkl が無い"; return 1; }
}
echo "=== $(date '+%F %T') p136-skew start"
pids=()
for s in $SETS; do gjob $s & pids+=($!); sleep 45; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED: 注入"; exit 1; }
for s in $SETS; do
  [ -f $P/skew_s/feat/$s.parquet ] && continue
  PYTHONPATH=$PWD/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p136/delta_tab_r.py --side s --lanes $s > $L/tab_$s.log 2>&1 \
    || { tail -n 5 $L/tab_$s.log | cut -c1-800; echo "CHAIN_FAILED: 表 $s"; exit 1; }
done
echo "p136-skew DONE (注入 4、表 4) $(date '+%F %T')"
