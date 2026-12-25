#!/usr/bin/env bash
# PROP-143 段 2 skew (M3): δ の C の候補に R_s の engine 1 を回し、族 22 列を Q (up1・qfull) の z で作り直す (scripts/p136/hinj_m.py --fzq、
# 式 = scripts/p143/fzq_src.py = NB の上書きの式)。.venv_fwd (NB と同じ torch)・PYTHONHASHSEED=0・隠しなし (= p136 の skew_s_chain.sh と同じ条件)。
# lane は問いの spectrum が train に無い 4 つ。→ scripts/p143/skew.py (CPU) で evidence p143-skew/skew.json
#   python3 scripts/attention.py claim p143-skew --owner PROP-143
#   CASMI_OWNER=PROP-143 nohup scripts/notify_run.sh p143-skew data/processed/p143/logs/skew/chain.log -- bash scripts/p143/skew_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p136; L=$D/p143/logs/skew
mkdir -p $L
SETS="mm2a_0 mm2a_1 mm2a_2 mb32"
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 out=$P/skew_s/hfeat/${1}_inj_s_fzq/c0of1.pkl
  [ -s $out ] && { echo "skip $s"; return 0; }
  G=$(pick) || { echo "SKEW_CHAIN_FAILED: GPU $s"; return 1; }
  echo "=== $(date '+%F %T') $s GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 PYTHONHASHSEED=0 P136_NUMBA_CACHE=$P/numba_cache_hinj_m_venv_fwd scripts/run_limited.sh --cores 4 .venv_fwd/bin/python \
      scripts/p136/hinj_m.py --stage run --set $s --chunk 0/1 --mode set --ident s --fzq --tag fzq > $L/inj_$s.log 2>&1 \
    || { tail -n 5 $L/inj_$s.log | cut -c1-600; echo "SKEW_CHAIN_FAILED: $s"; return 1; }
  [ -s $out ] || { echo "SKEW_CHAIN_FAILED: $s の pkl が無い"; return 1; }
}
echo "=== $(date '+%F %T') p143-skew start"
pids=()
for s in $SETS; do gjob $s & pids+=($!); sleep 45; done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "SKEW_CHAIN_FAILED: 注入"; exit 1; }
P136XR_VAR=R-fz P136XR_REG=1 P143_TAG=final PYTHONHASHSEED=0 PYTHONPATH=$PWD/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p143/skew.py > $L/skew.log 2>&1 \
  || { tail -n 8 $L/skew.log | cut -c1-800; echo "SKEW_CHAIN_FAILED: skew.py"; exit 1; }
tail -n 1 $L/skew.log | cut -c1-1500
echo "SKEW_CHAIN_DONE $(date '+%F %T')"
