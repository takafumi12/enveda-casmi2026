#!/usr/bin/env bash
# PROP-134 段 2 (e): up1 の A の集合の SMILES (p120_smi) → GL/ICE の使い回しの計画 (glice_reuse --stage plan) → 足りない候補に GL/ICE (GPU、
# 3 本の worker が同じ順の job を先着で取り、job ごとに gpu_pick) → frag (p120_frag) → 共通 23 列 (p120_feat)。全部 scripts/p134/redirect.env で p134 へ。
# p130_feat_chain.sh の型。済んだ段 (出力の有無) は飛ばす。
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-glice data/processed/p134/logs/glice.log -- bash scripts/p134/glice_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/p134/redirect.env
D=$(realpath data)/processed; P=$D/p134; L=$P/logs; CL=$L/glice_claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
LANES=(h h_c1 ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172)
echo "=== $(date '+%F %T') p134-glice start"
[ -s $P/mkey.pkl ] || cp $D/p120/mkey.pkl $P/mkey.pkl
# ---- CPU: SMILES の表
miss=""; for s in "${LANES[@]}"; do [ -s $P/smi/$s.parquet ] || miss="$miss,$s"; done; miss=${miss#,}
if [ -n "$miss" ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_smi.py --lanes $miss > $L/smi.log 2>&1 \
    || { tail -n 5 $L/smi.log | cut -c1-400; echo "CHAIN_FAILED: smi"; exit 1; }
fi
grep -a "\[p120 smi\]" $L/smi.log | cut -c1-300
# ---- CPU: 使い回しの計画
miss=""; for s in "${LANES[@]}"; do [ -s $P/glice/$s/creuse/control.json ] || miss="$miss,$s"; done; miss=${miss#,}
if [ -n "$miss" ]; then
  scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage plan --lanes $miss > $L/glice_plan.log 2>&1 \
    || { tail -n 5 $L/glice_plan.log | cut -c1-400; echo "CHAIN_FAILED: plan"; exit 1; }
fi
grep -a "\[p134 glice" $L/glice_plan.log | cut -c1-400
echo "=== $(date '+%F %T') plan ok"
# ---- GPU
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gjob() {
  local s=$1 k=$2 tag=gl_${1}_c$2; local done_=$P/glice/$1/c$(printf %02d $2)/control.json
  [ -s $done_ ] && { echo "skip $tag"; return 0; }
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage run --lane $s --chunk $k > $L/glice_$tag.log 2>&1 \
    || { tail -n 5 $L/glice_$tag.log | cut -c1-400; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $done_ ] || { tail -n 5 $L/glice_$tag.log; echo "CHAIN_FAILED: $tag の control.json が無い"; return 1; }
  grep -a '"chunk"' $L/glice_$tag.log | tail -n 1 | cut -c1-500
}
JOBS=()
for s in "${LANES[@]}"; do
  n=$(.venv_fwd/bin/python scripts/p134/glice_reuse.py --stage nch --lane $s) || { echo "CHAIN_FAILED: nch $s"; exit 1; }
  for k in $(seq 0 $((n - 1))); do JOBS+=("$s $k"); done
done
worker() {
  local i=0
  for j in "${JOBS[@]}"; do
    i=$((i + 1))
    mkdir $CL/$i 2>/dev/null || continue
    gjob $j || return 1
  done
}
echo "=== $(date '+%F %T') GPU start (${#JOBS[@]} jobs: ${JOBS[*]})"
worker > $L/glice_wA.log 2>&1 & pa=$!
sleep 60
worker > $L/glice_wB.log 2>&1 & pb=$!
sleep 60
worker > $L/glice_wC.log 2>&1 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
cat $L/glice_wA.log $L/glice_wB.log $L/glice_wC.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb / C $rc"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
# ---- CPU: frag → 共通 23 列
for s in "${LANES[@]}"; do
  if [ ! -s $P/frag/$s.json ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes $s > $L/frag_$s.log 2>&1 \
      || { tail -n 5 $L/frag_$s.log | cut -c1-400; echo "CHAIN_FAILED: frag $s"; exit 1; }
  fi
  grep -a "\[p120 frag\]" $L/frag_$s.log | tail -n 1 | cut -c1-300
  if [ ! -s $P/feat120/$s.parquet ]; then
    CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes $s > $L/feat120_$s.log 2>&1 \
      || { tail -n 5 $L/feat120_$s.log | cut -c1-400; echo "CHAIN_FAILED: feat120 $s"; exit 1; }
  fi
  tail -n 1 $L/feat120_$s.log | cut -c1-400
done
echo "=== $(date '+%F %T') p134-glice DONE"
