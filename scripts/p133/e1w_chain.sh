#!/usr/bin/env bash
# PROP-133 段 1 の後段 (tag p133-e1w): 段 1 の chain p133-feat の終端を待つ → θ_HX の e1 の窓 (~1,000 問い) → ③ の書き換え。
#   (1) scripts/p133/e1w_hx.py --stage pick (θ_HX の問いを引く、p133/e1w/cands/hx.parquet)
#   (2) smoke: hinj --mode identity --set hx --limit 5 --tag smk (GPU 1 枚) → e1w_hx.py --stage score --wtag smk (配線を先に確かめる)
#   (3) hinj --mode identity --set hx を 6 chunk (GPU 3 本の worker、1 job ~25 分、計 ~2.5 GPU h) → e1w_hx.py --stage score
#   (4) scripts/p133/r3_ppm.py (③、CPU) → p133/feat/hx_r3.parquet
# p133-feat の DONE は chain が ack する (この chain の終端が担当 runner に届く)。済んだ段 (出力の有無) は飛ばす。
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-e1w data/processed/p133/logs/e1w.log -- bash scripts/p133/e1w_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p133; L=$P/logs/e1w; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL
echo "=== $(date '+%F %T') p133-e1w start (p133-feat を待つ)"
if [ ! -s $P/feat/hx.parquet ]; then
  W=$(bash scripts/wait_tag.sh p133-feat --deadline-min 1800); echo "$W"
  case "$W" in DONE*) ;; *) echo "CHAIN_FAILED: p133-feat が DONE でない"; exit 1 ;; esac
  ids=$(echo "$W" | sed -n 's/.*attention.py ack //p'); [ -n "$ids" ] && python3 scripts/attention.py ack $ids
fi
[ -s $P/feat/hx.parquet ] || { echo "CHAIN_FAILED: p133/feat/hx.parquet が無い"; exit 1; }
tail -n 3 $D/p133/logs/feat.log | cut -c1-300
source scripts/p133/redirect.env
export P134H_DIR=p133/e1w
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
# ---- (1) 問いを引く
if [ ! -s $P/e1w/cands/hx.parquet ]; then
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/e1w_hx.py --stage pick > $L/pick.log 2>&1 \
    || { tail -n 5 $L/pick.log | cut -c1-600; echo "CHAIN_FAILED: pick"; exit 1; }
fi
tail -n 1 $L/pick.log | cut -c1-200; grep -a '"picked"' experiments/evidence/p133-s1/e1w_pick.json
# ---- (2) smoke
if [ ! -s $P/e1w/hfeat/hx_up1_e1w_smk/c0of1.pkl ]; then
  G=$(pick) || { echo "CHAIN_FAILED: GPU smoke"; exit 1; }
  echo "=== $(date '+%F %T') smoke hinj identity GPU $G"
  P128_MODE=identity CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --mode identity --set hx --chunk 0/1 --limit 5 --tag smk > $L/hinj_smk.log 2>&1 \
    || { tail -n 5 $L/hinj_smk.log | cut -c1-600; echo "CHAIN_FAILED: smoke hinj"; exit 1; }
fi
grep -a "\[p134 hinj\] DONE" $L/hinj_smk.log | tail -n 1 | cut -c1-600
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/e1w_hx.py --stage score --wtag smk > $L/score_smk.log 2>&1 \
  || { tail -n 8 $L/score_smk.log | cut -c1-600; echo "CHAIN_FAILED: smoke score"; exit 1; }
tail -n 1 $L/score_smk.log | cut -c1-800
# ---- (3) 本走: 6 chunk
NC=6
hjob() {
  local k=$1 tag=e1w_hx_c$1of$NC; local out=$P/e1w/hfeat/hx_up1_e1w/c$1of$NC.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  local G; G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=identity CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --mode identity --set hx --chunk $k/$NC > $L/hinj_$tag.log 2>&1 \
    || { tail -n 5 $L/hinj_$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $out ] || { tail -n 5 $L/hinj_$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
  grep -a "\[p134 hinj\] DONE" $L/hinj_$tag.log | tail -n 1 | cut -c1-400
}
J=($(seq 0 $((NC - 1))))
worker() { local i=0; for j in "${J[@]}"; do i=$((i + 1)); mkdir $CL/$i 2>/dev/null || continue; hjob $j || return 1; done; }
echo "=== $(date '+%F %T') GPU start (${#J[@]} jobs)"
worker > $L/wA.log 2>&1 & pa=$!; sleep 60
worker > $L/wB.log 2>&1 & pb=$!; sleep 60
worker > $L/wC.log 2>&1 & pc=$!
wait $pa; ra=$?; wait $pb; rb=$?; wait $pc; rc=$?
cat $L/wA.log $L/wB.log $L/wC.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb / C $rc"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
if [ ! -s $P/e1_up1/hx_w.parquet ]; then
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/e1w_hx.py --stage score > $L/score.log 2>&1 \
    || { tail -n 8 $L/score.log | cut -c1-600; echo "CHAIN_FAILED: score"; exit 1; }
fi
tail -n 1 $L/score.log | cut -c1-800
# ---- (4) ③
if [ ! -s $P/feat/hx_r3.parquet ]; then
  scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p133/r3_ppm.py > $L/r3.log 2>&1 \
    || { tail -n 8 $L/r3.log | cut -c1-600; echo "CHAIN_FAILED: r3"; exit 1; }
fi
tail -n 1 $L/r3.log | cut -c1-1500
echo "=== $(date '+%F %T') p133-e1w DONE"
