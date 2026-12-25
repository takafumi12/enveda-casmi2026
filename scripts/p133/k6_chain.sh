#!/usr/bin/env bash
# PROP-133 段 0 の GPU の短い試し (K6・K1 の hinj の分・GL/ICE の代わりの照らし)。入力は scripts/p133/z_k6_prep.py。
#   GPU 甲: GL/ICE の lane k6ev (EV1 の 6 分子、p134/glice/ev1/c01 と照らす) → lane k6hx (試す問い 20、秒を測る)
#   GPU 乙: hinj --set h --chunk 0/6 --limit 5 --tag k1 (p134/hfeat/h_up1/c0of6 と照らす) → hinj --set hx --tag k6 (試す問い 20、秒を測る)
#   → scripts/p133/z_k6_check.py (照らしと秒、evidence p133-s0/k6/check.json)
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-k6 data/processed/p133/logs/k6.log -- bash scripts/p133/k6_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/p133/redirect.env
export P120G_HTE_EXTRA="hx=p133/hx/panel/test.parquet,k6hx=p133/hx/panel/test.parquet,k6ev=p134/panels/ev1/test.parquet"
D=$(realpath data)/processed; P=$D/p133; L=$P/logs/k6
mkdir -p $L
echo "=== $(date '+%F %T') p133-k6 start"
for f in $P/glice_need/k6hx.parquet $P/glice_need/k6ev.parquet $P/k6/cands/hx.parquet $P/k6/cands/h.parquet; do
  [ -s $f ] || { echo "CHAIN_FAILED: $f が無い (z_k6_prep.py)"; exit 1; }
done
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
gl() {
  local G; G=$(pick) || { echo "CHAIN_FAILED: GPU gl"; return 1; }
  for s in k6ev k6hx; do
    [ -s $P/glice/$s/c00/control.json ] && { echo "skip gl $s"; continue; }
    echo "=== $(date '+%F %T') gl $s GPU $G"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage run --lane $s --chunk 0 > $L/gl_$s.log 2>&1 \
      || { tail -n 5 $L/gl_$s.log | cut -c1-600; echo "CHAIN_FAILED: gl $s"; return 1; }
    grep -a '"chunk"' $L/gl_$s.log | tail -n 1 | cut -c1-600
  done
}
hj() {
  local G; G=$(pick) || { echo "CHAIN_FAILED: GPU hinj"; return 1; }
  if [ ! -s $P/k6/hfeat/h_up1_k1/c0of6.pkl ]; then
    echo "=== $(date '+%F %T') hinj h k1 GPU $G"
    P134H_DIR=p133/k6 P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --set h --chunk 0/6 --limit 5 --tag k1 > $L/hinj_h_k1.log 2>&1 \
      || { tail -n 5 $L/hinj_h_k1.log | cut -c1-600; echo "CHAIN_FAILED: hinj h k1"; return 1; }
  fi
  if [ ! -s $P/k6/hfeat/hx_up1_k6/c0of1.pkl ]; then
    echo "=== $(date '+%F %T') hinj hx k6 GPU $G"
    P134H_DIR=p133/k6 P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --set hx --chunk 0/1 --tag k6 > $L/hinj_hx_k6.log 2>&1 \
      || { tail -n 5 $L/hinj_hx_k6.log | cut -c1-600; echo "CHAIN_FAILED: hinj hx k6"; return 1; }
  fi
  grep -a "\[p134 hinj\] DONE" $L/hinj_h_k1.log $L/hinj_hx_k6.log | cut -c1-900
}
gl > $L/wgl.log 2>&1 & pa=$!
sleep 30
hj > $L/whj.log 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
cat $L/wgl.log $L/whj.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] || { echo "CHAIN_FAILED: gl $ra / hinj $rb"; exit 1; }
echo "=== $(date '+%F %T') GPU done"
scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p133/z_k6_check.py > $L/check.log 2>&1 \
  || { tail -n 20 $L/check.log | cut -c1-800; echo "CHAIN_FAILED: check"; exit 1; }
tail -n 30 $L/check.log | cut -c1-1500
echo "=== $(date '+%F %T') p133-k6 DONE"
