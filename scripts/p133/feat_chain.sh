#!/usr/bin/env bash
# PROP-133 段 1 (GPU): 試す問い (lane / set hx、data/processed/p133/hx/panel の 9,701 問い) の 150 列の表を up1 で作る。
#   GL/ICE (glice_reuse --stage run、need 744,713 候補・chunk は nch、GPU 3 本の worker が同じ順の job を先着で取り job ごとに gpu_pick)
#   → frag (p120_frag) → 共通 23 列 (p120_feat) → 候補の表 (delta_tab --stage cands) → e1 の注入 (hinj --set hx、24 chunk、GPU 3 本)
#   → 150 列の表 (delta_tab --stage table) → data/processed/p133/feat/hx.parquet。全部 scripts/p133/redirect.env で p133 へ。
# scripts/p134/glice_chain.sh・hinj_chain.sh の型 (lane は hx だけ)。済んだ段 (出力の有無) は飛ばす。θ_HX の e1 の窓と ③ の書き換えは別 (段 1 の後段)。
# K6 の見込み: GL/ICE ~3.8〜11 GPU h・hinj ~7.5〜12.6 GPU h (3 枚で壁時計 ~4〜8 h)。
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-feat data/processed/p133/logs/feat.log -- bash scripts/p133/feat_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/p133/redirect.env
D=$(realpath data)/processed; P=$D/p133; L=$P/logs/feat; CL=$L/claim
mkdir -p $L; rm -rf $CL; mkdir -p $CL/gl $CL/hj
echo "=== $(date '+%F %T') p133-feat start"
for f in $P/hx/panel/test.parquet $P/smi/hx.parquet $P/glice/hx/creuse/control.json $P/glice_need/hx.parquet $P/a_out/hx.parquet; do
  [ -s $f ] || { echo "CHAIN_FAILED: $f が無い (段 0 の hxdown.sh)"; exit 1; }
done
[ -s $P/mkey.pkl ] || cp $D/p134/mkey.pkl $P/mkey.pkl
pick() { for k in $(seq 1 360); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run3() {   # $1 = 名前、$2 = job の関数、残り = job の一覧 (1 要素 = 引数の文字列)
  local nm=$1 fn=$2; shift 2; local J=("$@")
  worker() { local i=0; for j in "${J[@]}"; do i=$((i + 1)); mkdir $CL/$nm/$i 2>/dev/null || continue; $fn $j || return 1; done; }
  echo "=== $(date '+%F %T') $nm GPU start (${#J[@]} jobs)"
  worker > $L/${nm}_wA.log 2>&1 & local pa=$!; sleep 60
  worker > $L/${nm}_wB.log 2>&1 & local pb=$!; sleep 60
  worker > $L/${nm}_wC.log 2>&1 & local pc=$!
  wait $pa; local ra=$?; wait $pb; local rb=$?; wait $pc; local rc=$?
  cat $L/${nm}_wA.log $L/${nm}_wB.log $L/${nm}_wC.log
  [ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ] || { echo "CHAIN_FAILED: $nm worker A $ra / B $rb / C $rc"; return 1; }
  echo "=== $(date '+%F %T') $nm GPU done"
}
# ---- GPU: GL/ICE
gljob() {
  local k=$1 tag=gl_hx_c$1; local done_=$P/glice/hx/c$(printf %02d $1)/control.json
  [ -s $done_ ] && { echo "skip $tag"; return 0; }
  local G; G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage run --lane hx --chunk $k > $L/glice_$tag.log 2>&1 \
    || { tail -n 5 $L/glice_$tag.log | cut -c1-400; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $done_ ] || { tail -n 5 $L/glice_$tag.log; echo "CHAIN_FAILED: $tag の control.json が無い"; return 1; }
  grep -a '"chunk"' $L/glice_$tag.log | tail -n 1 | cut -c1-500
}
n=$(.venv_fwd/bin/python scripts/p134/glice_reuse.py --stage nch --lane hx) || { echo "CHAIN_FAILED: nch hx"; exit 1; }
run3 gl gljob $(seq 0 $((n - 1))) || exit 1
# ---- CPU: frag → 共通 23 列 → 候補の表
if [ ! -s $P/frag/hx.json ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes hx > $L/frag.log 2>&1 \
    || { tail -n 5 $L/frag.log | cut -c1-400; echo "CHAIN_FAILED: frag"; exit 1; }
fi
grep -a "\[p120 frag\]" $L/frag.log | tail -n 1 | cut -c1-300
if [ ! -s $P/feat120/hx.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes hx > $L/feat120.log 2>&1 \
    || { tail -n 5 $L/feat120.log | cut -c1-400; echo "CHAIN_FAILED: feat120"; exit 1; }
fi
tail -n 1 $L/feat120.log | cut -c1-400
if [ ! -s $P/cands/hx.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/delta_tab.py --stage cands --lanes hx > $L/cands.log 2>&1 \
    || { tail -n 5 $L/cands.log | cut -c1-600; echo "CHAIN_FAILED: cands"; exit 1; }
fi
grep -a "\[p134 tab\]" $L/cands.log | cut -c1-600
# ---- GPU: e1 の注入 (set hx、24 chunk = 1 job ≤ ~45 分)
NH=24
hjob() {
  local k=$1 tag=hx_c$1of$NH; local out=$P/hfeat/hx_up1/c$1of$NH.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  local G; G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --set hx --chunk $k/$NH > $L/hinj_$tag.log 2>&1 \
    || { tail -n 5 $L/hinj_$tag.log | cut -c1-600; echo "CHAIN_FAILED: $tag"; return 1; }
  [ -s $out ] || { tail -n 5 $L/hinj_$tag.log; echo "CHAIN_FAILED: $tag の pkl が無い"; return 1; }
  grep -a "\[p134 hinj\] DONE" $L/hinj_$tag.log | tail -n 1 | cut -c1-600
}
run3 hj hjob $(seq 0 $((NH - 1))) || exit 1
# ---- CPU: 150 列の表
if [ ! -s $P/feat/hx.parquet ]; then
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/delta_tab.py --stage table --lanes hx > $L/table.log 2>&1 \
    || { tail -n 5 $L/table.log | cut -c1-600; echo "CHAIN_FAILED: table"; exit 1; }
fi
grep -a "\[p134 tab\]" $L/table.log | cut -c1-600
echo "=== $(date '+%F %T') p133-feat DONE"
