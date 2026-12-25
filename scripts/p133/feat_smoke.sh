#!/usr/bin/env bash
# PROP-133 段 1: feat_chain.sh の後段 (frag → feat120 → cands → hinj → 150 列の表) を K6 の 20 問いで通す smoke (GPU 1 枚 ~5 分 + CPU 数分)。
#   入力 = scripts/p133/z_smk_prep.py (p133/smk/、GL/ICE の点は K6 の p133/glice/k6hx/c00)。redirect を p133 → p133/smk に替える
#   (本走の p133/{frag,feat120,cands,hfeat,feat} には触らない)。照らし = scripts/p133/z_smk_check.py (K6 の hinj と (問い, key) で突き合わせ)。
#   GL/ICE の段は K6 で通した (glice_reuse --stage run --lane k6hx) ので、ここでは本走の nch (lane hx) を読むだけ。
#   bash scripts/p133/feat_smoke.sh > data/processed/p133/logs/smk.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/p133/redirect.env
D=$(realpath data)/processed; P=$D/p133; S=$P/smk; L=$P/logs/smk
mkdir -p $L
echo "=== $(date '+%F %T') p133 feat smoke start"
n=$(.venv_fwd/bin/python scripts/p134/glice_reuse.py --stage nch --lane hx) || { echo "CHAIN_FAILED: nch hx"; exit 1; }
echo "nch hx = $n"
[ -d $S ] || .venv/bin/python scripts/p133/z_smk_prep.py || { echo "CHAIN_FAILED: prep"; exit 1; }
export P120_REDIRECT="${P120_REDIRECT//=p133\//=p133/smk/}"
export P120_FEAT_EV=experiments/evidence/p133-s1/smoke/feat120 P134T_EV=experiments/evidence/p133-s1/smoke
export P134G_DIR=p133/smk P134T_DIR=p133/smk P134H_DIR=p133/smk
echo "P120_REDIRECT=$P120_REDIRECT"
if [ ! -s $S/frag/hx.json ]; then
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p120_frag.py --lanes hx > $L/frag.log 2>&1 \
    || { tail -n 5 $L/frag.log | cut -c1-400; echo "CHAIN_FAILED: frag"; exit 1; }
fi
tail -n 2 $L/frag.log | cut -c1-300
if [ ! -s $S/feat120/hx.parquet ]; then
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p120_feat.py --lanes hx > $L/feat120.log 2>&1 \
    || { tail -n 5 $L/feat120.log | cut -c1-400; echo "CHAIN_FAILED: feat120"; exit 1; }
fi
tail -n 1 $L/feat120.log | cut -c1-600
if [ ! -s $S/cands/hx.parquet ]; then
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/delta_tab.py --stage cands --lanes hx > $L/cands.log 2>&1 \
    || { tail -n 5 $L/cands.log | cut -c1-600; echo "CHAIN_FAILED: cands"; exit 1; }
fi
grep -a "\[p134 tab\]" $L/cands.log | cut -c1-600
if [ ! -s $S/hfeat/hx_up1/c0of1.pkl ]; then
  G=$(scripts/gpu_pick.sh) || { echo "CHAIN_FAILED: GPU"; exit 1; }
  echo "=== $(date '+%F %T') hinj GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p134/hinj.py --set hx --chunk 0/1 > $L/hinj.log 2>&1 \
    || { tail -n 5 $L/hinj.log | cut -c1-600; echo "CHAIN_FAILED: hinj"; exit 1; }
fi
grep -a "\[p134 hinj\] DONE" $L/hinj.log | tail -n 1 | cut -c1-600
if [ ! -s $S/feat/hx.parquet ]; then
  P134T_PROP=PROP-133 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/delta_tab.py --stage table --lanes hx > $L/table.log 2>&1 \
    || { tail -n 5 $L/table.log | cut -c1-600; echo "CHAIN_FAILED: table"; exit 1; }
fi
grep -a "\[p134 tab\]" $L/table.log | cut -c1-900
scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p133/z_smk_check.py > $L/check.log 2>&1 \
  || { tail -n 20 $L/check.log | cut -c1-800; echo "CHAIN_FAILED: check"; exit 1; }
tail -n 3 $L/check.log | cut -c1-2500
echo "=== $(date '+%F %T') p133 feat smoke DONE"
