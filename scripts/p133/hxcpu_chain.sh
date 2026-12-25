#!/usr/bin/env bash
# PROP-133 段 0〜1 の CPU の段 (lane hx): p117_feat の本走 (tag p133-feat117hx) の終端を待つ → A の頭の点 (v_hprime_hx、EV1 のビット一致の identity・
# kind ごとの被覆と EV1・H の層ごとの照らし) → SMILES の表 (p120_smi) → GL/ICE の使い回しの計画 (glice_reuse --stage plan)。GPU の手前で止まる。
# p133-feat117hx の DONE は chain が ack する (この chain の終端が担当 runner に届く)。
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-hxcpu data/processed/p133/logs/hxcpu.log -- bash scripts/p133/hxcpu_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p133; L=$P/logs
mkdir -p $L
echo "=== $(date '+%F %T') p133-hxcpu start (p133-feat117hx を待つ)"
W=$(bash scripts/wait_tag.sh p133-feat117hx --deadline-min 360); echo "$W"
case "$W" in DONE*) ;; *) echo "CHAIN_FAILED: p133-feat117hx が DONE でない"; exit 1 ;; esac
ids=$(echo "$W" | sed -n 's/.*attention.py ack //p'); [ -n "$ids" ] && python3 scripts/attention.py ack $ids
[ -s $P/feat117/hx.parquet ] && [ -s $P/feat117/hx.jsonl ] || { echo "CHAIN_FAILED: p133/feat117/hx の表が無い"; exit 1; }
grep -a "不成立\|候補 0 件\|done" $D/p133/logs/feat117_hx.log | tail -n 5 | cut -c1-600
# ---- A の頭 (T 組) の点
if [ ! -s $P/a_out/hx.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/v_hprime_hx.py > $L/hprime_hx.log 2>&1 \
    || { tail -n 8 $L/hprime_hx.log | cut -c1-600; echo "CHAIN_FAILED: v_hprime_hx"; exit 1; }
fi
grep -a "identity\|hx \|by_kind\|ref " $L/hprime_hx.log | cut -c1-1500
echo "=== $(date '+%F %T') a_out ok"
source scripts/p133/redirect.env
[ -s $P/mkey.pkl ] || cp $D/p134/mkey.pkl $P/mkey.pkl
if [ ! -s $P/smi/hx.parquet ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_smi.py --lanes hx > $L/smi_hx.log 2>&1 \
    || { tail -n 5 $L/smi_hx.log | cut -c1-600; echo "CHAIN_FAILED: smi"; exit 1; }
fi
grep -a "\[p120 smi\]" $L/smi_hx.log | cut -c1-400
if [ ! -s $P/glice/hx/creuse/control.json ]; then
  scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p134/glice_reuse.py --stage plan --lanes hx > $L/glice_plan_hx.log 2>&1 \
    || { tail -n 5 $L/glice_plan_hx.log | cut -c1-600; echo "CHAIN_FAILED: glice plan"; exit 1; }
fi
grep -a "\[p134 glice" $L/glice_plan_hx.log | cut -c1-800
echo "=== $(date '+%F %T') p133-hxcpu DONE (GPU の手前、GL/ICE の chunk 数 = $(.venv_fwd/bin/python scripts/p134/glice_reuse.py --stage nch --lane hx))"
