#!/usr/bin/env bash
# PROP-133 段 0: 問いの単位の選び直し (司令の判断 11-09 (ii)) の継ぎ足し。前に y_resel.py diff が p133/hx2/panel_add を作っておく。
#   足す問いの Q_up1 の z (GPU 数分) → 足す問いの p117_feat (CPU、--tag add) → 旧の chain (p133-hxcpu) の終端を待つ →
#   y_resel.py merge (旧を */v1 に退かし keep + 足す問いを旧の置き場へ、照らしの問いの bit 一致) → 下流 (hxcpu_chain.sh を待ちなしで) を作り直す。
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-resel data/processed/p133/logs/resel_chain.log -- bash scripts/p133/resel_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; P=$D/p133; L=$P/logs
echo "=== $(date '+%F %T') p133-resel start"
[ -s $P/hx2/panel_add/meta.parquet ] || { echo "CHAIN_FAILED: panel_add が無い (y_resel.py diff を先に)"; exit 1; }
if [ ! -s $P/qz/hx_add_up1.npz ]; then
  G=$(scripts/gpu_pick.sh) || { echo "CHAIN_FAILED: 空きの GPU が無い"; exit 1; }
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p134/qz_up1.py --sets hx_add \
    --out $P/qz --ev experiments/evidence/p133-s0/resel > $L/qz_hx_add.log 2>&1 \
    || { tail -n 5 $L/qz_hx_add.log | cut -c1-600; echo "CHAIN_FAILED: qz hx_add"; exit 1; }
fi
tail -n 2 $L/qz_hx_add.log | cut -c1-600
if [ ! -s $P/feat117/hx_add.parquet ]; then
  P117_HX_PANEL=p133/hx2/panel_add P117_HX_QZ=hx_add_up1.npz P116_WORK=$D/p134/libwork CASMI_MAX_WORKERS=24 \
    scripts/run_limited.sh --cores 24 .venv_fwd/bin/python scripts/p117_feat.py --up1 --lanes hx --tag add --out $P/feat117 > $L/feat117_hx_add.log 2>&1 \
    || { tail -n 5 $L/feat117_hx_add.log | cut -c1-600; echo "CHAIN_FAILED: p117_feat hx add"; exit 1; }
fi
grep -a "done" $L/feat117_hx_add.log | tail -n 2 | cut -c1-600
echo "=== $(date '+%F %T') add feat ok、旧の chain p133-hxcpu を待つ"
if [ "${P133_SKIP_HXWAIT:-}" != 1 ]; then   # 旧の chain が終わっていれば 1 (11-09: 旧の chain は glice plan の import で落ち、a_out・smi までは作った)
W=$(bash scripts/wait_tag.sh p133-hxcpu --deadline-min 480); echo "$W"
case "$W" in DONE*) ;; *) echo "CHAIN_FAILED: p133-hxcpu が DONE でない"; exit 1 ;; esac
ids=$(echo "$W" | sed -n 's/.*attention.py ack //p'); [ -n "$ids" ] && python3 scripts/attention.py ack $ids
fi
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p133/y_resel.py merge > $L/resel_merge.log 2>&1 \
  || { tail -n 8 $L/resel_merge.log | cut -c1-1500; echo "CHAIN_FAILED: merge"; exit 1; }
tail -n 1 $L/resel_merge.log | cut -c1-2500
echo "=== $(date '+%F %T') merge ok、下流を作り直す"
mkdir -p $L/v1 && cp $L/hprime_hx.log $L/smi_hx.log $L/glice_plan_hx.log $L/v1/ 2>/dev/null
bash scripts/p133/hxdown.sh || { echo "CHAIN_FAILED: 下流"; exit 1; }
echo "=== $(date '+%F %T') p133-resel DONE"
