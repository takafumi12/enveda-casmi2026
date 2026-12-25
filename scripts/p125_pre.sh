#!/usr/bin/env bash
# PROP-125 段 2 の事前の確かめ (実装レビューの前、値は見ない): fault (S5 の発火) と visible (12 分子、全セルが通るか) を data/processed/p125/pre/ に。
# 本番の smoke (scripts/p125_smoke_chain.sh) とは別の場所 (NB が実装レビューで変わっても古い run が使い回されない)
#   CASMI_OWNER=PROP-125 nohup scripts/notify_run.sh p125-pre data/processed/p125/logs/pre.log -- bash scripts/p125_pre.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p125; P=$D/pre; mkdir -p $P $D/logs
NB=$(realpath data)/processed/kaggle_push/casmi26-p125b-src/casmi26-p125b.ipynb
G=$(scripts/gpu_pick.sh) || { echo "GPU が空かない"; exit 3; }
echo "=== $(date '+%F %T') fault (GPU $G, NB $(sha256sum $NB | cut -c1-12))"
rm -rf $P/fault $P/visible
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p125_nbrun.py --fault --stop-after '# [PROP-125] C の Dataset と腕' \
  --nb $NB --comp $(realpath data)/raw --work $P/fault > $D/logs/pre_fault.log 2>&1 || true
python3 -c "import json;d=json.load(open('$P/fault/run.json'));print('fault ok', d['ok'], (d.get('error') or '')[:300])"
echo "=== $(date '+%F %T') visible"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p125_nbrun.py --capture '# [PROP-033 置換 A+p4' \
  --nb $NB --comp $(realpath data)/raw --work $P/visible > $D/logs/pre_visible.log 2>&1 || true
python3 -c "import json;d=json.load(open('$P/visible/run.json'));print('visible ok', d['ok'], (d.get('error') or '')[:500], round(d.get('secs',0)))"
grep -h '^\[p125\]' $D/logs/pre_visible.log | cut -c1-600
echo "=== $(date '+%F %T') p125-pre DONE"
