#!/usr/bin/env bash
# PROP-076: PubChem 経路の段の中間の記録 (E180 の 2 panel。logits は GPU 1 枚 = 保存物と同じ、段 1/段 2 は CPU 16 コア)。MB116 は正解が全部 pool の中で PubChem の list から構造上除かれるので回さない
# 起動: nohup scripts/notify_run.sh p076-pcdiag data/processed/p076/logs/pcdiag_chain.log -- bash scripts/p076_pcdiag_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p data/processed/p076/pcdiag_v3 data/processed/p076/logs
for p in e180_400 e180_rest1172; do
  if [ -s "data/processed/p076/pcdiag_v3/$p.json" ]; then echo "[p076-pcdiag] $p は既にある → 飛ばす"; continue; fi
  echo "[p076-pcdiag] $(date +%T) $p start"
  CUDA_VISIBLE_DEVICES=${P076_GPU:-1} CASMI_MEM_GB=0 CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p076_pcdiag.py --panel "$p" > "data/processed/p076/logs/pcdiag_$p.log" 2>&1
  tail -n 1 "data/processed/p076/logs/pcdiag_$p.log"
done
test -s data/processed/p076/pcdiag_v3/e180_400.json && test -s data/processed/p076/pcdiag_v3/e180_rest1172.json
echo "[p076-pcdiag] DONE"
