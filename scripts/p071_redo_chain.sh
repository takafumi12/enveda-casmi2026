#!/usr/bin/env bash
# PROP-071 gate 0 のやり直し (e180_rest1172 だけ): BASE の文字列の選び方を本線の系譜にそろえた (align_base) 後の 候補 → GL/ICE → 再生 → 全 panel の採点
# 前の出力 (identity 不一致 2/782) は data/processed/p071/g0/e180_rest1172/ に残し、やり直しは g0_v2/ に書く (p071_replay.REDO)
#   nohup scripts/notify_run.sh p071-redo data/processed/p071/logs/redo_chain.log -- bash scripts/p071_redo_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
p=e180_rest1172
CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage cands --panel $p
CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p071_replay.py --stage gpu --panel $p
CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p071_replay.py --stage replay --panel $p
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_replay.py --stage score
scripts/run_limited.sh --cores 1 .venv/bin/python experiments/evidence/p071-gate0/lines.py
echo "REDO DONE"
