#!/usr/bin/env bash
# PROP-122 段 1a〜1b (h_c1′ の残りの経路と C の特徴): GL/ICE の足し (GPU) → frag → p120_feat の h_c1 (p122/featc/h_c1)。
# smi (p120_smi --lanes h_c1、redirect つき) は済んでいる前提。読み書きの差し替えは scripts/p122_redirect.env (P120_REDIRECT)。
# usage: CASMI_OWNER=PROP-122 nohup scripts/notify_run.sh p122-hc1 data/processed/p122/logs/hc1.log -- bash scripts/p122_hc1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/p122_redirect.env
G=$(scripts/gpu_pick.sh)
echo "[chain] glice GPU $G $(date)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p122_glice.py
echo "[chain] frag $(date)"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p120_frag.py --lanes h_c1
echo "[chain] feat $(date)"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes h_c1
echo "p122 hc1 chain done $(date)"
