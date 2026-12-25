#!/usr/bin/env bash
# PROP-096 段 2 (c): class 1 の模擬を最終の水準で。jnp_c1 の comp (scripts/p093_diag.py --stage comp: query = np-examples、
# library = train から np-examples の行を除く) で提出 NB を手元で通す (scripts/p096_nbrun.py)。
#   arm none: 本線 casmi26-p097-src をそのまま。engine 1 (cell 17) の出力を capture
#   arm Q   : casmi26-p096-src (PubChem の枠 = AB + Q、τ′)。cell 17 は none の capture を inject (PubChem の枠に依らない)
#   nohup scripts/notify_run.sh p096-c1-<arm> data/processed/p096/logs/c1_<arm>.log -- scripts/p096_c1_chain.sh <arm> &
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=$1
COMP=data/processed/p093/diag/jnp_c1/comp
W=data/processed/p096/c1
H17='# all molecules -> base lists'
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
echo "=== $(date '+%F %T') c1 $ARM (GPU $G)"
if [ "$ARM" = none ]; then
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb --comp $COMP --work $W/none --capture "$H17"
elif [ "$ARM" = none_inj ]; then
  # inject の identity (hidden の分岐): 本線 p097 を cell 17 だけ none の capture から戻して通す → none と 250/250 で一致するはず
  PK=$(ls $W/none/capture/cell*.pkl)
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb --comp $COMP --work $W/none_inj --inject "$H17=$PK" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from $W/none/run.json
else
  PK=$(ls $W/none/capture/cell*.pkl)
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb data/processed/kaggle_push/casmi26-p096-src/casmi26-p096.ipynb --comp $COMP --work $W/$ARM \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --inject "$H17=$PK" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from $W/none/run.json
fi
echo "=== $(date '+%F %T') DONE"
# arm Q の後に採点まで続ける: scripts/p096_c1_chain.sh Q && scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_c1_score.py
