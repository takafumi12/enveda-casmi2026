#!/usr/bin/env bash
# PROP-065 (info): GLACIER の学習の前処理と fine-tune を小さい集合 (p065_probe.py make の 400 本) で 1 回通し、段ごとの時間を測る。
# 段: MAGMa (run_magma.py) → 部分式 (01_assign_subformulae.py) → 強度 (add_dag_intens.py) → train_contr_joint を公式 ckpt から
# ms-pred のスクリプトは無改変 (学習だけ p065_train_wrap.py で logger と時間の callback を足す)。
# 実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 bash scripts/p065_probe.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/.venv_fwd/bin/python
MSP=$ROOT/data/external/ms-pred
WORK=$ROOT/data/processed/p065/probe
DS=data/spec_datasets/enveda_mini
CKPT=$ROOT/data/external/ms-pred-ckpt/glacier/best.ckpt
NW=${CASMI_MAX_WORKERS:-8}
EPOCHS=${P65_EPOCHS:-2}
cd "$WORK"
: "${CUDA_VISIBLE_DEVICES:?GPU を明示する}"
t() { local s=$(date +%s.%N); "$@"; echo "[p065] $(basename "$2" 2>/dev/null || echo "$1") $(echo "$(date +%s.%N) - $s" | bc) s" | tee -a times.log; }
: > times.log

t $PY $MSP/src/ms_pred/magma/run_magma.py --spectra-dir $DS/spec_files.hdf5 --output-dir $DS/magma_outputs \
  --spec-labels $DS/labels.tsv --max-peaks 50 --ppm-diff 20 --workers $NW
t $PY $MSP/data_scripts/forms/01_assign_subformulae.py --data-dir $DS --labels-file $DS/labels.tsv --use-all \
  --output-dir-name no_subform.hdf5 --num-workers $NW
t $PY $MSP/data_scripts/dag/add_dag_intens.py --pred-dag-path $DS/magma_outputs/magma_tree.hdf5 \
  --true-dag-path $DS/subformulae/no_subform.hdf5 --out-dag-path $DS/magma_outputs/magma_tree_with_inten.hdf5 \
  --num-workers $NW --magma-output

# 公式 MSG の contrastive fine-tune の設定 (configs/glacier/joint_contr_finetune_msg.yaml) を 1 GPU・EPOCHS エポックで
mkdir -p results/contr
P65_TIMING=$WORK/timing_contr.json t $PY $ROOT/scripts/p065_train_wrap.py contr --gpu --seed 1 --num-workers 4 \
  --batch-size 16 --max-epochs $EPOCHS --min-epochs 1 --dataset-name enveda_mini --split-name split.tsv \
  --dataset-labels labels.tsv --magma-folder magma_outputs --learning-rate 0.00027 --lr-decay-rate 0.9 --weight-decay 0 \
  --grad-accumulate 1 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 \
  --num-decoys 5 --num-fixed-decoys 5 --all-decoy-nums 20 --embed-elem-group --add-hs --embed-adduct --embed-collision \
  --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 \
  --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 \
  --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 2000 \
  --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --binned-targs --inten-loss-fn cosine \
  --contr-loss-fn entropy --contr-weight 1 --contr-threshold 0.4 --num-bins 150000 \
  --pubchem-map-path $WORK/decoys_pool_v1.hdf5 --save-dir results/contr --train-checkpoint $CKPT
echo "[p065] probe done"
