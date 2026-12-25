#!/usr/bin/env bash
# PROP-067: 1 arm の fine-tune (公式 GLACIER ckpt から、train_contr_joint を p067_train_wrap.py 経由で)。
# 使い方: CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 bash scripts/p067_train.sh <arm: F25|F50|F25Na> <seed> <tag>
#   tag = 出力名 (例 F25_s1)。出力 data/processed/p067/work/results/<tag>/run2/version_*/best.ckpt (再開すると version が増える)、
#   途中の checkpoint results/<tag>/run2/steps/step.ckpt (あれば自動で再開)、記録 experiments/evidence/p067-train/<tag>.json
#   run2 = chain2 の失敗 (decoy 表の重水素化 glycine、2026-10-15) の後の走り直し。decoy 表は p067_precheck の decoys_train_v2.hdf5
# 学習の設定は configs/glacier/joint_contr_finetune_msg.yaml のまま (lr だけ包みで 1e-4、PROP-067 §2.2)。max-epochs 2 (§3.4 の規則で 1 になりうる)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ARM=$1; SEED=$2; TAG=$3
: "${CUDA_VISIBLE_DEVICES:?GPU を明示する}"
WORK=$ROOT/data/processed/p067/work
EV=$ROOT/experiments/evidence/p067-train
CKPT=$ROOT/data/external/ms-pred-ckpt/glacier/best.ckpt
mkdir -p "$EV"
[ -f "$ROOT/experiments/evidence/p067-data/alias_info.json" ] || { echo "前処理が終わっていない"; exit 3; }
[ -f "$ROOT/data/processed/p067/decoys_train_v2.hdf5" ] || { echo "p067_precheck が終わっていない"; exit 3; }
export P67_F50_STEPS=$(python3 -c "import json; print(json.load(open('$ROOT/experiments/evidence/p067-data/write_info.json'))['F50']['train'] // 16)")
export P67_EPOCH_DECISION=$EV/epoch_decision_run2.json
RUN=results/$TAG/run2
export P67_STEP_CKPT_DIR=$WORK/$RUN/steps
export P67_RESUME=$WORK/$RUN/steps/step.ckpt
export P67_DECOY_DROP=$EV/decoy_drop_$TAG.tsv
export P67_LOG=$EV/${TAG}_run2.json
export PYTHONPATH=$ROOT/data/external/ms-pred/src
cd "$WORK"
mkdir -p "$RUN/steps"
"$ROOT/.venv_fwd/bin/python" "$ROOT/scripts/p067_train_wrap.py" --gpu --seed "$SEED" --num-workers 8 \
  --batch-size 16 --max-epochs 2 --min-epochs 1 --dataset-name p067 --split-name "$ARM.tsv" \
  --dataset-labels "labels_$ARM.tsv" --magma-folder magma_outputs --learning-rate 0.0001 --lr-decay-rate 0.9 --weight-decay 0 \
  --grad-accumulate 1 --inten-dropout 0.1 --frag-dropout 0.1 --hidden-size 256 --graphormer-layers 5 --graphormer-dropout 0.1 \
  --num-decoys 5 --num-fixed-decoys 5 --all-decoy-nums 20 --embed-elem-group --add-hs --embed-adduct --embed-collision \
  --embed-instrument --encode-forms --inten-decoder-layers 4 --inten-encoder-layers 3 --frag-encoder-layers 0 \
  --frag-decoder-layers 4 --max-broken-bonds 6 --max-breakpoints 200 --multi-hop-max-dist 10 --num-edge-dis 10 \
  --enable-aux-loss --sk-tau 0.05 --linsat-tau 15 --inten-weight 1 --frag-weight 0.1 --warmup 2000 \
  --magma-warmup-steps 2500 --magma-decay-rate 0.9 --magma-decay-steps 2500 --binned-targs --inten-loss-fn cosine \
  --contr-loss-fn entropy --contr-weight 1 --contr-threshold 0.4 --num-bins 150000 \
  --pubchem-map-path "$ROOT/data/processed/p067/decoys_train_v2.hdf5" --save-dir "$RUN" --train-checkpoint "$CKPT"
ls -t "$RUN"/version_*/best.ckpt | head -1 | xargs ls -la
echo "[p067] train $TAG done"
