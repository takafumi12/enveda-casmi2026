#!/usr/bin/env bash
# PROP-010 本体: PubChem 候補 (2 段) → pool_m1 → M1 の作業 dir (候補・MetFrag) → 特徴 → ranker (論点 2 の 2 択) → 採点
# 使い方: K1=1000 K=100 nohup scripts/notify_run.sh p010-m1 <log> -- bash scripts/p010_m1_chain.sh &
# CPU は 16 コアまで (PROP-011 と分ける)。J の判定 (eval_panels) はこの chain では行わない (FPNet 床の確定後)。
set -euo pipefail
cd "$(dirname "$0")/.."
K1=${K1:?K1 を指定}; K=${K:?K を指定}
P=data/processed/p010
PC=$P/pc
POOL=$P/pool_m1b   # pool_m1 は骨格の canonical 化の修正前 (PROP-010 §6.2) の版。pidx がずれるので作業 dir も m1b/ に分ける
M1=$P/m1b
export CASMI_MAX_WORKERS=16
declare -A SRC=([t0]=data/processed/p008/own [t101]=data/processed/p008/own_rs101 [t102]=data/processed/p008/own_rs102 [talt]=$P/talt)
declare -A SETS=([t0]=train,J-alt,J-np,J-c1 [t101]=J-alt [t102]=J-alt [talt]=T-alt)

# 1. PubChem 候補 (T-alt は G0-4 の K1 比較の表 (k1 列) から選んだ K1 の分を使う)
for e in t0 t101 t102; do
  test -s $PC/${e}_k1x$K1.parquet || CASMI_P002_DIR=${SRC[$e]} scripts/run_limited.sh --cores 16 .venv/bin/python \
    scripts/p010_pubchem_cands.py --k1 $K1 --k $K --a-logits-dir ${SRC[$e]} --sets ${SETS[$e]} --out $PC/${e}_k1x$K1.parquet
done
test -s $PC/talt_t0_k1cmp_v2.parquet
# t0 は骨格の canonical 化の修正で 5 分子を作り直して差し替えた版 (t0_fix5 → t0_k1x2000_fix)
declare -A PCF=([t0]=$PC/t0_k1x${K1}_fix.parquet [t101]=$PC/t101_k1x$K1.parquet [t102]=$PC/t102_k1x$K1.parquet [talt]=$PC/talt_t0_k1cmp_v2.parquet)
test -s ${PCF[t0]}
# 2. pool_m1
test -s $POOL/fp6930.npy || scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p010_pool_m1.py \
  --pc ${PCF[t0]} ${PCF[t101]} ${PCF[t102]} ${PCF[talt]} --out $POOL
# 3. 作業 dir・MetFrag (PubChem の行だけ計算)・特徴
for e in talt t0 t101 t102; do
  D=$M1/$e
  if [ $e = talt ]; then k1opt="--k1 $K1"; else k1opt=""; fi
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p010_m1_dir.py prepare --src ${SRC[$e]} --pc ${PCF[$e]} \
    --pool $POOL --k $K $k1opt --sets ${SETS[$e]} --out $D
  CASMI_P002_DIR=$D/pc_tmp CASMI_POOL_DIR=$POOL scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_metfrag.py --workers 16
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p010_m1_dir.py merge --src ${SRC[$e]} --out $D
  CASMI_P002_DIR=$D CASMI_POOL_DIR=$POOL CASMI_FPNET_QS_LOGITS=$D/logits_h0.npy,$D/logits_h1.npy \
    CASMI_FP_MODEL=$POOL/fp6930.npy scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_features.py --workers 16
  test -s $D/features_molecule.parquet
done
# 4. ranker (論点 2: 自然のまま / PubChem だけの query を 30% まで間引く)
for v in natural cap30; do
  test -s $P/ranker_$v/model_s4.txt || CASMI_P002_DIR=$M1/t0 scripts/run_limited.sh --cores 16 .venv/bin/python \
    scripts/p010_ranker.py --pconly $v --out $P/ranker_$v
done
# 5. T-alt で採点 (M1 の 2 択と M1\PC)。J は採点しない
for v in natural cap30; do
  for m in m1 m1pc; do
    scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p010_score.py --mode $m --feat t0:$M1/talt \
      --queries $P/talt/queries.parquet --booster-dir $P/ranker_$v --pool-dir $POOL --sets T-alt --out $P/talt_${m}_$v
  done
done
echo "DONE p010-m1"
