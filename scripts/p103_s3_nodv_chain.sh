#!/usr/bin/env bash
# PROP-103 段 3 前 (10-26、p103-s3-rule): 腕 p2nodv_s11 (P2 s11 の行から derivation 19 列を外した ranker、δ′4 の型) を
#   学び直し・list・capture → 並行: [再生 cands → gpu → replay e180_400・mb116 (腕 base_ag・p2nodv_s11)] と [jnp_c1 の NB p103p2]
#   → 採点 nodv_score.json (d̂₃ = −0.0065 + Pc を線 −0.0233 に)。
#   並行してもう 1 本: δ′4 の D 全 train s11 (decoy = pool_v1、data/processed/p103/s3/dft_full_v1/own_d_full_s11、測る腕の結果には依らない準備)
# 落ちたら直して再起動すれば済んだ段を飛ばす (replay は落ちた panel の replay_nodv/replay/<panel> を消してから)
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s3-nodv data/processed/p103/logs/s3_nodv.log -- scripts/p103_s3_nodv_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S2=$D/s2
S3=$D/s3
OUT=$S3/nodv
L=$D/logs
A=p2nodv_s11
TREE=$S2/assets_v1d/casmi26-p071-assets
NB=$S2/nb/casmi26-p103p2/casmi26-p103p2.ipynb
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
DFT=$S3/dft_full_v1
test -s $NB && test -d $TREE && test -s $S2/p2/rankers/p2s11.pkl && test -s $S2/p2/labels_own.pkl
test -s $DFT/prep.json && test -s $DFT/pool_excl.npy && test -s $DFT/work/split.parquet
mkdir -p $L $S3
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') p103-s3-nodv start"

lane_dft() {
  if [ -s $DFT/own_d_full_s11/dft_ema.pt ]; then echo "dft full s11 済み"; return 0; fi
  local G; G=$(pick) || return 1
  echo "=== $(date '+%F %T') dft full s11 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_dft.py \
    --dft-dir $DFT --name own_d_full_s11 --seed 11 > $L/s3_dft_full_s11.log 2>&1 || { tail -n 30 $L/s3_dft_full_s11.log; return 1; }
  grep "VAL(EMA)" $L/s3_dft_full_s11.log | tail -n 3 || true
  test -s $DFT/own_d_full_s11/dft_ema.pt
  echo "=== $(date '+%F %T') dft full s11 DONE"
}
lane_dft > $L/s3_lane_dft.log 2>&1 & PD=$!
sleep 90     # gpu_pick の予約が重ならないように

if [ ! -s $OUT/rankers/$A.pkl ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s3_nodv.py --stage train > $L/s3_nodv_train.log 2>&1 \
    || { tail -n 20 $L/s3_nodv_train.log; echo "CHAIN_FAILED: train"; exit 1; }
fi
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s3_nodv.py --stage lists > $L/s3_nodv_lists.log 2>&1 \
  || { tail -n 20 $L/s3_nodv_lists.log; echo "CHAIN_FAILED: lists"; exit 1; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s3_nodv.py --stage capture >> $L/s3_nodv_lists.log 2>&1 \
  || { tail -n 20 $L/s3_nodv_lists.log; echo "CHAIN_FAILED: capture"; exit 1; }
test -s $OUT/c1/${A}_capture.pkl
grep -h '^\[p103 s3 nodv\]' $L/s3_nodv_train.log $L/s3_nodv_lists.log | cut -c1-600 || true
echo "=== $(date '+%F %T') train・lists・capture ok"

lane_c1() {
  local W=$S3/c1/$A G
  if [ -s $W/kroot/kaggle/working/submission.csv ]; then echo "c1 済み"; return 0; fi
  G=$(pick) || { echo "CHAIN_FAILED: c1 の GPU"; return 1; }
  echo "=== $(date '+%F %T') c1 $A (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work $W \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --input casmi26-p071-assets=$TREE \
    --inject "$H17=$OUT/c1/${A}_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/s3_nodv_c1.log 2>&1 \
    || { tail -n 30 $L/s3_nodv_c1.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $W/run.log | cut -c1-200 || true
  test -s $W/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 $A DONE"
}
lane_c1 > $L/s3_nodv_lane_c1.log 2>&1 & PC=$!
sleep 60

RENV="P103_RARMS=$A=$OUT/lists_$A P103_ROUT=$S3/replay_nodv"
lane_replay() {
  for p in e180_400 mb116; do
    if [ ! -s $S3/replay_nodv/cands/$p/cands_meta.json ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage cands --panel $p \
        > $L/s3_nodv_cands_$p.log 2>&1 || { tail -n 20 $L/s3_nodv_cands_$p.log; return 1; }
    fi
  done
  echo "=== $(date '+%F %T') cands ok"
  local G; G=$(pick) || return 1
  env $RENV CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage gpu \
    > $L/s3_nodv_gpu.log 2>&1 || { tail -n 20 $L/s3_nodv_gpu.log; return 1; }
  echo "=== $(date '+%F %T') gpu ok"
  for p in e180_400 mb116; do
    if [ ! -s $S3/replay_nodv/replay/$p/p103_variants.parquet ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage replay --panel $p \
        > $L/s3_nodv_replay_$p.log 2>&1 || { tail -n 20 $L/s3_nodv_replay_$p.log; return 1; }
    fi
    grep -h "ALL DONE\|diff_vs_o12" $L/s3_nodv_replay_$p.log | cut -c1-300 || true
  done
}
lane_replay > $L/s3_nodv_lane_replay.log 2>&1 & PR=$!
wait $PR || { tail -n 20 $L/s3_nodv_lane_replay.log; echo "CHAIN_FAILED: replay の lane (log $L/s3_nodv_lane_replay.log)"; exit 1; }
echo "=== $(date '+%F %T') replay ok"
wait $PC || { tail -n 20 $L/s3_nodv_lane_c1.log; echo "CHAIN_FAILED: c1 の lane (log $L/s3_nodv_lane_c1.log)"; exit 1; }
echo "=== $(date '+%F %T') c1 ok"

CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_nodv_score.py > $L/s3_nodv_score.log 2>&1 \
  || { tail -n 30 $L/s3_nodv_score.log; echo "CHAIN_FAILED: score"; exit 1; }
grep -E "^($A|p2s11) − |^\[p103 s3 nodv\]" $L/s3_nodv_score.log | cut -c1-700
echo "=== $(date '+%F %T') score ok"

wait $PD || { tail -n 20 $L/s3_lane_dft.log; echo "CHAIN_FAILED: dft full s11 の lane (log $L/s3_lane_dft.log、採点は済み)"; exit 1; }
grep -v '^\[run_limited\]' $L/s3_lane_dft.log | cut -c1-400
echo "=== $(date '+%F %T') p103-s3-nodv DONE"
