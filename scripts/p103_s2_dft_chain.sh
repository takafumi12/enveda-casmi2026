#!/usr/bin/env bash
# PROP-103 段 2 I13: 自前の D を decoy = pool_v1 で学び直す (seed 11・12、PROP-102 own_d_s11 と同じ引数、各 GPU 1 枚 ~1 h)。
#   前段: P103_DFT_OUT=data/processed/p103/s2/dft_v1 P103_DFT_POOL=<assets_v1>/casmi26-v2-pool scripts/p102_dft_prep.py (済み、prep.json)
#   出力: data/processed/p103/s2/dft_v1/own_d_s<seed>/{dft_ema.pt,hist.json}、log data/processed/p103/logs/s2_dft_s<seed>.log
#   python3 scripts/attention.py claim p103-s2-dft --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-dft data/processed/p103/logs/s2_dft.log -- scripts/p103_s2_dft_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
DFT=$D/s2/dft_v1
L=$D/logs
test -s $DFT/prep.json && test -s $DFT/pool_excl.npy && test -s $DFT/work/split.parquet
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane() {   # lane <seed>
  local s=$1
  if [ -s $DFT/own_d_s$s/dft_ema.pt ]; then echo "dft s$s 済み"; return 0; fi
  local G; G=$(pick)
  echo "=== $(date '+%F %T') dft s$s (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_dft.py \
    --dft-dir $DFT --name own_d_s$s --seed $s > $L/s2_dft_s$s.log 2>&1 || { tail -n 30 $L/s2_dft_s$s.log; return 1; }
  grep "VAL(EMA)" $L/s2_dft_s$s.log | tail -n 3
  test -s $DFT/own_d_s$s/dft_ema.pt
  echo "=== $(date '+%F %T') dft s$s DONE"
}
lane 11 > $L/s2_dft_lane11.log 2>&1 &
P0=$!
sleep 90     # gpu_pick の予約が重ならないように
lane 12 > $L/s2_dft_lane12.log 2>&1 &
P1=$!
rc=0
wait $P0 || { echo "lane s11 FAILED"; rc=1; }
wait $P1 || { echo "lane s12 FAILED"; rc=1; }
cat $L/s2_dft_lane11.log $L/s2_dft_lane12.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || exit 1
echo "=== $(date '+%F %T') p103-s2-dft DONE"
