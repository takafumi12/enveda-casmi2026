#!/usr/bin/env bash
# PROP-055 R1 の組の表づくり: PubChem の list (露出分子、A-pos と基準の規則) → pool → MetFrag の不足分 → p017 の表 (8 本)。
#   CASMI_MEM_GB=0 nohup scripts/notify_run.sh p055-r1data <log> -- bash scripts/p055_r1_chain.sh &
# 出力は data/processed/p055/ の下だけ。共有の表・提出 model の sha256 を先頭で取り、末尾で不変を確かめる (R6)
set -euo pipefail
cd "$(dirname "$0")/.."
export CASMI_MAX_WORKERS=16
W=data/processed/p055
mkdir -p $W/logs
GUARD="data/processed/p017/ranker/r1_m50_s*.txt data/processed/p017/data/*.parquet data/processed/p020/pc/*.parquet data/processed/p020/pool_m1c/*.parquet data/processed/p020/mf/*.parquet data/processed/p020/r1data/*.parquet data/processed/p010/pc/t0_k1x2000_fix.parquet data/processed/p010/m1b/t0/metfrag.parquet data/processed/ranker_det_v1/run1/models/*.txt"
sha256sum $GUARD > $W/logs/guard_before.sha256
test -s $W/pc/t102_apos.parquet || scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1_data.py pc
test -s $W/pool_train/fp6930.npy || scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1_data.py pool
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p055_r1_data.py mfprep
for s in train t0 t101 t102; do
  D=$W/mf_work/$s
  n=$(.venv/bin/python -c "import pandas as pd; print(len(pd.read_parquet('$D/cand.parquet')))")
  if [ "$n" -gt 0 ] && [ ! -s $D/metfrag.parquet ]; then
    CASMI_P002_DIR=$D CASMI_POOL_DIR=$W/pool scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_metfrag.py --workers 16
  fi
done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p055_r1_data.py mfmerge
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1_data.py tables
sha256sum -c --quiet $W/logs/guard_before.sha256
echo "DONE p055-r1data"
