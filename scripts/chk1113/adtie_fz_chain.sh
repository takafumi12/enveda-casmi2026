#!/usr/bin/env bash
# c1112-ADTIE の fz の揺れ: EV1 の tie_eff の問いを PYTHONHASHSEED 0・1・4 で R_m の engine 1 の窓に通し、比べる (GPU 1 枚・CPU 6)
#   CASMI_OWNER=CHK1113 nohup scripts/notify_run.sh chk1113-adtie-fz <log> -- bash scripts/chk1113/adtie_fz_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU=$(scripts/gpu_pick.sh)
echo "GPU $GPU"
for H in 0 1 4; do
  PYTHONHASHSEED=$H CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/chk1113/adtie_fz.py --stage run --hseed $H
done
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/chk1113/adtie_fz.py --stage cmp --hseeds 0,1,4
