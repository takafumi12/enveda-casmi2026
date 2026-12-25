#!/usr/bin/env bash
# PROP-042 gate: MB116 (実走 b421 の ICE/GL の点) と E180 (400 + 1,172、ICE/GL は予算なし) の変種を並走で作り、採点する。
#   nohup scripts/notify_run.sh p042-gate data/processed/p042/logs/gate_chain.log -- bash scripts/p042_gate_chain.sh &
# GPU 1/2/3 を使う (GPU 0 は他プロセス)。コアは 10 + 10 + 12 = 32。
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
P33=data/processed/p033; P=data/processed/p042; EV=experiments/evidence/p042-gate
mkdir -p $P/logs $EV
RB=$(realpath $P33/local/real_b421_mb116/kroot/kaggle/working)
python3 -c "import json,sys; sys.exit(0 if json.load(open('experiments/evidence/p033-parts/icepar_check.json'))['identical'] else 2)" || { echo "icepar の一致検査が不通過"; exit 2; }
run() {  # gpu cores first panel [env...]
  local g=$1 c=$2 f=$3 panel=$4; shift 4
  env "$@" CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 CASMI_MAX_WORKERS=$c CASMI_CPU_FIRST=$f scripts/run_limited.sh --cores $c \
    .venv_fwd/bin/python scripts/p042_parts.py --comp $P33/panels/$panel --work $P/local/$panel > $P/logs/parts_$panel.log 2>&1
}
echo "$(date '+%F %T') ==== parts 3 本を並走"
run 1 10 8 mb116 P42_REAL=$RB & p1=$!
run 2 10 18 e180_400 P33_ICE_PAR=6 & p2=$!
run 3 12 28 e180_rest1172 P33_ICE_PAR=6 & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "parts のどれかが失敗 (logs: $P/logs/parts_*.log)"; exit 1; }
for pn in mb116 e180_400 e180_rest1172; do
  test -s $P/local/$pn/kroot/kaggle/working/p042_variants.parquet || { echo "$pn の出力が無い"; exit 1; }
  cp $P/local/$pn/kroot/kaggle/working/p042_parts_meta.json $EV/parts_meta_$pn.json
done
echo "$(date '+%F %T') ==== score"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p042_score.py \
  --run e180_all1572=$P/local/e180_400,$P/local/e180_rest1172 --run mb116=$P/local/mb116 --out $EV | tee $P/logs/score.log
test -s $EV/gate_summary.json
echo "$(date '+%F %T') ==== DONE"
