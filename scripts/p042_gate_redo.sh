#!/usr/bin/env bash
# PROP-042 gate の E180 のやり直し (p042-gate-w3-redo-plan): 1 回目は W3 (A・A+p4 の「なし」= PROP-033 の同じ arm) が 98.9% で
# 事前の閾値 99% に届かず invalid。原因 = 独立な GPU run の間の ICE/GL の点の float の揺れ (w3_diag_run1.txt)。
# PROP-033 の E180 の点 (和集合で採点) を読み、こちらの候補に絞って同じ変種を作る (P42_REF)。MB116 は 1 回目のまま (W3 完全一致)。
#   nohup scripts/notify_run.sh p042-gate-redo data/processed/p042/logs/gate_redo.log -- bash scripts/p042_gate_redo.sh &
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
P33=data/processed/p033; P=data/processed/p042; EV=experiments/evidence/p042-gate
run() {  # gpu cores first panel
  local g=$1 c=$2 f=$3 panel=$4
  env P42_REF=$(realpath $P33/local/parts_$panel/kroot/kaggle/working) CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 CASMI_MAX_WORKERS=$c CASMI_CPU_FIRST=$f \
    scripts/run_limited.sh --cores $c .venv_fwd/bin/python scripts/p042_parts.py --comp $P33/panels/$panel --work $P/local/${panel}_ref \
    > $P/logs/parts_${panel}_ref.log 2>&1
}
echo "$(date '+%F %T') ==== parts E180 2 本 (P42_REF)"
run 1 14 8 e180_400 & p1=$!
run 3 16 24 e180_rest1172 & p2=$!
rc=0; for p in $p1 $p2; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "parts が失敗 (logs: $P/logs/parts_*_ref.log)"; exit 1; }
for pn in e180_400 e180_rest1172; do
  test -s $P/local/${pn}_ref/kroot/kaggle/working/p042_variants.parquet || { echo "$pn の出力が無い"; exit 1; }
  cp $P/local/${pn}_ref/kroot/kaggle/working/p042_parts_meta.json $EV/parts_meta_${pn}_ref.json
done
echo "$(date '+%F %T') ==== score"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p042_score.py \
  --run e180_all1572=$P/local/e180_400_ref,$P/local/e180_rest1172_ref --run mb116=$P/local/mb116 --out $EV | tee $P/logs/score_redo.log
test -s $EV/gate_summary.json
echo "$(date '+%F %T') ==== DONE"
