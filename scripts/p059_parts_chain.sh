#!/usr/bin/env bash
# PROP-059 手元の再生 (記述のみ): MB116・E180 (400 + 1,172) で本線 A+p4+q1q2 と +mf を作り、記述の集計と提出の行の検査まで流す。
#   nohup scripts/notify_run.sh p059-parts data/processed/p059/logs/parts_chain.log -- bash scripts/p059_parts_chain.sh &
# 重い段は p042 の再生の保存物を読む (engine 1 だけ回す)。GPU 1/2/3、コアは 10 + 10 + 12 = 32。
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
P33=data/processed/p033; P42=data/processed/p042/local; P=data/processed/p059; EV=experiments/evidence/p059-local
mkdir -p $P/logs $EV
run() {  # gpu cores first panel src [--nobudget]
  local g=$1 c=$2 f=$3 panel=$4 src=$5; shift 5
  CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 CASMI_MAX_WORKERS=$c CASMI_CPU_FIRST=$f scripts/run_limited.sh --cores $c \
    .venv_fwd/bin/python scripts/p059_parts.py --comp $P33/panels/$panel --src $P42/$src --work $P/local/$panel "$@" \
    > $P/logs/parts_$panel.log 2>&1
}
echo "$(date '+%F %T') ==== parts 3 本を並走"
run 1 10 8 mb116 mb116 & p1=$!
run 2 10 18 e180_400 e180_400_ref --nobudget & p2=$!
run 3 12 28 e180_rest1172 e180_rest1172_ref --nobudget & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "parts のどれかが失敗 (logs: $P/logs/parts_*.log)"; exit 1; }
for pn in mb116 e180_400 e180_rest1172; do
  test -s $P/local/$pn/kroot/kaggle/working/p059_variants.parquet || { echo "$pn の出力が無い"; exit 1; }
  cp $P/local/$pn/kroot/kaggle/working/p059_parts_meta.json $EV/parts_meta_$pn.json
done
echo "$(date '+%F %T') ==== 記述の集計"
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p059_desc.py \
  --run e180_all1572=$P/local/e180_400,$P/local/e180_rest1172 --run mb116=$P/local/mb116 --out $EV | tee $P/logs/desc.log
test -s $EV/desc_summary.json
echo "$(date '+%F %T') ==== 提出の行の検査 (公式 metric live)"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p059_sub_check.py | tee $P/logs/sub_check.log
test -s experiments/evidence/p059-local/sub_check/summary.json
echo "$(date '+%F %T') ==== DONE"
