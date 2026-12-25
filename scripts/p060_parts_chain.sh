#!/usr/bin/env bash
# PROP-060 手元の再生 (記述のみ): MB116・E180 (400 + 1,172) で本線 (A+p4+q1q2+mf) と +fg を作り、記述の集計と提出の行の検査まで流す。
#   nohup scripts/notify_run.sh p060-parts data/processed/p060/logs/parts_chain.log -- bash scripts/p060_parts_chain.sh &
# 重い段は p059 の再生の保存物を読む (cell 19 だけ回す、CPU のみ)。コアは 4 × 3 = 12。
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
P=data/processed/p060; EV=experiments/evidence/p060-local
mkdir -p $P/logs $EV
run() {  # cores first panel
  local c=$1 f=$2 panel=$3
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=$c CASMI_CPU_FIRST=$f scripts/run_limited.sh --cores $c \
    .venv_fwd/bin/python scripts/p060_parts.py --p59 data/processed/p059/local/$panel --panel $panel --out $P/local/$panel \
    > $P/logs/parts_$panel.log 2>&1
}
echo "$(date '+%F %T') ==== parts 3 本を並走"
run 4 8 mb116 & p1=$!
run 4 12 e180_400 & p2=$!
run 4 16 e180_rest1172 & p3=$!
rc=0
for p in $p1 $p2 $p3; do wait $p || rc=1; done
[ $rc -eq 0 ] || { echo "parts のどれかが失敗 (logs: $P/logs/parts_*.log)"; exit 1; }
for pn in mb116 e180_400 e180_rest1172; do
  test -s $P/local/$pn/p060_variants.parquet || { echo "$pn の出力が無い"; exit 1; }
  cp $P/local/$pn/p060_parts_meta.json $EV/parts_meta_$pn.json
done
echo "$(date '+%F %T') ==== 記述の集計"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p060_desc.py \
  --run e180_all1572=$P/local/e180_400,$P/local/e180_rest1172 --run e180_400=$P/local/e180_400 --run mb116=$P/local/mb116 --out $EV | tee $P/logs/desc.log
test -s $EV/desc_summary.json
echo "$(date '+%F %T') ==== 提出の行の検査 (公式 metric live)"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p060_sub_check.py | tee $P/logs/sub_check.log
test -s $EV/sub_check/summary.json
echo "$(date '+%F %T') ==== DONE"
