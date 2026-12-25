#!/usr/bin/env bash
# PROP-050: fine-tune 16 本 (ft0 / ft0′ (data seed 1) / ftb / fta × single・merged × seed 7・17) → judge の評価 → 読み。
# 4 lane (GPU は引数で渡す、lane ごとに 6 コア) を並走し、lane の中は直列。全 16 本の .pt を確かめてから評価する。
#   nohup scripts/notify_run.sh p050-chain data/processed/p050/logs/chain.log -- bash scripts/p050_chain.sh 1 1 2 3 &
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$#" -eq 4 ] || { echo "使い方: p050_chain.sh <lane1 の GPU> <lane2> <lane3> <lane4>" >&2; exit 2; }
G=("$@")
L=data/processed/p050/logs
mkdir -p "$L" data/processed/p050/ft

job() {   # lane GPU CPU_FIRST view seed arm [data-seed tag]
  local lane=$1 gpu=$2 cf=$3 view=$4 seed=$5 arm=$6 ds=${7:-0} tag=${8:-}
  echo "[lane $lane] $(date +%T) start $view $arm$tag s$seed (GPU $gpu)"
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$cf CASMI_MAX_WORKERS=6 \
    scripts/run_limited.sh --cores 6 .venv_gpu/bin/python scripts/p050_ft.py --view "$view" --seed "$seed" --arm "$arm" \
    --data-seed "$ds" --tag "$tag" > "$L/ft_${view}_${arm}${tag}_s${seed}.log" 2>&1
  echo "[lane $lane] $(date +%T) done  $view $arm$tag s$seed"
}

lane1() { for v in single merged; do job 1 "${G[0]}" 8 $v 7 fta; done; for v in single merged; do job 1 "${G[0]}" 8 $v 7 ftb; done; }
lane2() { for v in single merged; do job 2 "${G[1]}" 14 $v 17 fta; done; for v in single merged; do job 2 "${G[1]}" 14 $v 17 ftb; done; }
lane3() { for s in 7 17; do for v in single merged; do job 3 "${G[2]}" 20 $v $s ft0; done; done; }
lane4() { for s in 7 17; do for v in single merged; do job 4 "${G[3]}" 26 $v $s ft0 1 _d1; done; done; }

lane1 & p1=$!
lane2 & p2=$!
lane3 & p3=$!
lane4 & p4=$!
rc=0
for p in $p1 $p2 $p3 $p4; do wait "$p" || rc=1; done
[ "$rc" -eq 0 ] || { echo "lane が失敗した"; exit 1; }
n=$(ls data/processed/p050/ft/fp_*_s{7,17}.pt 2>/dev/null | grep -c -E '_(ft0|ft0_d1|ftb|fta)_s(7|17)\.pt$' || true)
[ "$n" -eq 16 ] || { echo "fine-tune の .pt が 16 本でない ($n)"; exit 1; }
echo "[chain] $(date +%T) fine-tune 16 本 完了 → judge の評価"
CUDA_VISIBLE_DEVICES= CASMI_CPU_FIRST=8 CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_gpu/bin/python scripts/p050_eval.py --stage judge > "$L/judge.log" 2>&1
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p050_read.py --stage judge > experiments/evidence/p050-judge/read_stdout.txt 2>&1
grep -E '"verdict"|"integrate"' experiments/evidence/p050-judge/read.json
echo CHAIN_OK
