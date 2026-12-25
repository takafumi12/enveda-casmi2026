#!/usr/bin/env bash
# PROP-136 段 1 の ranker の (動) の読み (§2.5 (1) の ranker の行、rules.json の repro.descriptive.ranker_evalfe)。
#   Ahmed の eval_sim1x.sh の 2 本目 (v1_all5_b3) と同じ設定 = evalfe.py --bag 3 (構造 5 割り・300 木・seed 0)
#   --fams derivation,frag2,analog_struct,model_views,fragnet --only v4b_only.txt (= v4_only + fragnet 14 列)
#   帯の幅のために同じ設定で --seed 1 も回す (2 × |seed 0 − seed 1|)。止める線にしない
#   python3 scripts/attention.py claim p136-evalfe-<name> --owner PROP-136
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-evalfe-<name> data/processed/p136/logs/evalfe_<name>.log -- scripts/p136/s1_evalfe.sh <name> &
set -euo pipefail
name=${1:?name}
cd "$(dirname "$0")/../.."
WT=$(pwd)
P=$(realpath data)/processed/p136
R=$P/tab_$name; FE=$R/work/analysis/fe_v4; S=$R/work/analysis/v1fe/sim1x
PY=$WT/.venv_p136/bin/python
test -s $FE/v4b_only.txt && test -d $S/feats/fragnet
mkdir -p $S/eval
ONLY=$(cat $FE/v4b_only.txt)
run() {   # $1 = seed, $2 = tag
  if [ -s $S/eval/$2.json ]; then echo "skip $2"; return; fi
  ( cd $R && env P136_NO_G=1 FE_SIM=$S/rows FE_CTX=$S/ctx FE_FEATS=$S/feats FE_EVAL=$S/eval \
      $WT/scripts/run_limited.sh --cores 8 env OMP_NUM_THREADS=8 $PY -u work/analysis/fe_v4/evalfe.py --bag 3 --threads 8 --seed $1 \
      --fams derivation,frag2,analog_struct,model_views,fragnet --only $ONLY --tag $2 ) &
}
run 0 v1_all5_b3
run 1 v1_all5_b3_s1
wait
[ -s $S/eval/v1_all5_b3.json ] || { echo "CHAIN_FAILED: v1_all5_b3.json が無い"; exit 1; }
[ -s $S/eval/v1_all5_b3_s1.json ] || { echo "CHAIN_FAILED: v1_all5_b3_s1.json が無い"; exit 1; }
echo "p136-evalfe-$name ALL DONE $(date)"
