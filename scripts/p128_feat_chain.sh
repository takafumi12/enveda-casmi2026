#!/usr/bin/env bash
# PROP-128 段 1 の特徴 (GPU): H (2 chunk)・J (jnp・jx)・9 lane (NB の set、mb32 は H1 で済み) を同じ注入の関数で。
# 2 本の worker が並んで、job ごとに gpu_pick で空きを取る (取れなければ 60 秒ごとに最大 2 時間待つ)。済んだ job (出力の有無) は飛ばす
#   CASMI_OWNER=PROP-128 nohup scripts/notify_run.sh p128-feat data/processed/p128/logs/feat.log -- bash scripts/p128_feat_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed; P=$D/p128; L=$P/logs
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
hjob() {   # set chunk
  local s=$1 c=$2 tag=${1}_${2/\//of}; local out=$P/hfeat/$1/c${2/\//of}.pkl
  [ -s $out ] && { echo "skip $tag"; return 0; }
  rm -rf $P/hfeat/$1/work_c${2/\//of}
  G=$(pick) || { echo "CHAIN_FAILED: GPU $tag"; return 1; }
  echo "=== $(date '+%F %T') $tag GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p128_h.py --set $s --chunk $c > $L/feat_$tag.log 2>&1 \
    || { tail -n 5 $L/feat_$tag.log; echo "CHAIN_FAILED: $tag"; return 1; }
  tail -n 1 $L/feat_$tag.log | cut -c1-400
}
ljob() {   # lane (NB の set)
  local l=$1; local out=$P/lane/$l/kroot/kaggle/working/p111_feats.pkl
  [ -s $out ] && { echo "skip lane $l"; return 0; }
  rm -rf $P/lane/$l
  C=$(.venv/bin/python -c "import sys;sys.path.insert(0,'scripts');import p114_spec as S;print(S.spec('$l')['comp'])")
  G=$(pick) || { echo "CHAIN_FAILED: GPU lane $l"; return 1; }
  echo "=== $(date '+%F %T') lane $l GPU $G"
  P128_MODE=set P128_CANDS=$P/cands/$l.parquet CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python \
    scripts/p103_s3_nbrun.py --nb $P/nb/p128_e1.ipynb --comp $C --work $P/lane/$l --stop-after '# [p111 書き出し]' > $L/feat_lane_$l.log 2>&1 \
    || { tail -n 5 $L/feat_lane_$l.log; echo "CHAIN_FAILED: lane $l"; return 1; }
  [ -s $out ] || { echo "CHAIN_FAILED: lane $l の p111_feats.pkl が無い"; return 1; }
  grep -a "\[p111\] feats" $L/feat_lane_$l.log | tail -n 1 | cut -c1-300
}
# P128_LANES_ONLY=1: H・J を飛ばして 9 lane だけ (11-04: H・J の器の部品が qfull・own D full・fragnet full = H・J の正解が学習内 (K3)、
#   部品の差し替えの決定待ち。lane は NB の本番の部品のままでよい)
if [ "${P128_LANES_ONLY:-0}" = 1 ]; then hjob() { echo "skip (lanes only) $1 $2"; }; fi
wA() { hjob h 0/2 && hjob jnp 0/1 && ljob e180_400 && ljob rest_0 && ljob mm2a_0 && ljob mm2a_1; }
wB() { sleep 90; hjob h 1/2 && hjob jx 0/1 && ljob rest_1 && ljob rest_2 && ljob jnp_c1 && ljob mm2a_2; }
echo "=== $(date '+%F %T') p128-feat start"
wA > $L/feat_wA.log 2>&1 & pa=$!
wB > $L/feat_wB.log 2>&1 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
cat $L/feat_wA.log $L/feat_wB.log
[ $ra -eq 0 ] && [ $rb -eq 0 ] || { echo "CHAIN_FAILED: worker A $ra / B $rb"; exit 1; }
echo "=== $(date '+%F %T') p128-feat done"
