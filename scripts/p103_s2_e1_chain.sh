#!/usr/bin/env bash
# PROP-103 段 2: engine 1 の eval 3 panel を I0 (資産の木 assets_v2 = 自前の表を v2-pool の行に) と P1 (assets_v1 = pool_v1 + 自前の表) で回し、
# PROP-100 の eval/own (base の engine 1 の候補・特徴) と並べる。GPU 2 枚 (木ごとに 1 枚、chunk 5 本並走)。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-e1 data/processed/p103/logs/s2_e1.log -- scripts/p103_s2_e1_chain.sh &
# 成果物: data/processed/p103/s2/e1/{i0,p1}/eval/own/<panel>/c*of*.pkl、evidence experiments/evidence/p103-s2/e1cmp_{i0,p1}.json
# 落ちたら再起動すれば済んだ chunk (pkl の有無) を飛ばす
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103/s2
CH=("--panel e180_400 --chunk 0/2" "--panel e180_400 --chunk 1/2")
for k in 0 1 2 3; do CH+=("--panel mb116 --chunk $k/4" "--panel jnp_c1 --chunk $k/4"); done
run_tree() {  # $1 = i0|p1  $2 = v2|v1
  local arm=$1 w=$2 todo=()
  for c in "${CH[@]}"; do
    p=$(echo "$c" | awk '{print $2}'); k=$(echo "$c" | awk '{print $4}' | tr / o)
    f="$D/e1/$arm/eval/own/$p/c${k%o*}of${k#*o}.pkl"
    [ -s "$f" ] || todo+=("--mode eval --fp own $c")
  done
  [ ${#todo[@]} -eq 0 ] && { echo "=== $arm: 全 chunk 済み"; return 0; }
  P103_ASSET_ROOT=$D/assets_$w/casmi26-p071-assets P103_OUT=$D/e1/$arm scripts/p100_launch.sh 5 "${todo[@]}"
}
echo "=== $(date '+%F %T') p103-s2-e1 start"
run_tree i0 v2 > data/processed/p103/logs/s2_e1_i0.log 2>&1 &
P0=$!
sleep 90
run_tree p1 v1 > data/processed/p103/logs/s2_e1_p1.log 2>&1 &
P1=$!
wait $P0 || { echo "CHAIN_FAILED: i0 の launcher"; exit 1; }
wait $P1 || { echo "CHAIN_FAILED: p1 の launcher"; exit 1; }
for arm in i0 p1; do
  n=$(ls $D/e1/$arm/eval/own/*/c*of*.pkl 2>/dev/null | wc -l)
  [ "$n" -eq 10 ] || { echo "CHAIN_FAILED: $arm の chunk が $n/10"; exit 1; }
done
echo "=== $(date '+%F %T') engine 1 eval ok"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_e1cmp.py --a $D/e1/i0/eval/own --out experiments/evidence/p103-s2/e1cmp_i0.json
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_e1cmp.py --a $D/e1/p1/eval/own \
  --rec-ok $D/tables_v1/res/fragnet/rec_ok.npy --out experiments/evidence/p103-s2/e1cmp_p1.json
test -s experiments/evidence/p103-s2/e1cmp_p1.json || { echo "CHAIN_FAILED: e1cmp_p1 が無い"; exit 1; }
echo "=== $(date '+%F %T') p103-s2-e1 DONE"
