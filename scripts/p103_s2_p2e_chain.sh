#!/usr/bin/env bash
# PROP-103 段 2 (P2 の engine 1 の再走): 資産の木 assets_v1d (= P1 の assets_v1 + derivation の表を pool_v1 で作り直した jh 版) で
#   (a) 学習行 (I11: queries_v1.parquet = pid・drop_pids を pool_v1 に付け直した query、24 chunk、PROP-100 と同じ分け方) と
#   (b) eval 3 panel (e180_400 2・mb116 4・jnp_c1 4 chunk、P1 と同じ分け方) を回す。GPU 3 枚 (行 2 枚 × 6 本並走、eval 1 枚 × 5 本)。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-p2e data/processed/p103/logs/s2_p2e.log -- scripts/p103_s2_p2e_chain.sh &
# 成果物: data/processed/p103/s2/e1/p2/{rows/own/rows,eval/own/<panel>}/c*of*.pkl、evidence experiments/evidence/p103-s2/e1cmp_p2_vs_p1.json
# 落ちたら再起動すれば済んだ chunk (pkl の有無) を飛ばす。D に依らない (D の列は後段の p102_dcol で差し替える)
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103/s2
L=data/processed/p103/logs
O=$D/e1/p2
A=$D/assets_v1d/casmi26-p071-assets
QV=$D/queries_v1.parquet
test -s "$QV" || { echo "CHAIN_FAILED: $QV が無い (p103_s2_i11.py)"; exit 1; }
test -d "$A" || { echo "CHAIN_FAILED: $A が無い (p103_s2_assets.py --which v1d)"; exit 1; }
todo_rows() {  # $1 = 0|1 (chunk の偶奇で 2 枚に分ける)
  local out=()
  for k in $(seq "$1" 2 23); do
    [ -s "$O/rows/own/rows/c${k}of24.pkl" ] || out+=("--mode rows --fp own --chunk $k/24")
  done
  printf '%s\n' "${out[@]}"
}
EV=("--panel e180_400 --chunk 0/2" "--panel e180_400 --chunk 1/2")
for k in 0 1 2 3; do EV+=("--panel mb116 --chunk $k/4" "--panel jnp_c1 --chunk $k/4"); done
todo_eval() {
  for c in "${EV[@]}"; do
    p=$(echo "$c" | awk '{print $2}'); k=$(echo "$c" | awk '{print $4}' | tr / o)
    [ -s "$O/eval/own/$p/c${k%o*}of${k#*o}.pkl" ] || echo "--mode eval --fp own $c"
  done
}
launch() {  # $1 = 並走数、残りは引数の行 (空なら何もしない)
  local P=$1; shift
  [ $# -eq 0 ] && { echo "=== 全 chunk 済み"; return 0; }
  P103_ASSET_ROOT=$A P103_OUT=$O P103_QUERIES=$QV scripts/p100_launch.sh "$P" "$@"
}
echo "=== $(date '+%F %T') p103-s2-p2e start"
mapfile -t R0 < <(todo_rows 0); mapfile -t R1 < <(todo_rows 1); mapfile -t EVT < <(todo_eval)
[ -z "${R0[0]:-}" ] && R0=(); [ -z "${R1[0]:-}" ] && R1=(); [ -z "${EVT[0]:-}" ] && EVT=()
launch 6 "${R0[@]}" > $L/s2_p2e_rows0.log 2>&1 &
PA=$!
sleep 90
launch 6 "${R1[@]}" > $L/s2_p2e_rows1.log 2>&1 &
PB=$!
sleep 90
launch 5 "${EVT[@]}" > $L/s2_p2e_eval.log 2>&1 &
PC=$!
wait $PA || { echo "CHAIN_FAILED: rows 偶数の launcher"; exit 1; }
wait $PB || { echo "CHAIN_FAILED: rows 奇数の launcher"; exit 1; }
wait $PC || { echo "CHAIN_FAILED: eval の launcher"; exit 1; }
n=$(ls $O/rows/own/rows/c*of24.pkl 2>/dev/null | wc -l || true)
[ "$n" -eq 24 ] || { echo "CHAIN_FAILED: rows の chunk が $n/24"; exit 1; }
n=$(ls $O/eval/own/*/c*of*.pkl 2>/dev/null | wc -l || true)
[ "$n" -eq 10 ] || { echo "CHAIN_FAILED: eval の chunk が $n/10"; exit 1; }
echo "=== $(date '+%F %T') engine 1 rows・eval ok"
# eval は P1 と derivation の表だけが違う → 候補の key の列は同じで、M の差は derivation の 7 列だけのはず (記述)
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_e1cmp.py --a $O/eval/own --b $D/e1/p1/eval/own \
  --rec-ok $D/tables_v1/res/fragnet/rec_ok.npy --out experiments/evidence/p103-s2/e1cmp_p2_vs_p1.json
test -s experiments/evidence/p103-s2/e1cmp_p2_vs_p1.json || { echo "CHAIN_FAILED: e1cmp_p2_vs_p1 が無い"; exit 1; }
echo "=== $(date '+%F %T') p103-s2-p2e DONE"
