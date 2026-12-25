#!/usr/bin/env bash
# PROP-103 段 2 (司令の決定 (A)、ledger p103-s2-order-rule): pool_v1 の並びを v2 の規則にした tables_v1 (scripts/p103_s2_reorder.py apply 済み) から
# P1 を作り直す: 資産の木 assets_v1 → engine 1 の eval (P1、GPU 1 枚・5 本並走) → e1cmp → dcol (GPU) → rows_fn (jh) → list・capture → p1cls・p1tie。
# 並行して (CPU) 行の順に依る PROP-102 の builder (fragnet jh の sets・derivation の親の抽出) を p102tables_v1 に作り直す (P2 用)。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-reord data/processed/p103/logs/s2_reord.log -- scripts/p103_s2_reorder_chain.sh &
# 旧 ((mass, key) の並び) の成果物は <名前>_mk に移す (再起動しても _mk があれば移さない)。済んだ段は成果物の有無で飛ばす。
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103/s2
L=data/processed/p103/logs
EV=experiments/evidence/p103-s2
test -s $EV/order_apply.json || { echo "CHAIN_FAILED: reorder apply が未"; exit 1; }
for x in assets_v1 e1/p1 p1 p102tables_v1; do
  if [ -e $D/$x ] && [ ! -e $D/${x}_mk ]; then mv $D/$x $D/${x}_mk; echo "移した: $x → ${x}_mk"; fi
done
echo "=== $(date '+%F %T') p103-s2-reord start"

# (並行) PROP-102 の builder を pool_v1 (新しい並び) で
tabs() {
  local E="P103_POOL=$D/tables_v1/pool P103_FNRES=$D/tables_v1/res/fragnet P103_S1=$D/p102s1_v1 P103_TAB=$D/p102tables_v1"
  if [ ! -s $D/p102tables_v1/jh/res/fragnet/stageB.txt ]; then
    env $E scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s1_fragnet.py --ver jh --step reccheck,sets,countA,featB,fitB
  fi
  test -s $D/p102tables_v1/jh/res/fragnet/stageB.txt || { echo "TABS_FAILED: fragnet jh"; return 1; }
  cp $D/p102tables_v1/jh/res/fragnet/build_log.json $EV/i9_fragnet_jh_build_log_v1.json
  if [ ! -s $D/p102tables_v1/jh/res/derivation/prior_tables.pkl ]; then
    env $E scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_derivation.py
  fi
  for v in full jh; do test -s $D/p102tables_v1/$v/res/derivation/prior_tables.pkl || { echo "TABS_FAILED: derivation $v"; return 1; }; done
  cp $D/p102tables_v1/derivation_build_log.json $EV/i9_derivation_build_log_v1.json
  echo "TABS_OK"
}
tabs > $L/s2_reord_tabs.log 2>&1 &
PT=$!

[ -d $D/assets_v1/casmi26-p071-assets ] || scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_assets.py --which v1
test -d $D/assets_v1/casmi26-p071-assets || { echo "CHAIN_FAILED: assets_v1"; exit 1; }
echo "=== $(date '+%F %T') assets_v1 ok"

CH=("--panel e180_400 --chunk 0/2" "--panel e180_400 --chunk 1/2")
for k in 0 1 2 3; do CH+=("--panel mb116 --chunk $k/4" "--panel jnp_c1 --chunk $k/4"); done
todo=()
for c in "${CH[@]}"; do
  p=$(echo "$c" | awk '{print $2}'); k=$(echo "$c" | awk '{print $4}' | tr / o)
  f="$D/e1/p1/eval/own/$p/c${k%o*}of${k#*o}.pkl"
  [ -s "$f" ] || todo+=("--mode eval --fp own $c")
done
if [ ${#todo[@]} -gt 0 ]; then
  P103_ASSET_ROOT=$D/assets_v1/casmi26-p071-assets P103_OUT=$D/e1/p1 scripts/p100_launch.sh 5 "${todo[@]}" > $L/s2_reord_e1.log 2>&1 \
    || { echo "CHAIN_FAILED: e1 の launcher"; exit 1; }
fi
n=$( (ls $D/e1/p1/eval/own/*/c*of*.pkl 2>/dev/null || true) | wc -l)
[ "$n" -eq 10 ] || { echo "CHAIN_FAILED: p1 の chunk が $n/10"; exit 1; }
echo "=== $(date '+%F %T') engine 1 eval (P1) ok"
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_e1cmp.py --a $D/e1/p1/eval/own \
  --rec-ok $D/tables_v1/res/fragnet/rec_ok.npy --out $EV/e1cmp_p1.json
test -s $EV/e1cmp_p1.json || { echo "CHAIN_FAILED: e1cmp_p1"; exit 1; }

for p in e180_400 mb116 jnp_c1; do
  n=$( (ls $D/p1/dcol/own3d_fix/eval/$p/c*of*.pkl 2>/dev/null || true) | wc -l)
  want=4; [ $p = e180_400 ] && want=2
  if [ "$n" -ne $want ]; then
    G=""; for k in $(seq 1 60); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; sleep 60; done
    [ -n "$G" ] || { echo "CHAIN_FAILED: dcol の GPU が空かない"; exit 1; }
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 P103_DCOL_SRC=$D/e1/p1 P103_DCOL_OUT=$D/p1/dcol \
      scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_dcol.py --set $p > $L/s2_reord_dcol_$p.log 2>&1 \
      || { echo "CHAIN_FAILED: dcol $p"; exit 1; }
  fi
done
echo "=== $(date '+%F %T') dcol ok"

if [ ! -s $D/p1/rows_fn/rows_fn_log.json ]; then
  P103_CODE=$D/assets_v1/casmi26-p071-assets/casmi26-v4b-models/code P103_POOL=$D/tables_v1/pool P103_DCOL_ROOT=$D/p1/dcol \
    P103_ROWS_OUT=$D/p1/rows_fn P103_MIN_JOBS=10 CASMI_MAX_WORKERS=10 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:own3d_fix > $L/s2_reord_rowsfn.log 2>&1 \
    || { echo "CHAIN_FAILED: rows_fn"; exit 1; }
fi
n=$( (ls $D/p1/rows_fn/jh_own3d_fix/eval/*/c*of*.pkl 2>/dev/null || true) | wc -l)
[ "$n" -eq 10 ] || { echo "CHAIN_FAILED: rows_fn の出力が $n/10"; exit 1; }
echo "=== $(date '+%F %T') rows_fn ok"

CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1lists.py --stage lists > $L/s2_reord_lists.log 2>&1 \
  || { echo "CHAIN_FAILED: lists"; exit 1; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s2_p1lists.py --stage capture >> $L/s2_reord_lists.log 2>&1 \
  || { echo "CHAIN_FAILED: capture"; exit 1; }
test -s $D/p1/c1/p1_capture.pkl || { echo "CHAIN_FAILED: capture が無い"; exit 1; }
echo "=== $(date '+%F %T') lists・capture ok"
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1cls.py > $L/s2_reord_p1cls.log 2>&1 || { echo "CHAIN_FAILED: p1cls"; exit 1; }
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s2_p1tie.py > $L/s2_reord_p1tie.log 2>&1 || { echo "CHAIN_FAILED: p1tie"; exit 1; }
echo "=== $(date '+%F %T') p1cls・p1tie ok"

wait $PT || { echo "CHAIN_FAILED: p102 の表 (log $L/s2_reord_tabs.log)"; exit 1; }
grep -q TABS_OK $L/s2_reord_tabs.log || { echo "CHAIN_FAILED: p102 の表"; exit 1; }
echo "=== $(date '+%F %T') p103-s2-reord DONE"
