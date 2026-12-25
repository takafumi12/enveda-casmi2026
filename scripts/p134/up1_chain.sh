#!/usr/bin/env bash
# PROP-134 段 1: 測る版 up1 を学ぶ (roles_v1 の spectra.excl の行と excl_keys の構造を外し、J は戻す)。
#   (GPU) Q_up1 4 本 (seed 7・17 × single → merged、p096_q_chain.sh と同じ recipe: half −1・80k・bs 256・K 63・uniform・ahmed bit・
#         patience なし・40k と last を保存。除外だけ --exclude-rows spectra.parquet --exclude-keys excl_keys.parquet --no-j-filter に替える)
#   (GPU) own D_up1 (seed 11、p103_s2_dft_chain.sh と同じ引数、dft-dir = p134/dft_up1 = p102_dft_prep.py --roles 済み)
#   (CPU) fn_up1 = fragnet の sets・countA・featB・fitB と derivation (p103_s2_reorder_chain.sh の tabs と同じ env、S1 だけ p134/fn_up1/s1)
# 前段 (済み): scripts/p134/k4_q.py (K4 (b)(c))・p102_dft_prep.py --roles・scripts/p134/fn_up1_prep.py
#   python3 scripts/attention.py claim p134-up1 --owner PROP-134
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-up1 data/processed/p134/logs/up1.log -- scripts/p134/up1_chain.sh &
# 済んだ lane は成果物の有無で飛ばす (再起動できる)。終わると experiments/evidence/p134-up/up1_outputs.json に sha256 を書く
set -euo pipefail
cd "$(dirname "$0")/../.."
P=$(realpath data)/processed
D=$P/p134
L=$D/logs
RV=$P/splits/roles_v1
QO=$D/q_up1
DFT=$D/dft_up1
EV=experiments/evidence/p134-up
mkdir -p $L $QO $EV
test -s $RV/spectra.parquet && test -s $RV/excl_keys.parquet
test -s $DFT/prep.json && test -s $DFT/row_excl.npy && test -s $DFT/work/split.parquet
test -s $D/fn_up1/s1/row_excl.npy && test -s $D/fn_up1/s1/exclude_keys.parquet
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }

qlane() {   # qlane <seed>
  local s=$1 G
  G=$(pick)
  for VIEW in single merged; do
    if [ -s $QO/fp_${VIEW}_all_q_up1_s${s}_last.pt ]; then echo "Q s$s $VIEW 済み"; continue; fi
    echo "=== $(date '+%F %T') Q_up1 s$s $VIEW (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 \
      .venv_gpu/bin/python scripts/p008_fpnet.py --half -1 --view "$VIEW" --bits ahmed \
        --exclude-rows $RV/spectra.parquet --exclude-keys $RV/excl_keys.parquet --no-j-filter --patience 1000000 \
        --steps 80000 --max-minutes 600 --save-at 40000 --save-last --seed "$s" --tag "_q_up1_s$s" --out-dir "$QO" \
        > $L/up1_q_s${s}_${VIEW}.log 2>&1 || { tail -n 30 $L/up1_q_s${s}_${VIEW}.log; return 1; }
    test -s $QO/fp_${VIEW}_all_q_up1_s${s}_last.pt && test -s $QO/fp_${VIEW}_all_q_up1_s${s}_s40000.pt
    .venv/bin/python -c "import json,sys; h=json.load(open('$QO/fp_${VIEW}_all_q_up1_s${s}.json'))['hist'][-1]; print('last step', h['step']); sys.exit(0 if h['step']==80000 else 1)"
  done
  echo "=== $(date '+%F %T') Q_up1 s$s DONE"
}

dlane() {
  if [ -s $DFT/own_d_s11/dft_ema.pt ]; then echo "own D s11 済み"; return 0; fi
  local G; G=$(pick)
  echo "=== $(date '+%F %T') own D_up1 s11 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_dft.py \
    --dft-dir $DFT --name own_d_s11 --seed 11 > $L/up1_dft_s11.log 2>&1 || { tail -n 30 $L/up1_dft_s11.log; return 1; }
  grep "行の除外\|VAL(EMA)" $L/up1_dft_s11.log | tail -n 4
  test -s $DFT/own_d_s11/dft_ema.pt
  echo "=== $(date '+%F %T') own D_up1 DONE"
}

flane() {
  local D103=$P/p103/s2 TAB=$D/fn_up1/tables
  local E="P103_POOL=$D103/tables_v1/pool P103_FNRES=$D103/tables_v1/res/fragnet P103_S1=$D/fn_up1/s1 P103_TAB=$TAB"
  if [ ! -s $TAB/jh/res/fragnet/stageB.txt ]; then
    env $E scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s1_fragnet.py --ver jh --step reccheck,sets,countA,featB,fitB
  fi
  test -s $TAB/jh/res/fragnet/stageB.txt || { echo "FN_FAILED: fragnet"; return 1; }
  if [ ! -s $TAB/jh/res/derivation/prior_tables.pkl ]; then
    env $E scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_derivation.py
  fi
  test -s $TAB/jh/res/derivation/prior_tables.pkl || { echo "FN_FAILED: derivation"; return 1; }
  cp $TAB/jh/res/fragnet/build_log.json $EV/fn_up1_fragnet_build_log.json
  cp $TAB/derivation_build_log.json $EV/fn_up1_derivation_build_log.json
  echo "=== $(date '+%F %T') fn_up1 DONE"
}

echo "=== $(date '+%F %T') p134-up1 start"
flane > $L/up1_fn.log 2>&1 &
PF=$!
qlane 7 > $L/up1_lane_q7.log 2>&1 &
P7=$!
sleep 90     # gpu_pick の予約が重ならないように
qlane 17 > $L/up1_lane_q17.log 2>&1 &
P17=$!
sleep 90
dlane > $L/up1_lane_d.log 2>&1 &
PD=$!
rc=0
wait $PD || { echo "lane own D FAILED"; rc=1; }
wait $PF || { echo "lane fragnet FAILED"; rc=1; }
wait $P7 || { echo "lane Q s7 FAILED"; rc=1; }
wait $P17 || { echo "lane Q s17 FAILED"; rc=1; }
for f in up1_lane_d up1_fn up1_lane_q7 up1_lane_q17; do echo "--- $f"; grep -v '^\[run_limited\]' $L/$f.log | tail -n 8 | cut -c1-300; done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED"; exit 1; }
.venv/bin/python - <<EOF
import hashlib, json, os
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
fs = [f"$QO/fp_{v}_all_q_up1_s{s}_last.pt" for s in (7, 17) for v in ('single', 'merged')]
fs += ["$DFT/own_d_s11/dft_ema.pt", "$D/fn_up1/tables/jh/res/fragnet/stageB.txt", "$D/fn_up1/tables/jh/res/derivation/prior_tables.pkl"]
out = {os.path.relpath(f, "$P"): sha(f) for f in fs}
json.dump(out, open("$EV/up1_outputs.json", "w"), indent=1)
print(json.dumps(out, indent=1))
EOF
echo "=== $(date '+%F %T') p134-up1 DONE"
