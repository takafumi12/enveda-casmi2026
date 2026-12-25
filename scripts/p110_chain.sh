#!/usr/bin/env bash
# PROP-110 段 1: identity (idt_mb30、P・δ を並走) → 採点 identity (不一致なら止まる) → 本走り 3 lane 並走 → 採点 main。
# 各走り = 提出 NB の engine 1 だけの写し (scripts/p110_e1_nb.py) を p096_nbrun (P) / p102s_nbrun (δ) で、cell 10 の後の書き出しセルで止める。
# usage: CASMI_OWNER=PROP-110 nohup scripts/notify_run.sh p110-idt data/processed/p110/logs/chain_idt.log -- bash scripts/p110_chain.sh identity &
#        CASMI_OWNER=PROP-110 nohup scripts/notify_run.sh p110-e1 data/processed/p110/logs/chain_main.log -- bash scripts/p110_chain.sh main &
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p110/logs; E=data/processed/p110/e1; NB=data/processed/p110/nb; PN=data/processed/p110/panels
HS='# [p110 書き出し]'
mkdir -p $L $E

run() {  # eng panel
  local eng=$1 panel=$2 w=$E/$1/$2 runner
  if [ -f $w/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$w/run.json'))['ok'] else 1)"; then echo "skip $eng $panel"; return 0; fi
  rm -rf $w; mkdir -p $w
  [ "$eng" = P ] && runner=scripts/p096_nbrun.py || runner=scripts/p102s_nbrun.py
  local G="" t
  for t in $(seq 1 40); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 30; done   # 予約 (10 分) が切れるまで最大 20 分待つ
  [ -n "$G" ] || { echo "GPU の空きが無い ($eng $panel)"; return 1; }
  echo "=== $(date '+%F %T') $eng $panel (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python $runner --nb $NB/${eng}_e1.ipynb \
    --comp $PN/$panel --work $w --stop-after "$HS" > $L/e1_${eng}_${panel}.log 2>&1 || true
  python3 -c "import json,sys;d=json.load(open('$w/run.json'));print('$eng $panel ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)));sys.exit(0 if d['ok'] else 1)"
}

lane() { for x in "$@"; do run ${x%%:*} ${x##*:} || return 1; done; }

MODE=${1:-all}   # identity | main | all
# --- 段 1-0 identity ---
if [ "$MODE" != main ]; then
lane P:idt_mb30 & a=$!; sleep 20; lane delta:idt_mb30 & b=$!
wait $a || { echo "CHAIN_FAILED identity P"; exit 1; }
wait $b || { echo "CHAIN_FAILED identity delta"; exit 1; }
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p110_score.py --stage identity > $L/score_identity.log 2>&1 \
  || { tail -n 40 $L/score_identity.log; echo "CHAIN_FAILED identity mismatch"; exit 1; }
echo "identity pass $(date '+%F %T')"
fi
[ "$MODE" = identity ] && exit 0
[ -f experiments/evidence/p110-e1/identity.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('experiments/evidence/p110-e1/identity.json'))['pass'] else 1)" \
  || { echo "CHAIN_FAILED identity が未通過"; exit 1; }

# --- 段 1 本走り (3 lane) ---
lane P:mm2a P:mm2jnp & a=$!; sleep 20
lane delta:mm2a delta:mm2jnp & b=$!; sleep 20
lane delta:mm2a_tims300 delta:jnpc1_68 & c=$!
fail=0
wait $a || fail=1; wait $b || fail=1; wait $c || fail=1
[ $fail = 0 ] || { echo "CHAIN_FAILED main runs"; exit 1; }
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p110_score.py --stage main > $L/score_main.log 2>&1 \
  || { tail -n 40 $L/score_main.log; echo "CHAIN_FAILED score"; exit 1; }
tail -n 5 $L/score_main.log
echo "p110 e1 DONE $(date '+%F %T')"
