#!/usr/bin/env bash
# PROP-111 段 1 → (S1 を通れば) 段 2b の GPU 走り。各走り = δ′ の提出 NB の engine 1 だけの写し (scripts/p111_e1_nb.py) を p103_s3_nbrun で、
# cell 10 の後の書き出しセルで止める。段 1 = mm2a・mm2a_tims300 を 2 lane 並走 → p111_score --stage g1 (exit 10 = S1 で止まる、B は走らせない)
# → 段 2b = mm2b_k0・mm2b_k1 を 2 lane 並走。
# usage: CASMI_OWNER=PROP-111 nohup scripts/notify_run.sh p111-g1 data/processed/p111/logs/chain.log -- bash scripts/p111_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p111/logs; E=data/processed/p111/e1/dprime; NB=data/processed/p111/nb/dprime_e1.ipynb
HS='# [p111 書き出し]'
mkdir -p $L $E

run() {  # panel_dir
  local pd=$1 name w G="" t
  name=$(basename $pd); w=$E/$name
  if [ -f $w/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$w/run.json'))['ok'] else 1)"; then echo "skip $name"; return 0; fi
  rm -rf $w; mkdir -p $w
  for t in $(seq 1 40); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; G=""; sleep 30; done
  [ -n "$G" ] || { echo "GPU の空きが無い ($name)"; return 1; }
  echo "=== $(date '+%F %T') dprime $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $NB \
    --comp $pd --work $w --stop-after "$HS" > $L/e1_$name.log 2>&1 || true
  python3 -c "import json,sys;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)));sys.exit(0 if d['ok'] else 1)"
}

run data/processed/p110/panels/mm2a & a=$!; sleep 30
run data/processed/p110/panels/mm2a_tims300 & b=$!
fail=0; wait $a || fail=1; wait $b || fail=1
[ $fail = 0 ] || { echo "CHAIN_FAILED stage1 runs"; exit 1; }
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p111_score.py --stage g1 > $L/score_g1.log 2>&1; rc=$?
tail -n 4 $L/score_g1.log
if [ $rc = 10 ]; then echo "p111 S1 STOP (B は走らせない) $(date '+%F %T')"; exit 0; fi
[ $rc = 0 ] || { echo "CHAIN_FAILED g1 score rc=$rc"; exit 1; }

run data/processed/p111/panels/mm2b_k0 & a=$!; sleep 30
run data/processed/p111/panels/mm2b_k1 & b=$!
fail=0; wait $a || fail=1; wait $b || fail=1
[ $fail = 0 ] || { echo "CHAIN_FAILED stage2b runs"; exit 1; }
echo "p111 chain DONE (S1 PASS、B 2 draw 済み) $(date '+%F %T')"
