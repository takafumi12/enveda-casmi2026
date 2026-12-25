#!/usr/bin/env bash
# PROP-134 段 2 (d): h_c1 の 2 版 (R95x = δ の学習の問い、写しを除かない = 旧 H′ の学習の問い) を up1 で → H′ の identity → H′ を up1 で (a_out)。
# R95x の h_c1 (p117_feat --up1 --lanes h_c1 --c1-dedup r95x --out p134/feat117) は先に別に起動済みなら、その meta_h_c1.json を待つ。
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-hprime data/processed/p134/logs/hprime.log -- bash scripts/p134/hprime_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
P=$(realpath data)/processed/p134
export P116_WORK=$P/libwork
echo "=== $(date '+%F %T') p134-hprime start"
if [ ! -s $P/feat117_hc1raw/meta_h_c1.json ]; then
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --up1 --lanes h_c1 --out $P/feat117_hc1raw \
    > $P/logs/feat117_hc1raw.log 2>&1 || { tail -n 8 $P/logs/feat117_hc1raw.log | cut -c1-400; echo "CHAIN_FAILED: h_c1 raw"; exit 1; }
fi
grep -a "不成立\|候補 0 件\|done {" $P/logs/feat117_hc1raw.log | cut -c1-300
echo "=== $(date '+%F %T') h_c1 raw ok"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/hprime.py --mode identity > $P/logs/hprime_id.log 2>&1 \
  || { tail -n 8 $P/logs/hprime_id.log | cut -c1-400; echo "CHAIN_FAILED: H′ identity"; exit 1; }
grep -a "identity\|T fit" $P/logs/hprime_id.log | cut -c1-300
echo "=== $(date '+%F %T') identity ok"
for i in $(seq 1 90); do [ -s $P/feat117/meta_h_c1.json ] && break; sleep 60; done
[ -s $P/feat117/meta_h_c1.json ] || { tail -n 8 $P/logs/feat117_hc1.log | cut -c1-400; echo "CHAIN_FAILED: R95x の h_c1 が無い"; exit 1; }
grep -a "不成立\|候補 0 件\|done {" $P/logs/feat117_hc1.log | cut -c1-300
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/hprime.py --mode run > $P/logs/hprime_run.log 2>&1 \
  || { tail -n 8 $P/logs/hprime_run.log | cut -c1-400; echo "CHAIN_FAILED: H′ run"; exit 1; }
grep -a "T fit\|lane \|H \|done" $P/logs/hprime_run.log | cut -c1-400
echo "=== $(date '+%F %T') p134-hprime DONE"
