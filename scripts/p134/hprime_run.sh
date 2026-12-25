#!/usr/bin/env bash
# PROP-134 段 2 (d) の H′ run だけ (11-08、hprime_chain.sh の写しを除かない h_c1・identity は通過済み)。H3 の J の key を excl_keys で数える直しの後
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-hprime2 data/processed/p134/logs/hprime2.log -- bash scripts/p134/hprime_run.sh &
set -uo pipefail
cd "$(dirname "$0")/../.."
P=$(realpath data)/processed/p134
export P116_WORK=$P/libwork
echo "=== $(date '+%F %T') p134-hprime2 start"
[ -s $P/feat117/meta_h_c1.json ] && [ -s $P/feat117_hc1raw/meta_h_c1.json ] || { echo "CHAIN_FAILED: h_c1 の表が無い"; exit 1; }
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/hprime.py --mode run > $P/logs/hprime_run.log 2>&1 \
  || { tail -n 8 $P/logs/hprime_run.log | cut -c1-400; echo "CHAIN_FAILED: H′ run"; exit 1; }
grep -a "T fit\|lane \|H \|done" $P/logs/hprime_run.log | cut -c1-400
echo "=== $(date '+%F %T') p134-hprime2 DONE"
