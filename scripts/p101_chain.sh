#!/usr/bin/env bash
# PROP-101: engine 2 の特徴 (4 comp) と E.main の list が揃うのを待ち、照合 → 学び直し → 採点を続ける (notify_run から起動)
set -euo pipefail
cd "$(dirname "$0")/.."
P=data/processed/p101
need="$P/jnp_c1/base/feats.pkl $P/jnp_c2/base/feats.pkl $P/jnp_c1/live/feats.pkl $P/jnp_c1/cosw/feats.pkl $P/jnp_c1/orig/eng_lists.json"
for i in $(seq 1 720); do
  ok=1; for f in $need; do [ -f "$f" ] || ok=0; done
  [ $ok = 1 ] && break
  if grep -l "Traceback" $P/*/*/runner.log 2>/dev/null; then echo "特徴の書き出しが落ちた"; exit 1; fi
  sleep 30
done
[ $ok = 1 ] || { echo "6 h 待っても揃わない"; exit 1; }
scripts/run_limited.sh --cores 8 .venv/bin/python -I scripts/p101_rowcheck.py
scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p101_e2.py --stage fit
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p101_e2.py --stage score
echo "p101 chain done"
