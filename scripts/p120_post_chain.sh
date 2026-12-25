#!/usr/bin/env bash
# PROP-120: J-c1np の glice・残りの frag (p120-jcfrag) の終わりを待ち、特徴の器 (残り 10 lane) → 規則の凍結 (p120_fit --stage rule) を回す。
# usage: nohup scripts/notify_run.sh p120-post <log> -- bash scripts/p120_post_chain.sh <jcfrag の PID>... &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
for P in "$@"; do while kill -0 "$P" 2>/dev/null; do sleep 30; done; done
for L in rest_0 rest_1 rest_2 jnp_c1 mm2a_0 mm2a_1 mm2a_2 h h_c1 j_c1np; do
  test -f "data/processed/p120/frag/$L.json" || { echo "frag $L が無い (p120-jcfrag の失敗)"; exit 1; }
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_feat.py --lanes rest_0,rest_1,rest_2,jnp_c1,mm2a_0,mm2a_1,mm2a_2,h,h_c1,j_c1np || exit $?
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p120_fit.py --stage rule || exit $?
echo "p120 post chain done"
