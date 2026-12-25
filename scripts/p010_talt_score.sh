#!/usr/bin/env bash
# PROP-010: p010_m1_chain.sh の 5. (T-alt の採点) だけを走らせる (chain の 1-4 の成果物を再利用)
set -euo pipefail
cd "$(dirname "$0")/.."
P=data/processed/p010
for v in natural cap30; do
  for m in m1 m1pc; do
    scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p010_score.py --mode $m --feat t0:$P/m1b/talt \
      --queries $P/talt/queries.parquet --booster-dir $P/ranker_$v --pool-dir $P/pool_m1b --sets T-alt --out $P/talt_${m}_$v
  done
done
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p010_talt_eval.py --out experiments/evidence/p010-g1/talt_eval.json
echo "DONE p010-talt-score"
