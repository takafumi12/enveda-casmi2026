#!/usr/bin/env bash
# p099_ens_chain.sh (pid $1) の終わりを待ち、成功 (log に DONE) なら p099_ens2_chain.sh を続ける。
set -euo pipefail
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 60; done
grep -q "^=== .* DONE$" data/processed/p099/logs/ens_chain.log || { echo "ens chain が DONE で終わっていない"; exit 1; }
scripts/p099_ens2_chain.sh
