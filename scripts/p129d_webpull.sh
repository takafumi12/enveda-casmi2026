#!/bin/bash
# PROP-129 p129d-web-check: Web の casmi26-p129d-src の kroot と NB を取る (git 外)
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p129/web_d
KID=kanekotakafumi/casmi26-p129d-src
mkdir -p "$D/kroot" "$D/pull"
scripts/kg.sh kernels status "$KID" > "$D/status.txt"
cat "$D/status.txt"
scripts/kg.sh kernels pull "$KID" -p "$D/pull" -m > "$D/pull.log" 2>&1
scripts/kg.sh kernels output "$KID" -p "$D/kroot" --page-size 200 > "$D/output.log" 2>&1
find "$D/kroot" -name p129_health.json
echo "[p129d webpull] done"
