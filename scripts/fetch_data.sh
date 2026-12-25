#!/usr/bin/env bash
# コンペデータの取得 (ルール同意後に実行)。data/raw/ に展開し sha256 を記録する。
set -euo pipefail
cd "$(dirname "$0")/.."
C=enveda-CASMI26-molecule-id-mass-spectra
mkdir -p data/raw
scripts/kg.sh competitions download "$C" -p data/raw
cd data/raw
for z in *.zip; do [ -e "$z" ] && unzip -o -q "$z" && rm -f "$z"; done
sha256sum *.parquet *.csv | tee SHA256SUMS
