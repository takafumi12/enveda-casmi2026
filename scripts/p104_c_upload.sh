#!/usr/bin/env bash
# PROP-104 段 2 (c1027-C): identity 通過 (experiments/evidence/p104-s2/identity.json の verdict pass) の後に、assets の新しい版を
# Kaggle の private Dataset kanekotakafumi/casmi26-p103-assets の新しい version として上げ、一覧で 9 本が無く PROVENANCE.md が有るのを確かめる。
# src の push・Web GPU・提出はしない (PROP-105 の ALPHA を待って束ねる)。δ′4 の提出 v2 は採点済みで Dataset の版の更新に影響されない。
#   CASMI_OWNER=PROP-104 nohup scripts/notify_run.sh p104-s2up data/processed/p104/logs/s2up.log -- bash scripts/p104_c_upload.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
A=$(realpath data)/processed/kaggle_assets/casmi26-p104c-assets/casmi26-p103-assets
DS=kanekotakafumi/casmi26-p103-assets
EV=experiments/evidence/p104-s2/upload; mkdir -p $EV
python3 -c "import json,sys;d=json.load(open('experiments/evidence/p104-s2/identity.json'));sys.exit(0 if d['verdict']=='pass' else 1)" || { echo "CHAIN_FAILED: identity が pass でない"; exit 2; }
python3 -c "import json,sys;d=json.load(open('experiments/evidence/p104-s2/assets_c.json'));sys.exit(0 if d['provenance'] else 1)" || { echo "CHAIN_FAILED: PROVENANCE.md が木に無い (p104_c_assets.py --provenance-only)"; exit 2; }
test -s $A/PROVENANCE.md && test -s $A/dataset-metadata.json || { echo "CHAIN_FAILED: 木が無い"; exit 2; }
n_pc=$(/usr/bin/find $A -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: __pycache__ が $n_pc"; exit 2; }
for f in casmi26-fpnet-full1/fpnet_full1.pt casmi26-v3-models/fpnet_0.pt casmi26-v3-models/fpnet_1.pt casmi26-v3-models/ranker_0.pkl \
         casmi26-v4b-models/fpnet_0.pt casmi26-v4b-models/fe_A.pt casmi26-v4b-models/fe_B.pt casmi26-v4b-models/fe_D.pt casmi26-v4b-models/ranker_v4b.pkl; do
  [ -e $A/$f ] && { echo "CHAIN_FAILED: 外したはずの $f がある"; exit 2; }
done
nloc=$(/usr/bin/find $A -type f ! -name dataset-metadata.json | wc -l)
echo "=== $(date '+%F %T') version $DS (手元の file $nloc)  disk: $(df -h / | tail -1 | awk '{print $4}')"
scripts/kg.sh datasets version -p $A --dir-mode zip -m "PROP-104 c1027-C: remove 9 unused third-party weight files; add PROVENANCE.md" > $EV/version.log 2>&1 \
  || { tail -n 20 $EV/version.log; echo "CHAIN_FAILED: version"; exit 3; }
tail -n 3 $EV/version.log
t0=$(date +%s)
while true; do
  sleep 120
  scripts/kg.sh datasets files $DS --page-size 200 > $EV/files.txt 2>&1
  if grep -q "PROVENANCE.md" $EV/files.txt && ! grep -q "fpnet_full1.pt\|fe_A.pt\|ranker_v4b.pkl" $EV/files.txt; then break; fi
  echo "$(date +%T) まだ新しい版が見えない: $(scripts/kg.sh datasets status $DS 2>&1 | tail -1)"
  [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "CHAIN_FAILED: 90 分で新しい版が見えない"; exit 4; }
done
nrem=$(grep -vc '^name\|^----\|Warning\|^$' $EV/files.txt)
echo "$(date +%T) 新しい版: 一覧の行 $nrem (手元の file $nloc、v1 は 194 行 = 全 file が展開されて見えた)"
scripts/kg.sh datasets status $DS 2>&1 | tail -1
echo "=== $(date '+%F %T') p104-s2up DONE"
