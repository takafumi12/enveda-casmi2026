#!/usr/bin/env bash
# PROP-112 段 4 (1): identity 通過 (experiments/evidence/p112-smoke/identity.json の verdict pass) の後に、
#   own v2 (ranker 9c′・LICENSE-NOTICE) → kanekotakafumi/casmi26-p103-own の新しい version
#   assets v3 (PROVENANCE.md だけ差し替え) → kanekotakafumi/casmi26-p103-assets の新しい version
# を上げ、一覧で変えた file の size が手元と一致し、一覧の本数が手元と一致するまで待つ (p104_c_upload.sh の型)。
# 引数: own | assets (片方ずつ。p112_push_chain.sh が順に呼ぶ)
set -uo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=${TMPDIR:-/tmp}
which=$1
K=$(realpath data)/processed/kaggle_assets
EV=experiments/evidence/p112-smoke/upload; mkdir -p $EV
case $which in
  own)    A=$K/casmi26-p112-own/casmi26-p103-own; DS=kanekotakafumi/casmi26-p103-own; J=experiments/evidence/p112-smoke/own.json
          CHK="LICENSE-NOTICE.txt p103_p2nodv_s11.pkl MANIFEST.json"; MSG="PROP-112: engine-1 ranker trained on train rows + MultiMS2 (CC0); LICENSE-NOTICE updated" ;;
  assets) A=$K/casmi26-p112-assets/casmi26-p103-assets; DS=kanekotakafumi/casmi26-p103-assets; J=experiments/evidence/p112-smoke/assets.json
          CHK="PROVENANCE.md MANIFEST.json"; MSG="PROP-112: PROVENANCE.md updated (third-party versions/sha256, fp-models-v2 provenance, MultiMS2); no data file changed" ;;
  *) echo "CHAIN_FAILED: 引数は own|assets"; exit 2;;
esac
python3 -c "import json,sys;d=json.load(open('experiments/evidence/p112-smoke/identity.json'));sys.exit(0 if d['verdict']=='pass' else 1)" || { echo "CHAIN_FAILED: identity が pass でない"; exit 2; }
test -s $A/dataset-metadata.json || { echo "CHAIN_FAILED: 木が無い $A"; exit 2; }
# 木が段 2 の evidence の MANIFEST と同じか (smoke の後に書き換わっていないか)
python3 - $A $J <<'EOF' || { echo "CHAIN_FAILED: 木の MANIFEST.json の sha が evidence と違う"; exit 2; }
import hashlib, json, sys
a, j = sys.argv[1], json.load(open(sys.argv[2]))
s = hashlib.sha256(open(a + '/MANIFEST.json', 'rb').read()).hexdigest()
assert s == j['manifest_sha'], (s, j['manifest_sha'])
print('MANIFEST', s[:8], 'ok')
EOF
n_pc=$(/usr/bin/find $A -name __pycache__ | wc -l); [ "$n_pc" = 0 ] || { echo "CHAIN_FAILED: __pycache__ が $n_pc"; exit 2; }
nloc=$(/usr/bin/find $A -type f ! -name dataset-metadata.json | wc -l)
echo "=== $(date '+%F %T') version $DS (手元の file $nloc)  disk: $(df -h / | tail -1 | awk '{print $4}')"
scripts/kg.sh datasets version -p $A --dir-mode zip -m "$MSG" > $EV/version_$which.log 2>&1 \
  || { tail -n 20 $EV/version_$which.log; echo "CHAIN_FAILED: version $which"; exit 3; }
tail -n 3 $EV/version_$which.log
t0=$(date +%s)
while true; do
  sleep 120
  scripts/kg.sh datasets files $DS --page-size 200 > $EV/files_$which.txt 2>&1
  ok=1
  for f in $CHK; do
    sz=$(stat -c %s $A/$f)
    awk -v f="$f" -v s="$sz" '$1==f && $2==s {found=1} END {exit !found}' $EV/files_$which.txt || ok=0
  done
  [ $ok = 1 ] && break
  echo "$(date +%T) まだ新しい版が見えない: $(scripts/kg.sh datasets status $DS 2>&1 | tail -1)"
  [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "CHAIN_FAILED: 90 分で新しい版が見えない ($which)"; exit 4; }
done
nrem=$(grep -vc '^name\|^----\|Warning\|^$' $EV/files_$which.txt)
echo "$(date +%T) 新しい版 ($which): 一覧の行 $nrem / 手元の file $nloc、変えた file ($CHK) の size が手元と一致"
[ "$nrem" = "$nloc" ] || { echo "CHAIN_FAILED: 一覧の本数 $nrem が手元 $nloc と違う ($which)"; exit 5; }
echo "=== $(date '+%F %T') p112 upload $which DONE"
