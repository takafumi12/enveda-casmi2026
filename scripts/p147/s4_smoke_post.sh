#!/usr/bin/env bash
# PROP-147 段 4 の smoke (p147-smoke、11-16) の後段を、addendum p147-rule-smk-a の規則 1〜4 で読む (smoke を回し直さない。数分)。
#   p147-smoke は 5 欄とも器の段 3 (答えの一致 W′) で CHAIN_FAILED、smk_final と --cross は走っていない。
#   欄ごと: 器の段 3 まで来た (= usable が全区画で通った) ことを欄の log で確かめる → scripts/p147/smoke_cause.py <欄> (規則 1〜3)
#           → scripts/p147/smoke_final.py <欄> (器の smk_final と同じ、final.json)
#   最後: scripts/p147/smoke_final.py --cross (規則 4、p147-rule-lb4 quota の (4))
#   規則を外れた欄は名前を出して rc 1 (その欄は配線の誤りとして直して smoke を回し直す)。完了 = 最後の行が "p147-smoke-post DONE"
#   起動: scripts/run_limited.sh --cores 2 bash scripts/p147/s4_smoke_post.sh > data/processed/p147/logs/smoke_post.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../.."
L=data/processed/p147/logs/smoke
PY=.venv/bin/python
KS="p147b2 p147b2o p147b3n p147b3c p147ap"
bad=""
for k in $KS; do
  grep -q '段 3: 最後の確認' $L/$k.log || { echo "$k: 器の段 3 に来ていない (usable か visible の一致で止まった) → 規則 4 の前提が無い"; bad="$bad $k"; continue; }
  if $PY scripts/p147/smoke_cause.py $k; then
    $PY scripts/p147/smoke_final.py $k || { echo "$k: smoke_final が落ちた"; bad="$bad $k"; }
  else
    echo "$k: 規則 1〜3 を通らない (experiments/evidence/p147-smoke/$k/mismatch_cause.json)"; bad="$bad $k"
  fi
done
[ -z "$bad" ] || { echo "$(date '+%F %T') CHAIN_FAILED: 規則 1〜3 か smoke_final を通らない欄:$bad"; exit 1; }
$PY scripts/p147/smoke_final.py --cross || { echo "$(date '+%F %T') CHAIN_FAILED: cross (規則 4)"; exit 1; }
echo "$(date '+%F %T') p147-smoke-post DONE"
