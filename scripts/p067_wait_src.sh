#!/usr/bin/env bash
# PROP-067: casmi26-p067-src の Web の GPU 版 (v2 以降) の終端を待ち、log で 7 つの HEALTH_OK ([casmi]・[p042]・[p059]・[p060]・[p062]・[p068]・[p067]) を確かめる (p068_wait_src.sh の写し)。
#   usage: bash scripts/p067_wait_src.sh '<v1 の lastRunTime>'   (chain は scripts/p067_commit_chain.sh)
# log が取れない (429) ときは health の json だけを 1 ページで取り直し、それでも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p067-src; EV=experiments/evidence/p067-commit
AFTER=${1:?v1 の lastRunTime を渡す}
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
if [ ! -s "$L" ] || [ ! -s "$EV/p067_health.json" ]; then
  sleep 300
  scripts/kg.sh kernels output "$KID" -p "$EV" --page-size 200 \
    --file-pattern '^(p067_health\.json|p068_health\.json|p062_health\.json|p060_health\.json|p059_health\.json|p042_health\.json|casmi_health\.json|run_manifest\.json)$' || true
fi
TAGS="casmi p042 p059 p060 p062 p068 p067"; ok=1; line=""
for t in $TAGS; do
  if [ -s "$L" ]; then grep -q "\[$t\] HEALTH_OK" "$L" && v=1 || v=0
  else [ -s "$EV/${t}_health.json" ] && v=1 || v=0; fi
  line="$line $t=$v"; [ $v -eq 1 ] || ok=0
done
[ -s "$L" ] && grep -oE "\[p067\] HEALTH[^\"]{0,400}" "$L" | head -2
echo "HEALTH_OK:$line"
[ $ok -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-067 attack glacier-ft)"
