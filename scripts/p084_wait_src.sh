#!/usr/bin/env bash
# PROP-084: casmi26-p084-src の Web の GPU 版 (v2 以降) の終端を待ち、log で 8 つの HEALTH_OK ([casmi]・[p042]・[p059]・[p060]・[p062]・[p068]・[p070]・[p071])
# と [p071] BIO_OK・[p084] PCL_OK を確かめる (p071_wait_src.sh の写し、[p084] PCL_OK を足す)。
#   usage: bash scripts/p084_wait_src.sh '<v1 の lastRunTime>'   (chain は scripts/p084_commit_chain.sh)
# log が取れない (429) ときは health の json だけを 1 ページで取り直し、それでも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p084-src; EV=experiments/evidence/p084-commit
AFTER=${1:?v1 の lastRunTime を渡す}
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
if [ ! -s "$L" ] || [ ! -s "$EV/p071_health.json" ]; then
  sleep 300
  scripts/kg.sh kernels output "$KID" -p "$EV" --page-size 200 \
    --file-pattern '^(p071_health\.json|p070_health\.json|p068_health\.json|p062_health\.json|p060_health\.json|p059_health\.json|p042_health\.json|casmi_health\.json|p084_health\.json|run_manifest\.json)$' || true
fi
TAGS="casmi p042 p059 p060 p062 p068 p070 p071"; ok=1; line=""
for t in $TAGS; do
  if [ -s "$L" ]; then grep -q "\[$t\] HEALTH_OK" "$L" && v=1 || v=0
  else [ -s "$EV/${t}_health.json" ] && v=1 || v=0; fi
  line="$line $t=$v"; [ $v -eq 1 ] || ok=0
done
if [ -s "$L" ]; then grep -q "\[p071\] BIO_OK" "$L" && b=1 || b=0; line="$line p071_bio=$b"; [ $b -eq 1 ] || ok=0
  grep -q "\[p084\] PCL_OK" "$L" && c=1 || c=0; line="$line p084_pcl=$c"; [ $c -eq 1 ] || ok=0
else line="$line p084_pcl=?(log 無し)"; ok=0; fi
[ -s "$L" ] && grep -oE "\[p0(71|84)\] (BIO|HEALTH|PCL)[^\"]{0,400}" "$L" | head -3
echo "HEALTH_OK:$line"
[ $ok -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-084 attack pubchemlite)"
