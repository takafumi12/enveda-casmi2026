#!/usr/bin/env bash
# PROP-067 §6.9 配線の確認: casmi26-p067w-src の Web の GPU 版 (v2 以降) の終端を待ち、log で 7 つの HEALTH_OK
# ([casmi]・[p042]・[p059]・[p060]・[p062]・[p068]・[p067])・[p067w] POST_OK と被覆率 (分子・候補とも ≥ 0.95)・公式との差 (変化した割合 > 0) を確かめる (p067_wait_src.sh の写し)。
#   usage: bash scripts/p067w_wait_src.sh '<v1 の lastRunTime>'   (chain は scripts/p067w_commit_chain.sh)
# log が取れない (429) ときは health の json だけを 1 ページで取り直し、それでも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p067w-src; EV=experiments/evidence/p067w-commit
AFTER=${1:?v1 の lastRunTime を渡す}
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
if [ ! -s "$L" ] || [ ! -s "$EV/p067_health.json" ]; then
  sleep 300
  scripts/kg.sh kernels output "$KID" -p "$EV" --page-size 200 \
    --file-pattern '^(p067w_post\.json|p067_health\.json|p068_health\.json|p062_health\.json|p060_health\.json|p059_health\.json|p042_health\.json|casmi_health\.json|run_manifest\.json)$' || true
fi
TAGS="casmi p042 p059 p060 p062 p068 p067"; ok=1; line=""
for t in $TAGS; do
  if [ -s "$L" ]; then grep -q "\[$t\] HEALTH_OK" "$L" && v=1 || v=0
  else [ -s "$EV/${t}_health.json" ] && v=1 || v=0; fi
  line="$line $t=$v"; [ $v -eq 1 ] || ok=0
done
if [ -s "$L" ]; then grep -q "\[p067w\] POST_OK" "$L" && b=1 || b=0; else [ -s "$EV/p067w_post.json" ] && b=1 || b=0; fi
line="$line p067w_post=$b"; [ $b -eq 1 ] || ok=0
[ -s "$L" ] && grep -oE "\[p067w\] (GL coverage|weights|split|unscored|vs_official|NOTE)[^\"]{0,300}" "$L" | head -8
# 被覆率は json で数値として確かめる (log の文字列の一致だけで通さない)
cov=$(python3 - "$EV/p067_health.json" <<'PY'
import json, sys
try:
    h = json.load(open(sys.argv[1]))
    m, c, v = h['gl_mol_frac'], h['gl_cand_frac'], h.get('vs_official') or {}
    fc = v.get('frac_changed', 0) if isinstance(v, dict) else 0
    print(f"mol={m} cand={c} n={h['gl_mols_scored']}/{h['n_gl_items']} vs_official_changed={fc} ok={int(m >= 0.95 and c >= 0.95 and fc > 0)}")
except Exception as e:
    print(f'p067_health.json が読めない {e!r} ok=0')
PY
)
echo "COVERAGE: $cov"
case "$cov" in *ok=1*) ;; *) ok=0;; esac
echo "HEALTH_OK:$line"
[ $ok -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-067 wiring check)"
