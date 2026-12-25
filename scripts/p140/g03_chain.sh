#!/usr/bin/env bash
# PROP-140 段 0 G0-3 (CPU): 40k・single の z (base 40k = b40、Q_ps 40k = ps、各 2 seed の平均) で C の fz の列を作り直し、δ@up1 の形で
#   両腕を 8 seed 学び直して D_EV1 の paired 差 (ps − b40) を読む。
#   (1) p117_feat --up1 --alt-z: h・ev1 (--c1-dedup なし = p134/feat117 の 8 lane の走行と同じ) と h_c1 (--c1-dedup r95x = p134 の
#       meta_h_c1.json の走行と同じ、c1_dedup r95・r95x true) を並行。窓は今の z (p134/qz/*_up1.npz) のまま
#   (2) scripts/p140/g03.py --stage tables (p134/feat の行に腕の fz・rank_fz を写し、fz_z・fz_gap を p117_score の式で作り直す。
#       base の列で p134/feat を再現する identity を assert) → --stage fit (2 腕 × 8 seed) → --stage judge
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-g03 data/processed/p140/logs/g03_chain.log -- bash scripts/p140/g03_chain.sh &
# 完了: log 末尾の「p140-g03 完了」、experiments/evidence/p140-g03/g03.json。済んだ段は成果物で飛ばす
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; echo "🔴 g03_chain 失敗 (行 $LINENO、exit $rc): $BASH_COMMAND $(date +%T)"' ERR
P=$(realpath data)/processed
O=$P/p140/feat117; L=$P/p140/logs
mkdir -p $O $L
export P116_WORK=$P/p134/libwork
ALT='b40=p140/qz/{set}_base_s{seed}.npz,ps=p140/qz/{set}_ps_s{seed}.npz'
step() { local lg=$1; shift; local rc=0; "$@" > "$lg" 2>&1 || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 段の失敗 (exit $rc): $* → $lg の末尾:"; tail -n 25 "$lg"; fi; return $rc; }
waitp() { local rc=0; wait "$1" || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 背景の段の失敗 (pid $1、exit $rc) → $2 の末尾:"; tail -n 25 "$2"; fi; return $rc; }
echo "=== $(date '+%F %T') p140-g03 start"
pids=(); lgs=()
if [ ! -s $O/meta.json ]; then
  step $L/g03_feat_h_ev1.log env CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p117_feat.py --up1 \
    --lanes h,ev1 --out $O --alt-z "$ALT" &
  pids+=($!); lgs+=($L/g03_feat_h_ev1.log); sleep 60
fi
if [ ! -s $O/meta_h_c1.json ]; then
  step $L/g03_feat_hc1.log env CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p117_feat.py --up1 \
    --lanes h_c1 --c1-dedup r95x --out $O --alt-z "$ALT" &
  pids+=($!); lgs+=($L/g03_feat_hc1.log)
fi
for k in "${!pids[@]}"; do waitp "${pids[$k]}" "${lgs[$k]}"; done
test -s $O/meta.json && test -s $O/meta_h_c1.json
for a in b40 ps; do for l in h h_c1 ev1; do test -s $O/alt_$a/$l.parquet; done; done
grep -a "done {\|不成立\|候補 0 件" $L/g03_feat_h_ev1.log $L/g03_feat_hc1.log | cut -c1-300 || true
echo "=== $(date '+%F %T') feat117 ok"
step $L/g03_tables.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/g03.py --stage tables
grep -a "identity\|tables" $L/g03_tables.log | cut -c1-300 || true
step $L/g03_fit.log env CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/g03.py --stage fit
step $L/g03_judge.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/g03.py --stage judge
tail -n 15 $L/g03_judge.log
echo "p140-g03 完了 $(date +%T)"
