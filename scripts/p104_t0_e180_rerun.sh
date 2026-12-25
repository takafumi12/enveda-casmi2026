#!/usr/bin/env bash
# PROP-104 段 0 T0 の e180_400 の再走 (p104_t0_chain.sh の e180_400 lane の直し)。
# 1 回目 (10-27 08:57) は cell 27 (PROP-062 の健全性) の 'hidden で GL の届く分子が半数未満' で落ちた。
#   原因 = panel の性質: E180 は real [M+H]+ を持つ分子が 96/400 (GLACIER は [M+H]+ だけ、log 'v29 GLACIER [M+H]+ only: molecules 96 of 400')。
#   hidden の閾値 (半数) は test に [M+H]+ が多い前提。配線の失敗ではない (GL は 96/96 を採点、cell 26 の XF も status ok)。
#   基準の p103 smoke の e180_400 は cell 11 で止めていて、全セルを e180 で通したのはこれが初 (比べる走行は無い)。
# 直し: cell 27 の同じ失敗 (repr 完全一致) だけ記録して続ける (--soft)。cell 32 (段の健全性、記録だけ) も panel の性質で外れる
#   (ICE の採点済み 107/400 < 0.9 — jnp_c1 と同じ型) ので cell 31 (stereo 除去 = 最終の submission.csv) の後で止める。
#   採点の経路は cell 31 までで不変。1 回目の dir は e180_400_fail1 に残す。
#   CASMI_OWNER=PROP-104 nohup scripts/notify_run.sh p104-t0e data/processed/p104/logs/t0e.log -- scripts/p104_t0_e180_rerun.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p104
T0=$D/t0; L=$D/logs
PS=$(realpath data)/processed/p103/s3/psmoke
H10='# all molecules -> base lists'
H27='# [PROP-062 追加] 式をまたぐ GLACIER の健全性'
E27="AssertionError(['hidden で GL の届く分子が半数未満'])"
H31='# [PROP-026 追加] 採点経路の唯一の改変'
CAPS=(--capture '# --- CLAW FIX' --capture '# [PROP-033 置換 A+p4' --capture '# [PROP-042 置換: cell 19' --capture '# [PROP-062 追加 (採点経路)]' --capture '# [PROP-068 追加 (採点経路)]')
test -s $T0/nb_inj.ipynb
if [ -d $T0/e180_400 ] && ! python3 -c "import json,sys;sys.exit(0 if json.load(open('$T0/e180_400/run.json'))['ok'] else 1)"; then
  [ -e $T0/e180_400_fail1 ] || { mv $T0/e180_400 $T0/e180_400_fail1; cp $L/t0_e180_400.log $T0/e180_400_fail1/t0_e180_400.log; }
fi
[ -d $T0/e180_400 ] && { echo "e180_400 は ok 済み"; exit 0; }
G=""; for k in $(seq 1 240); do G=$(scripts/gpu_pick.sh 2>/dev/null) && break; sleep 60; done
[ -n "$G" ] || { echo "GPU が空かない"; exit 1; }
echo "=== $(date '+%F %T') e180_400 rerun (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $T0/nb_inj.ipynb \
  --comp data/processed/p033/panels/e180_400 --work $T0/e180_400 --inject "$H10=$PS/e180_400/capture/cell10.pkl" "${CAPS[@]}" \
  --soft "$H27=$E27" --stop-after "$H31" > $L/t0_e180_400.log 2>&1 || true
python3 -c "import json,sys;d=json.load(open('$T0/e180_400/run.json'));print('e180_400 ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)), d.get('soft_fail'));sys.exit(0 if d['ok'] else 1)"
test -s $T0/e180_400/kroot/kaggle/working/submission.csv
echo "=== $(date '+%F %T') p104-t0e DONE"
