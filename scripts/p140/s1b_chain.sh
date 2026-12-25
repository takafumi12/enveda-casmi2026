#!/usr/bin/env bash
# PROP-140 段 1b (CPU): 腕 F (NPX の器、C の fz の 4 列だけ Q_ps up1 の z) の表 → 器の identity → 14 本の C → 判定 (p140-s1)。
#   前段 (済み): Q_ps up1 の z (scripts/p134/qz_up1.py --q-tag q_ps_up1 → data/processed/p140/qz_s1/、evidence p140-s1/qz_ps_up1.json)
#   (1) p117_feat --up1 --alt-z (idu1 = Q_up1 の z を別の z の口で = identity、qps = Q_ps up1 の 2 seed 平均 = 腕 F、qps7・qps17 = τ_Q):
#       h・ev1・h_c1 (--c1-dedup r95x)・守り 6 lane を 4 本並行、出力は p140/feat117_s1/{h,ev1,hc1,g}/ (meta.json が重ならないように)
#   (2) scripts/p140/s1.py --stage tables (identity (a)(b)(c) を assert) → --stage arm idu1 NPX_r1_h0 → --stage idcheck (p137 と全桁)
#   (3) 腕 F の 10 本 (qps の NPX_r{1,2,3,4,6}_h{0,1}) と τ_Q の 4 本 (qps7・qps17 の NPX_r1_h{0,1}) を 4 本ずつ並行 (各 16 コア)
#   (4) --stage judge → experiments/evidence/p140-s1/judge.json、遠い帯 (scripts/farband.py) → farband.json
#   python3 scripts/attention.py claim p140-s1b --owner PROP-140
#   CASMI_OWNER=PROP-140 nohup scripts/notify_run.sh p140-s1b data/processed/p140/logs/s1b_chain.log -- bash scripts/p140/s1b_chain.sh &
# 完了: log 末尾の「p140-s1b 完了」。失敗は「🔴」の行と段の log の末尾。済んだ段は成果物の有無で飛ばす (再起動できる)
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
trap 'rc=$?; echo "🔴 s1b_chain 失敗 (行 $LINENO、exit $rc): $BASH_COMMAND $(date +%T)"' ERR
P=$(realpath data)/processed
O=$P/p140/feat117_s1; L=$P/p140/logs; S=$P/p140/s1
EV=experiments/evidence/p140-s1
mkdir -p $O $L $S $EV
export P116_WORK=$P/p134/libwork
ALT='idu1=p134/qz/{set}_q_up1_s{seed}.npz,qps=p140/qz_s1/{set}_q_ps_up1_s{seed}.npz,qps7=p140/qz_s1/{set}_q_ps_up1_s7.npz,qps17=p140/qz_s1/{set}_q_ps_up1_s17.npz'
for st in h ev1 mm2a_0 mm2a_1 mm2a_2 mb32 e180_400 e180_rest1172; do test -s $P/p140/qz_s1/${st}_q_ps_up1_s7.npz && test -s $P/p140/qz_s1/${st}_q_ps_up1_s17.npz; done
step() { local lg=$1; shift; local rc=0; "$@" > "$lg" 2>&1 || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 段の失敗 (exit $rc): $* → $lg の末尾:"; tail -n 25 "$lg"; fi; return $rc; }
waitp() { local rc=0; wait "$1" || rc=$?
  if [ $rc -ne 0 ]; then echo "🔴 背景の段の失敗 (pid $1、exit $rc) → $2 の末尾:"; tail -n 25 "$2"; fi; return $rc; }
echo "=== $(date '+%F %T') p140-s1b start"
# ---- (1) feat117
pids=(); lgs=()
feat() {   # feat <dir> <cores> <lanes> [extra...]
  local d=$1 c=$2 ln=$3; shift 3
  local mf=$O/$d/meta.json; [ "$d" = hc1 ] && mf=$O/$d/meta_h_c1.json
  if [ -s $mf ]; then echo "feat117 $d 済み"; return 0; fi
  mkdir -p $O/$d
  step $L/s1b_feat_$d.log env CASMI_MAX_WORKERS=$c scripts/run_limited.sh --cores $c .venv_fwd/bin/python scripts/p117_feat.py --up1 \
    --lanes $ln --out $O/$d --alt-z "$ALT" "$@"
}
feat h 20 h & pids+=($!); lgs+=($L/s1b_feat_h.log); sleep 45
feat ev1 18 ev1 & pids+=($!); lgs+=($L/s1b_feat_ev1.log); sleep 45
feat hc1 10 h_c1 --c1-dedup r95x & pids+=($!); lgs+=($L/s1b_feat_hc1.log); sleep 45
feat g 16 mm2a_0,mm2a_1,mm2a_2,mb32,e180_400,e180_rest1172 & pids+=($!); lgs+=($L/s1b_feat_g.log)
for k in "${!pids[@]}"; do waitp "${pids[$k]}" "${lgs[$k]}"; done
grep -a "done {\|不成立\|候補 0 件" $L/s1b_feat_*.log | cut -c1-260 || true
echo "=== $(date '+%F %T') feat117 ok"
# ---- (2) tables・identity
if [ ! -s $EV/tables.json ]; then
  step $L/s1b_tables.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/s1.py --stage tables
fi
grep -a "identity\|学習の表\|tables" $L/s1b_tables.log | cut -c1-260 || true
arm() {   # arm <alt> <NAME>
  step $L/s1b_arm_$1_$2.log env CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/s1.py --stage arm --alt $1 --arm $2
}
arm idu1 NPX_r1_h0
step $L/s1b_idcheck.log env CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p140/s1.py --stage idcheck
tail -n 2 $L/s1b_idcheck.log
echo "=== $(date '+%F %T') identity ok"
# ---- (3) 14 本 (4 本ずつ並行)
JOBS=()
for r in r1 r2 r3 r4 r6; do for h in 0 1; do JOBS+=("qps NPX_${r}_h${h}"); done; done
for a in qps7 qps17; do for h in 0 1; do JOBS+=("$a NPX_r1_h${h}"); done; done
i=0
while [ $i -lt ${#JOBS[@]} ]; do
  pids=(); lgs=()
  for k in 0 1 2 3; do
    [ $((i + k)) -lt ${#JOBS[@]} ] || break
    set -- ${JOBS[$((i + k))]}
    arm $1 $2 & pids+=($!); lgs+=($L/s1b_arm_$1_$2.log); sleep 20
  done
  for k in "${!pids[@]}"; do waitp "${pids[$k]}" "${lgs[$k]}"; done
  i=$((i + 4))
  echo "=== $(date '+%F %T') 腕 $i/${#JOBS[@]}"
done
# ---- (4) 判定・遠い帯
if [ ! -s $EV/judge.json ]; then
  step $L/s1b_judge.log env CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/s1.py --stage judge
fi
grep -a "主\|judge.json" $L/s1b_judge.log | cut -c1-600 || true
V=$(.venv/bin/python -c "import json; print(json.load(open('$EV/judge.json'))['verdict'])")
SA=$(echo F_s{0..7} | tr ' ' ','); SB=$(echo base_s{0..7} | tr ' ' ',')
step $L/s1b_farband.log env CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/farband.py $S/ev1_s1.parquet F base \
  --verdict $V --seeds-a $SA --seeds-b $SB --json $EV/farband.json
tail -n 3 $L/s1b_farband.log
echo "p140-s1b 完了 $(date +%T)"
