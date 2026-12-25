#!/usr/bin/env bash
# PROP-105 段 1: δ′4 の NB (nb_inj、engine 1 live) を rest1172 の 3 分割と jnp_c1 で走らせて capture → 線 D の r0 の再生 (base の identity
# = NB の submission.csv) → 線 P の rest1172 r0 → GL2 の add (GPU 1 枚で順に) → r1 の再生。採点 (--stage judge) は別。
# 段 0 の add が GPU を先に取るよう、p_mb116 の add の出力を待ってから GPU を取る。notify_run.sh で起動 (tag p105-s1)。
set -uo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p105; L=$D/logs; S1=$D/s1; NBR=$S1/nb
NB=data/processed/p104/t0/nb_inj.ipynb
echo "5ddadd727b223b10dc02a0c6e3d6217df9225b094ea7c43ce9b8d43912a5d722  $NB" | sha256sum -c - || exit 2
CAP=(--capture '# all molecules -> base lists' --capture '# --- CLAW FIX' --capture '# [PROP-033 置換 A+p4' --capture '# [PROP-042 置換: cell 19'
     --capture '# [PROP-062 追加 (採点経路)]' --capture '# [PROP-068 追加 (採点経路)]')
SOFT_E=(--soft '# [PROP-062 追加] 式をまたぐ GLACIER の健全性' --soft-from data/processed/p104/t0/e180_400/run.json)
SOFT_J=(--soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json)
for i in $(seq 1 240); do [ -f $D/add/p_mb116/gl2_out.json ] && break; sleep 60; done
[ -f $D/add/p_mb116/gl2_out.json ] || { echo "段 0 の add が 4 h 終わらない"; exit 5; }
pick() { local g=""; for i in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo $g; return 0; }; sleep 120; done; return 1; }
lane() {  # name comp soft...
  local n=$1 c=$2; shift 2
  [ -f $NBR/$n/run.json ] && { echo "$n は run.json あり (飛ばす)"; return 0; }
  local g; g=$(pick) || { echo "$n: GPU が 8 h 空かない"; return 5; }
  echo "=== $(date '+%F %T') NB $n on GPU $g"
  CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $NB --comp $c \
    --work $NBR/$n "${CAP[@]}" "$@" > $L/s1_nb_$n.log 2>&1
}
# 線 P の rest1172 r0 (CPU、GPU 待ちと並べる)。再起動のときは済んだ段 (run.json・meta.json あり) を飛ばす (10-27 21:xx 再起動: r0 の相対 path を直した後)
( [ -f $D/replay_p/rest1172_r0/meta.json ] && { echo "線 P rest1172 r0 は meta.json あり (飛ばす)"; exit 3; }
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel e180_rest1172 --name rest1172_r0 > $L/p_rest_r0.log 2>&1 ) &
pP=$!
lane jnp_c1 data/processed/p093/diag/jnp_c1/comp "${SOFT_J[@]}" & q0=$!; sleep 30
lane rest_0 $S1/comp/rest_0 "${SOFT_E[@]}" & q1=$!; sleep 30
lane rest_1 $S1/comp/rest_1 "${SOFT_E[@]}" & q2=$!; sleep 30
lane rest_2 $S1/comp/rest_2 "${SOFT_E[@]}" & q3=$!
rc=0; for p in $q0 $q1 $q2 $q3; do wait $p || rc=$?; done
wait $pP; rP=$?
echo "=== $(date '+%F %T') NB の rc $rc / 線 P rest r0 の rc $rP"
grep -h "CHECK" $L/p_rest_r0.log | cut -c1-300
for n in jnp_c1 rest_0 rest_1 rest_2; do
  python3 -c "import json; r=json.load(open('$NBR/$n/run.json')); print('$n', 'ok', r['ok'], 'soft', [s['i'] for s in r.get('soft_fail', [])], 'err', str(r.get('error'))[:200], 'h', round(sum(c.get('secs', 0) for c in r['cells'])/3600, 2))"
  for c in 10 12 15 20 26 29; do test -f $NBR/$n/capture/cell$c.pkl || { echo "$n: capture cell$c が無い"; exit 6; }; done
  test -f $NBR/$n/kroot/kaggle/working/submission.csv || { echo "$n: submission.csv が無い"; exit 6; }
done
[ $rP -eq 0 ] || [ $rP -eq 3 ] || { echo "線 P rest1172 r0 が rc $rP"; exit $rP; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/replay_p/rest1172_r0/meta.json'))['check']['identity'] is True else 4)" || { echo "線 P rest1172 の identity が通らない"; exit 4; }
echo "=== $(date '+%F %T') 線 D の r0 の再生"
rd() {  # lane name gl2add...
  local n=$1 nm=$2; shift 2
  local c=$S1/comp/$n; [ $n = jnp_c1 ] && c=data/processed/p093/diag/jnp_c1/comp
  [ -f $D/replay_d/s1_${n}_$nm/meta.json ] && { echo "s1_${n}_$nm は meta.json あり (飛ばす)"; python3 -c "import json,sys; c=json.load(open('$D/replay_d/s1_${n}_$nm/meta.json'))['check']; sys.exit(3 if any(c['gl2_stop'].values()) else 0)"; return $?; }
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_replay_d.py --panel $n --name s1_${n}_$nm --root $NBR \
    --base-cell10 $NBR/$n/capture/cell10.pkl --comp $c "$@" > $L/d_s1_${n}_$nm.log 2>&1
}
ps=(); for n in jnp_c1 rest_0 rest_1 rest_2; do rd $n r0 & ps+=($!); done
rc=0; for p in "${ps[@]}"; do wait $p; r=$?; [ $r -eq 0 ] || [ $r -eq 3 ] || rc=$r; done
grep -h "CHECK" $L/d_s1_*_r0.log | cut -c1-300
[ $rc -eq 0 ] || { echo "線 D の r0 が止まった (rc $rc)"; exit $rc; }
for n in jnp_c1 rest_0 rest_1 rest_2; do
  python3 -c "import json,sys; c=json.load(open('$D/replay_d/s1_${n}_r0/meta.json'))['check']; sys.exit(0 if c['identity'] and all(c['miss_same'].values()) else 4)" || { echo "$n: identity か miss_same が通らない"; exit 4; }
done
echo "=== $(date '+%F %T') GL2 の add"
G=$(pick) || { echo "add: GPU が 8 h 空かない"; exit 5; }
for n in jnp_c1 rest_0 rest_1 rest_2; do
  c=$S1/comp/$n; [ $n = jnp_c1 ] && c=data/processed/p093/diag/jnp_c1/comp
  [ -f $D/add/d_s1_$n/gl2_out.json ] || CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_gl2add.py \
    --line D --panel $n --root $NBR --comp $c --need $D/replay_d/s1_${n}_r0/need.json --out $D/add/d_s1_$n || { echo "add d_s1_$n が落ちた"; exit 7; }
done
[ -f $D/add/p_rest1172/gl2_out.json ] || CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_gl2add.py \
  --line P --panel e180_rest1172 --need $D/replay_p/rest1172_r0/need.json --out $D/add/p_rest1172 || { echo "add p_rest1172 が落ちた"; exit 7; }
echo "=== $(date '+%F %T') r1 の再生"
ps=(); for n in jnp_c1 rest_0 rest_1 rest_2; do rd $n r1 --gl2add $D/add/d_s1_$n/gl2_out.json & ps+=($!); done
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel e180_rest1172 --name rest1172_r1 \
  --gl2add $D/add/p_rest1172/gl2_out.json > $L/p_rest_r1.log 2>&1 & ps+=($!)
rc=0; for p in "${ps[@]}"; do wait $p || rc=$?; done
grep -h "CHECK\|STOP" $L/d_s1_*_r1.log $L/p_rest_r1.log | cut -c1-400
[ $rc -eq 0 ] || { echo "r1 の再生が止まった (rc $rc)"; exit $rc; }
echo "=== $(date '+%F %T') p105-s1 DONE"
