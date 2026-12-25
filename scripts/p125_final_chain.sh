#!/usr/bin/env bash
# PROP-125 rules_add5 P1: lines を焼いた後の NB (= push するバイト列そのもの) で回し直す。p125_smoke_chain.sh の型。
#   前提: experiments/evidence/p125-smoke/lines.json → scripts/p125_make_nb.py で make_nb.json の push_ready = true
#   fault (b、故障注入の木、load のセルで止まる = S5) → visible (b、12 分子・全セル) → e180_400 を b・d 各 1 本 (hidden の分岐、P125_ALLOW_NOLINES なし)
#   push の条件 = 4 本とも期待どおり (fault は MANIFEST の assert、他は HEALTH_OK) かつ run.json の nb_sha256 == make_nb.json の out_sha
#   出力: data/processed/p125/final/<run>/、experiments/evidence/p125-smoke/final.json
#   CASMI_OWNER=PROP-125 nohup scripts/notify_run.sh p125-final data/processed/p125/logs/final.log -- bash scripts/p125_final_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
D=$(realpath data)/processed/p125; FD=$D/final; L=$D/logs; mkdir -p $FD $L
KP=$(realpath data)/processed/kaggle_push
NBB=$KP/casmi26-p125b-src/casmi26-p125b.ipynb
NBD=$KP/casmi26-p125d-src/casmi26-p125d.ipynb
HL='# [PROP-125] C の Dataset と腕'
H15='# [PROP-033 置換 A+p4'
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
python3 - <<'PY' || { echo "CHAIN_FAILED: push_ready でないか NB の sha が make_nb と違う"; exit 2; }
import json, hashlib
d = json.load(open('experiments/evidence/p125-smoke/make_nb.json'))
assert d['push_ready'] is True and d['lines'] and all(d['lines'].get(k) is not None for k in ('cov_miss_gl', 'cov_miss_ice', 'flat_frac', 'pc_window_miss')), 'push_ready でない'
for k in ('b', 'd'):
    assert hashlib.sha256(open(d['kernels'][k]['out'], 'rb').read()).hexdigest() == d['kernels'][k]['out_sha'], k
PY
# [rules_add7 C3・rules_add8・rules_add9] smoke の NB (b 2a1f4486・d 1d3506d5) との差が {<cov125> の塊と cov= の 1 行・R12 の 2 行・P125_LINES = の 1 行・r3 の 1 行・add8 の 3 行 (_LK125 と pc の線)・add9 R7 の注の 1 行} に収まり、許す行の集合の sha256 が pin (R4) と一致
python3 scripts/p125_c3_check.py || { echo "CHAIN_FAILED: smoke の NB との差が許した行の外 (C3)"; exit 2; }
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name nb comp hidden [extra args...]
  local name=$1 nb=$2 comp=$3 hid=$4; shift 4
  local w=$FD/$name
  rm -rf $w
  local G; G=$(pick) || { echo "$name: GPU が 4 h 空かない"; return 1; }
  touch $CLAIM/$G 2>/dev/null || true
  echo "=== $(date '+%F %T') $name (GPU $G, NB $(sha256sum $nb | cut -c1-12), hidden ${hid:-0})"
  env KAGGLE_IS_COMPETITION_RERUN=$hid CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p125_nbrun.py "$@" --nb $nb --comp $comp --work $w > $L/final_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$w/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)))"
}
E180=$(realpath data)/processed/p033/panels/e180_400
RAW=$(realpath data)/raw
echo "=== $(date '+%F %T') p125-final start"
run fault $NBB $RAW "" --fault --stop-after "$HL"
run visible $NBB $RAW "" --capture "$H15"
( run e180_b $NBB $E180 1 --capture "$H15" --soft "$SOFT28" ) > $L/final_lane_b.log 2>&1 & P1=$!
( sleep 60; run e180_d $NBD $E180 1 --capture "$H15" --soft "$SOFT28" ) > $L/final_lane_d.log 2>&1 & P2=$!
wait $P1; wait $P2
cat $L/final_lane_b.log $L/final_lane_d.log
python3 - "$FD" "$L" <<'PY'
import json, os, subprocess, sys
FD, L = sys.argv[1:3]
mk = json.load(open('experiments/evidence/p125-smoke/make_nb.json'))
sha = {'b': mk['kernels']['b']['out_sha'], 'd': mk['kernels']['d']['out_sha']}
want = dict(fault='b', visible='b', e180_b='b', e180_d='d')
rep = dict(make_nb_push_ready=mk['push_ready'], lines=mk['lines'], runs={})
for n, k in want.items():
    w = os.path.join(FD, n)
    try:
        r = json.load(open(os.path.join(w, 'run.json')))
    except Exception as e:
        rep['runs'][n] = dict(pass_=False, why=f'run.json が無い {e!r}'); continue
    log = open(os.path.join(L, f'final_{n}.log'), errors='replace').read()
    sha_ok = r.get('nb_sha256') == sha[k]
    usable_why = None
    if n == 'fault':
        ok = 'casmi26-p125-c のファイルが MANIFEST と違う' in (r.get('error') or '')
    else:
        # [rules_add6 R13] HEALTH_OK に加え smoke と同じ usable (cells {37,38,39}・submission・cell 40 か panel の cell 40 の既知の型の落ち)。
        # レビューの文言 {37,39,40} は panel (e180) で必ず落ちる cell 40 を要求するので、p121 の usable の写しに直した
        uok = subprocess.run([sys.executable, 'scripts/p125_usable.py', w, '--sha', sha[k], '--why'], capture_output=True, text=True)   # [rules_add7 r4・C2]
        usable_why = uok.stdout.strip()
        ok = bool('[p125] HEALTH_OK' in log and uok.returncode == 0 and os.path.exists(os.path.join(w, 'kroot/kaggle/working/submission.csv')))
        if n == 'visible':
            ok = ok and r.get('ok') is True   # visible は cell 40 まで落ちずに走る
    fails = [ln[:400] for ln in log.splitlines() if ln.startswith('[p125] HEALTH_FAIL')]
    rep['runs'][n] = dict(kernel=k, nb_sha_ok=sha_ok, expected=ok, ok=r.get('ok'), error=(r.get('error') or '')[:300], secs=r.get('secs'),
                          health_fail=fails, usable=usable_why, pass_=bool(sha_ok and ok))
    print('[p125 final]', n, json.dumps(rep['runs'][n], ensure_ascii=False), flush=True)
rep['push_condition'] = all(v['pass_'] for v in rep['runs'].values())
json.dump(rep, open('experiments/evidence/p125-smoke/final.json', 'w'), indent=1, ensure_ascii=False)
print('[p125 final] push_condition', rep['push_condition'])
sys.exit(0 if rep['push_condition'] else 1)
PY
[ $? = 0 ] || { echo "CHAIN_FAILED: push の条件 (P1) が通らない"; exit 1; }
echo "=== $(date '+%F %T') p125 final DONE"
