#!/usr/bin/env bash
# PROP-136 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p136/make_nb.py の NB × scripts/p136/e1_datasets.py の木、
# 上流は α_d の 5 本 = v5 の 4 本 + casmi26-p121-a、scripts/p136/nbrun.py) を腕ごとに回す。usage: bash scripts/p136_smoke_chain.sh O|P|Rs
#   O  (I1、push しない): α_d と同じ 5 本で、設定 E1CFG の 1 経路に作り直した cell 15 に O の重みと表を通す。区画は p121 の smoke と同じ
#      visible + 6 lane、答えの一致 (器の smk_match、既定の線 W′) の参照 = data/processed/p121/smoke の同じ区画。p121 の A の表と
#      engine 1 の list (p121/lists_c12.pkl・A.parquet) も比べる。fault は無い (upload する木が無い)
#   P  (検査 3、casmi26-p136p-src) / Rs (土台の腕、casmi26-p136a-src): visible → fault (役の木の stageB を壊した木で cell 15 の I2 の assert が
#      発火) → panel 6 lane (p136-repro (2) の読む層と記述の層: e180_400・mb32・mm2a_0〜2・jnp_c1。hidden の分岐も通す)。
#      lane の working/p121/lists_c12.pkl (engine 1 の list) は p136-repro (2) の 1 位の一致率に使う (器は消さない)
#   usable: scripts/p136/usable.py (線は smoke の前に決めた、PIN121 は使わない)
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-smoke-p data/processed/p136/logs/smoke_p.log -- bash scripts/p136_smoke_chain.sh P &
cd "$(dirname "$0")/.." || exit 1
ARM=${1:?usage: p136_smoke_chain.sh O|P|Rs}
case $ARM in O) a=o ;; P) a=p ;; Rs) a=a ;; *) echo "CHAIN_FAILED: 腕は O・P・Rs"; exit 2 ;; esac
export P136_SMK_ARM=$ARM
SMK_PROP=136
SMK_PARALLEL_FREE=1   # 3 本 (O・P・Rs) を空き GPU があれば並行で (各 chain は gpu_pick の予約で重ならない)
D136=$(realpath data)/processed/p136
SMK_SM=$D136/smoke_$a
SMK_L=$D136/logs/smoke_$a
SMK_EV=experiments/evidence/p136-smoke-$a
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NBRUN_PY=scripts/p136/nbrun.py
SOFT28="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT28")
mkdir -p "$SMK_EV"
cp experiments/evidence/p136-s0/make_nb.json "$SMK_EV/make_nb.json"
case $ARM in
  O)
    SMK_NB=$D136/nb/casmi26-p136o-src/casmi26-p136o.ipynb
    SMK_FAULT=none
    SMK_UPLOAD_TREES=none
    SMK_REF_SMOKE=$(realpath data)/processed/p121/smoke
    # lists_c12.pkl は answer_match では byte でしか比べられず、PC の key の挿入順 (pc_lists.json の完了順) で byte が変わる
    # (11-11 の 1 回目: 解くと == で一致、PC の key の順だけ違った) → pkl は scripts/p136/lists_match.py で解いて比べる (smk_after_visible・smk_final)
    SMK_MATCH_ARGS=(--pat 'p121/A.parquet')
    rm -f "$SMK_EV/dataset.json"
    ;;
  P|Rs)
    ds=$([ "$ARM" = P ] && echo casmi26-p136-p || echo casmi26-p136-rs)
    SMK_NB=$([ "$ARM" = P ] && echo "$KP/casmi26-p136p-src/casmi26-p136p.ipynb" || echo "$KP/casmi26-p136a-src/casmi26-p136a.ipynb")
    SMK_LANES="jnp_c1 e180_400 mm2a_0 mm2a_1 mm2a_2 mb32"
    SMK_UPLOAD_TREES="$KA/$ds/$ds $KA/casmi26-p121-a/casmi26-p121-a"
    SMK_FAULT_MSG='[p136] I2: fragnet_stageB の sha256 が凍結値と違う'
    SMK_FAULT_STOP='# v1 engine exactly as in v3.6 (FPNet A, EngineCfg(generate=True)) wrapped by V1FE (recording hooks + families)'
    scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p136/fault_tree.py "$([ "$ARM" = P ] && echo p || echo rs)" "$SMK_EV" \
      || { echo "CHAIN_FAILED: 故障注入の木"; exit 2; }
    ;;
esac
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p136/usable.py "$w" --sha "$(smk_sha "$nb")" --arm "$ARM" "$@"
}
p136_lists_match() {   # tag 区画...: O の I1 の一部、engine 1 の入口の list を解いて参照と比べる (dict の key の順は問わない、float は W′)
  local tag=$1; shift
  "$SMK_RUN_LIMITED" --cores 1 "$SMK_PY_CPU" scripts/p136/lists_match.py --ref-smoke "$SMK_REF_SMOKE" --new-smoke "$SM" \
    --out "$SMK_EV/lists_match_$tag.json" "$@"
}
smk_after_visible() { [ "$ARM" = O ] || return 0; p136_lists_match visible $(smk_vis_names); }
smk_final() {   # I2 の行と engine 1 の健全性を区画ごとに evidence へ (P・Rs)。O は答えの一致 + engine 1 の list の一致が I1
  [ "$ARM" = O ] && { p136_lists_match all $(smk_vis_names) $SMK_LANES; return; }
  python3 -c "
import json, os, re, sys
sm, ev, arm = sys.argv[1], sys.argv[2], sys.argv[3]
out = {}
for n in sorted(os.listdir(sm)):
    w = os.path.join(sm, n)
    if not os.path.isfile(os.path.join(w, 'run.json')):
        continue
    log = open(os.path.join(w, 'run.log'), errors='replace').read()
    i2 = sorted(set(re.findall(rf'^\[p136\] I2 {arm} (\S+) (\S+) ([0-9a-f]{{64}})', log, re.M)))
    i2L = sorted(set(re.findall(r'^\[p136\] I2 LOADED (\S+) ([0-9a-f]{64})', log, re.M)))
    e1p = os.path.join(w, 'kroot/kaggle/working/p136_e1.json')
    e1 = json.load(open(e1p)) if os.path.isfile(e1p) else None
    r = json.load(open(os.path.join(w, 'run.json')))
    out[n] = dict(ok=r.get('ok'), error=(r.get('error') or '')[:300], secs=round(r.get('secs', 0)), i2=i2, i2_loaded=i2L,
                  e1={k: e1.get(k) for k in ('bank', 'bank_type', 'views', 'fams', 'n_run', 'n_el0', 'n_el_nonzero', 'base_nonempty', 'bad')} if e1 else None)
json.dump(out, open(os.path.join(ev, 'i2_e1.json'), 'w'), indent=1, ensure_ascii=False, default=str)
bad = [n for n, v in out.items() if n != 'fault' and not v['i2']]
print('[p136 smk_final] 区画', len(out), '| I2 の行の無い区画', bad)
sys.exit(1 if bad else 0)" "$SM" "$SMK_EV" "$ARM"
}
smk_main
