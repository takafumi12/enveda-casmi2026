#!/usr/bin/env bash
# PROP-133 段 ④ の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの 2 本 (scripts/p133/lb_make_nb.py の出力 × scripts/p133/lb_dataset.py の木、
# 上流は v5 の 4 本 + casmi26-p121-a + casmi26-p125-c、scripts/p133/nbrun.py) を回す。
#   区画: visible (D_r3+守り、casmi26-p133d-src) と visible_a (A′+守り、casmi26-p133a-src) → fault (casmi26-p133d-c の故障注入、δ の load で止まる = S5)
#         → 6 lane (hidden の分岐、jnp_c1・e180_400・rest_0〜2・mb32) は D_r3+守り の NB で (2 本の NB の差は腕の文字列だけ = make_nb.json の E2)
#   答えの一致 (器の smk_match、既定の線 W′): 参照 = 130 の smoke (data/processed/p130/smoke、NB 19cb8a76 = LB 0.369 の提出物、visible は visible_g)。
#     C の重みで必ず変わる file (submission.csv・p128/lists.json・p128/info.parquet) と ctab の点の列 (s・r・p_*・raw_*) を外し、上流と ctab の特徴が一致すること
#   usable: scripts/p128_usable.py (NB の形は p130g と同じ) + p131_health の bad 0・mode pool + p128_health の腕・木・θ (smk_health)
#   最後 (smk_final): identity (scripts/p133/lb_identity.py、B2・G0・G3・E1・H・W・m5・S5・T、線は commit 済み)
#   CASMI_OWNER=PROP-133 nohup scripts/notify_run.sh p133-smoke data/processed/p133/logs/smoke.log -- bash scripts/p133_smoke_chain.sh &
SMK_PROP=133
KP=$(realpath data)/processed/kaggle_push
SMK_NB=$KP/casmi26-p133d-src/casmi26-p133d.ipynb
SMK_VISIBLE="visible visible_a=$KP/casmi26-p133a-src/casmi26-p133a.ipynb"
SMK_NBRUN_PY=scripts/p133/nbrun.py
SMK_USABLE_PY=scripts/p128_usable.py
SMK_UPLOAD_TREES="$(realpath data)/processed/kaggle_assets/casmi26-p133d-c $(realpath data)/processed/kaggle_assets/casmi26-p133a-c"
SMK_FAULT_MSG='casmi26-p133d-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SMK_LANE_ARGS=(--soft "# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])")
SMK_MATCH_ARGS=(--exclude 'submission.csv' --exclude 'p128/lists.json' --exclude 'p128/info.parquet' --ignore-cols '^(s|r|p_[0-9]+|raw_[0-9]+)$')
P130_SM=$(realpath data)/processed/p130/smoke
source "$(dirname "$0")/smoke_lib.sh"
smk_env() { case $1 in visible_a) echo P133_ARM=a ;; *) echo P133_ARM=d ;; esac; }
smk_health() {   # p131_health の bad 0・mode pool、p128_health の腕・木・θ が区画の NB の腕と同じ
  local x=d; case $1 in */visible_a) x=a ;; esac
  python3 -c "
import json, sys
w, x = sys.argv[1] + '/kroot/kaggle/working', sys.argv[2]
d = json.load(open(w + '/p131_health.json')); h = json.load(open(w + '/p128_health.json'))
ds = {v['x']: v for v in json.load(open('$SMK_EV/dataset.json'))}[x]
ok = d.get('bad') == [] and 'stats' in d and d.get('mode') == 'pool' and h.get('prop') == 'PROP-133' and h.get('arm') == ds['arm'] \
    and h.get('n_trees') == ds['n_trees'] and h.get('theta_on') == ds['theta'] and h.get('kernel') == 'g' and h.get('bad') == []
print('p131', d.get('mode'), d.get('bad'), '| p128', h.get('prop'), h.get('arm'), h.get('n_trees'), h.get('theta_on'), h.get('bad'))
sys.exit(0 if ok else 1)" "$1" "$x"
}
smk_ref() {   # 130 の smoke の同じ区画 (visible・visible_a は 130 の visible_g)
  local r=$P130_SM/$1; case $1 in visible*) r=$P130_SM/visible_g ;; esac
  [ -f "$r/run.json" ] && echo "$r"; return 0
}
smk_final() {
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p133/lb_identity.py || { echo "identity の線 ($SMK_EV/identity_summary.json)"; return 1; }
}
smk_main
