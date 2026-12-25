#!/usr/bin/env bash
# PROP-135 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p135/lb_make_nb.py の NB casmi26-p135-src × scripts/p135/lb_dataset.py の
# 木 casmi26-p135-c、上流は v5 の 4 本 + casmi26-p121-a + casmi26-p125-c、scripts/p135/nbrun.py) を回す。
#   区画 (論点 2 (a)): visible (C_a+守り) → fault (casmi26-p135-c の故障注入、δ の load で止まる = S5)。hidden の分岐 6 lane は回さない
#     (133 の smoke p133-smoke が casmi26-p133d の NB で回す。代表の鎖 d → a → 135 は make_nb.json の E2 型 2 本)
#   答えの一致 (器の smk_match、既定の線 W′): 参照 = 130 の smoke の visible_g。C の重みで必ず変わる file と ctab の点の列を外す (133 と同じ)
#   usable: scripts/p128_usable.py + p131_health の bad 0・mode pool + p128_health の腕・木・θ (smk_health)
#   最後 (smk_final): identity (scripts/p135/lb_identity.py、B2・G0・G3・E1・H・W・m5・S5・T、線は smoke の前に commit)
#   CASMI_OWNER=PROP-135 nohup scripts/notify_run.sh p135-smoke data/processed/p135/logs/smoke.log -- bash scripts/p135_smoke_chain.sh &
SMK_PROP=135
SMK_PARALLEL_FREE=1   # GPU は 1 枚だけ使う (visible と fault を GPU a で)。133 の smoke とは gpu_pick の予約で重ならない (司令の brief: 並行で進める)
KP=$(realpath data)/processed/kaggle_push
SMK_NB=$KP/casmi26-p135-src/casmi26-p135.ipynb
SMK_VISIBLE="visible"
SMK_LANES=" "   # 空白 1 つ = panel の区画なし (空だと器の既定の 6 区画になる)
SMK_NBRUN_PY=scripts/p135/nbrun.py
SMK_USABLE_PY=scripts/p128_usable.py
SMK_UPLOAD_TREES="$(realpath data)/processed/kaggle_assets/casmi26-p135-c"
SMK_FAULT_MSG='casmi26-p135-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SMK_MATCH_ARGS=(--exclude 'submission.csv' --exclude 'p128/lists.json' --exclude 'p128/info.parquet' --ignore-cols '^(s|r|p_[0-9]+|raw_[0-9]+)$')
P130_SM=$(realpath data)/processed/p130/smoke
source "$(dirname "$0")/smoke_lib.sh"
eval "$(declare -f smk_queue | sed '1s/^smk_queue/smk_queue_lib/')"
smk_queue() { if [ "$1" = lanes ] && [ "$#" -eq 1 ]; then echo "lanes: 無し (論点 2 (a))"; return 0; fi; smk_queue_lib "$@"; }
smk_health() {   # p131_health の bad 0・mode pool、p128_health の腕・木・θ が casmi26-p135-c と同じ
  python3 -c "
import json, sys
w = sys.argv[1] + '/kroot/kaggle/working'
d = json.load(open(w + '/p131_health.json')); h = json.load(open(w + '/p128_health.json'))
ds = json.load(open('$SMK_EV/dataset.json'))[0]
ok = d.get('bad') == [] and 'stats' in d and d.get('mode') == 'pool' and h.get('prop') == 'PROP-135' and h.get('arm') == ds['arm'] == 'C_a' \
    and h.get('n_trees') == ds['n_trees'] == 167 and h.get('theta_on') == ds['theta'] and h.get('kernel') == 'g' and h.get('bad') == []
print('p131', d.get('mode'), d.get('bad'), '| p128', h.get('prop'), h.get('arm'), h.get('n_trees'), h.get('theta_on'), h.get('bad'))
sys.exit(0 if ok else 1)" "$1"
}
smk_ref() {   # 130 の smoke の visible_g
  local r=$P130_SM/visible_g
  [ -f "$r/run.json" ] && echo "$r"; return 0
}
smk_final() {
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p135/lb_identity.py || { echo "identity の線 ($SMK_EV/identity_summary.json)"; return 1; }
}
smk_main
