#!/usr/bin/env bash
# PROP-149 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p149/make_nb.py の NB casmi26-p149-src = δ_R の NB casmi26-p136d-src 版 2 の
# 段の健全性 (PROP-026) の前に P1 のセル 56 を足した物 = F1 版 (2026-11-15)。版 1 (末尾のセル 57) の出力は data/processed/p149/smoke に残す。Dataset 8 本は δ_R のまま) を回す。nbrun は scripts/p149/nbrun.py (δ_R の scripts/p136/nbrun_d.py をそのまま回し、
# panel の区画だけ段の健全性の既知の落ちを参照の smoke の文言と完全一致のときに許す。F1 版では P1 はその前に走る)。
#   区画: visible → fault (casmi26-p136d-c の故障注入、δ の load で止まる) → panel 2 lane (mm2a_0・mm2a_1)
#   答えの一致 (器の smk_match、既定の線 W′): 全区画の参照 = δ_R の smoke (data/processed/p136/smoke_d/<区画>、NB 87bea85b = この NB の土台)。
#     器の段 1・3 の一致は engine 2・PubChem の list だけ (submission.csv は P1 で替わる。δ_R の部分の submission は smk_final で submission_delta.csv と比べる)。
#     A の表 (p121/A.parquet) は smk_final で同じ W′ で比べ、不一致なら §6.2 の規則 1〜3 (scripts/p149/smoke_cause.py、版 1 の smoke の前に固定) を通るときだけ
#     上流の run ごとの揺れとして通す (規則 4 = smoke_final の (a)(b)(e))。版 1 では器の段 3 で止まり手で回したので、規則をそのまま chain に入れた
#   usable: scripts/p149/usable.py (δ_R の Rs_d の線 + P1 のセルの健全性 + 段の健全性の soft は panel だけ + soft の後ろに答えを書き換えるセルが無い)
#   最後 (smk_final): A の表の一致 → scripts/p149/smoke_final.py (δ_R の部分の一致・P1 の作り直し・規則の材料・mm2a の MRR・版 1 の NB の率との差)
#   CASMI_OWNER=PROP-149 nohup scripts/notify_run.sh p149-smoke2 data/processed/p149/logs/smoke2.log -- bash scripts/p149_smoke_chain.sh &
cd "$(dirname "$0")/.." || exit 1
SMK_PROP=149
SMK_PARALLEL_FREE=2
SMK_D=$(realpath data)/processed/p149
SMK_SM=$SMK_D/smoke2
SMK_L=$SMK_D/logs/smoke2
SMK_EV=experiments/evidence/p149-smoke2
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NB=$KP/casmi26-p149-src/casmi26-p149.ipynb
SMK_VISIBLE="visible"
SMK_LANES="mm2a_0 mm2a_1"
SMK_NBRUN_PY=scripts/p149/nbrun.py
SMK_UPLOAD_TREES="$KA/casmi26-p136d-c/casmi26-p136d-c $KA/casmi26-p136-rs/casmi26-p136-rs"
SMK_FAULT_MSG='casmi26-p136d-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT33="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT33")
SMK_MATCH_ARGS=(--no-default-pat --pat 'eng_lists*.json' --pat 'pc_lists*.json')
SMK_REF_D=$(realpath data)/processed/p136/smoke_d
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p149/usable.py "$w" --sha "$(smk_sha "$nb")" "$@"
}
smk_ref() {   # 全区画を δ_R の smoke と比べる
  [ -f "$SMK_REF_D/$1/run.json" ] && echo "$SMK_REF_D/$1"; return 0
}
smk_final() {
  local cj n rc args=()
  for n in $(smk_vis_names) $SMK_LANES; do args+=(--pair "$n" "$SMK_REF_D/$n" "$SM/$n"); done
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/smoke_answer_match.py "${args[@]}" --no-default-pat --pat 'p121/A.parquet' --out "$SMK_EV/answer_match_A.json"; rc=$?
  case $rc in
    0) echo "A の表: W′ で一致" ;;
    1) echo "A の表: W′ で不一致 → §6.2 の規則 1〜3 で切り分け"
       "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p149/smoke_cause.py p149/smoke2 p149-smoke2 || { echo "A の表の不一致が規則 1〜3 を通らない ($SMK_EV/mismatch_cause.json)"; return 1; } ;;
    *) echo "A の表の比べが読めない (rc $rc)"; return 1 ;;
  esac
  cj=$(printf '{"mm2a_0": "%s", "mm2a_1": "%s"}' "$(smk_comp mm2a_0)" "$(smk_comp mm2a_1)")
  P149_EV=p149-smoke2 "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p149/smoke_final.py "$SM" "$cj"
}
smk_main
