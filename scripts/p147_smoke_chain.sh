#!/usr/bin/env bash
# PROP-147 段 4 の smoke (欄 1 本、env P147_K = p147b2|p147b2o|p147b3n|p147b3c|p147ap): 共通の器 scripts/smoke_lib.sh で、提出物そのもの
# (scripts/p147/make_nb.py の NB casmi26-<欄>-src × scripts/p147/lb_dataset.py の木、ap は casmi26-p136d-c のまま。上流は δ_R と同じ v5 の 4 本 +
# casmi26-p121-a + casmi26-p125-c + R_s の役の木 casmi26-p136-rs、scripts/p147/nbrun.py) を回す。
#   区画: visible → fault (C の木の故障注入、δ の load で止まる) → panel 2 lane (mm2a_0・mm2a_1、hidden の分岐を通す。δ_R の smoke と同じ区画)
#   答えの一致 (器の smk_match、既定の線 W′): 全区画の参照 = δ_R の smoke (data/processed/p136/smoke_d/<区画>)。A の表・engine 2・PubChem の list だけ
#     (C の list は替わる)
#   usable: scripts/p147/usable.py (δ_R の Rs_d の線 + 欄の θ・kernel・stk / pop の健全性・soft で通したセル 0・cell 50 の submission.csv の move)
#   最後 (smk_final): scripts/p147/smoke_final.py <欄> (δ_R との答えの差・発火・時間)。5 欄の後の --cross は scripts/p147/s4_smoke_all.sh
# 5 欄の順の起動は scripts/p147/s4_smoke_all.sh (tag p147-smoke)
cd "$(dirname "$0")/.." || exit 1
: "${P147_K:?P147_K (欄) を設定する}"
export P147_K
SMK_PROP=147
SMK_PARALLEL_FREE=2
D136=$(realpath data)/processed/p136
SMK_D=$(realpath data)/processed/p147
SMK_SM=$SMK_D/smoke/$P147_K
SMK_L=$SMK_D/logs/smoke/$P147_K
SMK_EV=experiments/evidence/p147-smoke/$P147_K
mkdir -p "$SMK_EV"
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NB=$KP/casmi26-$P147_K-src/casmi26-$P147_K.ipynb
case $P147_K in p147b2|p147b2o) DSN=casmi26-p147b2-c ;; p147b3n) DSN=casmi26-p147b3n-c ;; p147b3c) DSN=casmi26-p147b3c-c ;; p147ap) DSN=casmi26-p136d-c ;; *) echo "CHAIN_FAILED: P147_K $P147_K"; exit 2 ;; esac
SMK_VISIBLE="visible"
SMK_LANES="mm2a_0 mm2a_1"
SMK_NBRUN_PY=scripts/p147/nbrun.py
SMK_UPLOAD_TREES="$KA/$DSN/$DSN $KA/casmi26-p136-rs/casmi26-p136-rs"
SMK_FAULT_MSG="$DSN のファイルが MANIFEST と違う"
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT33="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT33")
SMK_MATCH_ARGS=(--no-default-pat --pat 'p121/A.parquet' --pat 'eng_lists*.json' --pat 'pc_lists*.json')
SMK_REF_D=$D136/smoke_d
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p147/usable.py "$w" --sha "$(smk_sha "$nb")" "$@"
}
smk_ref() {   # 全区画を δ_R の smoke と比べる
  [ -f "$SMK_REF_D/$1/run.json" ] && echo "$SMK_REF_D/$1"; return 0
}
smk_final() {
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p147/smoke_final.py "$P147_K"
}
smk_main
