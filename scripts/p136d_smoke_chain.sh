#!/usr/bin/env bash
# PROP-136 S3-6 の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (scripts/p136/lb_make_nb.py の NB casmi26-p136d-src × scripts/p136/lb_dataset.py の
# 木 casmi26-p136d-c、上流は v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + R_s の役の木 casmi26-p136-rs、scripts/p136/nbrun_d.py) を回す。
#   区画: visible → fault (casmi26-p136d-c の故障注入、δ の load で止まる) → panel 2 lane (mm2a_0・mm2a_1、hidden の分岐を通す。守りの発火の割合を
#     測る版 s3_5_skew の fire_s と並べる記述と、付加イオンの数が同点の問いの割合)
#   答えの一致 (器の smk_match、既定の線 W′): visible の参照 = α_d(R_s) の smoke (data/processed/p136/smoke_a/visible)。engine 1 の後の A の表・
#     engine 2・PubChem の list だけを比べる (δ の file は参照に無い。engine 1 の list p121/lists_c12.pkl は scripts/p136/lists_match.py で解いて比べる)
#   usable: scripts/p136/usable.py --arm Rs_d (δ の序数 40〜44 と p128_health の bad 空、線は smoke の前に決めた)
#   最後 (smk_final): scripts/p136/smoke_d_final.py (発火の割合・同点の割合・健全性、記述)
#   CASMI_OWNER=PROP-136 nohup scripts/notify_run.sh p136-smoke-d data/processed/p136/logs/smoke_d.log -- bash scripts/p136d_smoke_chain.sh &
cd "$(dirname "$0")/.." || exit 1
SMK_PROP=136
SMK_PARALLEL_FREE=2
D136=$(realpath data)/processed/p136
SMK_SM=$D136/smoke_d
SMK_L=$D136/logs/smoke_d
SMK_EV=experiments/evidence/p136-smoke-d
KP=$(realpath data)/processed/kaggle_push
KA=$(realpath data)/processed/kaggle_assets
SMK_NB=$KP/casmi26-p136d-src/casmi26-p136d.ipynb
SMK_VISIBLE="visible"
SMK_LANES="mm2a_0 mm2a_1"
SMK_NBRUN_PY=scripts/p136/nbrun_d.py
SMK_UPLOAD_TREES="$KA/casmi26-p136d-c/casmi26-p136d-c $KA/casmi26-p136-rs/casmi26-p136-rs"
SMK_FAULT_MSG='casmi26-p136d-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-128] δ の重み・注入の器・守りの Dataset'
SOFT33="# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])"
SMK_LANE_ARGS=(--soft "$SOFT33")
SMK_MATCH_ARGS=(--no-default-pat --pat 'p121/A.parquet' --pat 'eng_lists*.json' --pat 'pc_lists*.json')
SMK_REF_A=$D136/smoke_a
source "$(dirname "$0")/smoke_lib.sh"
smk_comp() {
  case $1 in
    mm2a_*) echo "$(realpath data)/processed/p111/judge/comp/$1" ;;
    *) smk_comp_std "$1" ;;
  esac
}
smk_usable() {   # <work> <nb> [--why]
  local w=$1 nb=$2; shift 2
  python3 scripts/p136/usable.py "$w" --sha "$(smk_sha "$nb")" --arm Rs_d "$@"
}
smk_ref() {   # visible だけ α_d(R_s) の smoke と比べる
  [ "$1" = visible ] && [ -f "$SMK_REF_A/visible/run.json" ] && echo "$SMK_REF_A/visible"; return 0
}
smk_after_visible() {   # engine 1 の入口の list (dict の key の順は問わない、float は W′)
  # BASE (engine 1 の ranker の list) だけ、付加イオンが同点の分子の不一致を通す (27 人目、11-12。1 回目の smoke の visible で
  # m_068354 = 3 種 2 本ずつの同点だけが違い、pool・A の表・ENG・PC は一致。engine 1 の max(set(adducts)) が PYTHONHASHSEED で替わる、
  # lists_match.py の docstring)。同点でない分子・ENG・PC はこれまでどおり厳密
  "$SMK_RUN_LIMITED" --cores 1 "$SMK_PY_CPU" scripts/p136/lists_match.py --ref-smoke "$SMK_REF_A" --new-smoke "$SM" \
    --tie-test "$SM/visible/kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet" --tie-parts BASE \
    --out "$SMK_EV/lists_match_visible.json" visible
}
smk_final() {
  local cj
  cj=$(printf '{"mm2a_0": "%s", "mm2a_1": "%s"}' "$(smk_comp mm2a_0)" "$(smk_comp mm2a_1)")
  "$SMK_RUN_LIMITED" --cores 2 "$SMK_PY_CPU" scripts/p136/smoke_d_final.py "$SM" "$cj"
}
smk_main
