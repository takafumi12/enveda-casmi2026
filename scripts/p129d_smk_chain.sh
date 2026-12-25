#!/usr/bin/env bash
# PROP-129 段 4 の LB (D+守り) の smoke: 共通の器 scripts/smoke_lib.sh で、提出物そのもの (casmi26-p129d-src の NB 34d71e83 = scripts/p129d_make_nb.py ×
# upload する木 casmi26-p129d-c、上流は v5 の 4 本 + casmi26-p121-a + casmi26-p125-c + 130 の casmi26-p130-c、scripts/p129d_nbrun.py) を回す。
#   区画: visible → fault (casmi26-p129d-c の故障注入、P129 の load で止まる = S5) → 6 lane (hidden の分岐、jnp_c1・e180_400・rest_0〜2・mb32)
#   答えの一致 (器の smk_match、既定の線 W′): 参照 = 130 の smoke (data/processed/p130/smoke、NB 19cb8a76 = LB 0.369 の提出物)。上流と p128/* (δ_J+守り) の
#     答えの file が一致すること (submission.csv は D で必ず変わるので外す)。p129 の I5 の代わり
#   usable: scripts/p129_usable.py (NB の形は 129 の版 2 と同じ) + p131_health の bad 0・mode pool
#   最後 (smk_final): identity (scripts/p129d_identity.py、I1〜I4・S5・T・腕) → T (scripts/p129d_t.py、線 8.5 h) → 帯 (scripts/p129d_band.py)
# 規則・線は experiments/evidence/submission-p129d-rule/rule.json (smoke の前に固定)
# file 名を *_smoke_chain.sh にしない: 器の smk_legacy_running が NNN < 133 の *_smoke_chain.sh を「器より前の chain」と見て自分自身を待つ (11-06 に踏んだ)
#   CASMI_OWNER=PROP-129 nohup scripts/notify_run.sh p129d-smoke data/processed/p129/logs_d/smoke.log -- bash scripts/p129d_smk_chain.sh &
SMK_PROP=129
SMK_SM=$(realpath data)/processed/p129/smoke_d
SMK_L=$(realpath data)/processed/p129/logs_d
SMK_EV=experiments/evidence/p129d-smoke
SMK_NB=$(realpath data)/processed/kaggle_push/casmi26-p129d-src/casmi26-p129d.ipynb
SMK_NBRUN_PY=scripts/p129d_nbrun.py
SMK_USABLE_PY=scripts/p129_usable.py
SMK_UPLOAD_TREES=$(realpath data)/processed/kaggle_assets/casmi26-p129d-c
SMK_FAULT_MSG='casmi26-p129d-c のファイルが MANIFEST と違う'
SMK_FAULT_STOP='# [PROP-129] 束の重み・RELX・守りの Dataset'
SMK_LANE_ARGS=(--soft "# [PROP-062 追加] 式をまたぐ GLACIER の健全性=AssertionError(['hidden で GL の届く分子が半数未満'])")
SMK_MATCH_ARGS=(--exclude 'submission.csv')
P130_SM=$(realpath data)/processed/p130/smoke
source "$(dirname "$0")/smoke_lib.sh"
smk_health() {   # p131_health の bad 0・mode pool (129 の版 2 の smoke chain の h131 と同じ)
  python3 -c "import json,sys;d=json.load(open('$1/kroot/kaggle/working/p131_health.json'));print('p131', d.get('mode'), d.get('bad'), d.get('recheck'));sys.exit(0 if d.get('bad')==[] and 'stats' in d and d.get('mode')=='pool' else 1)"
}
smk_ref() {   # 130 の smoke の同じ区画 (visible は 130 の visible_g)
  local r=$P130_SM/$1; [ "$1" = visible ] && r=$P130_SM/visible_g
  [ -f "$r/run.json" ] && echo "$r"; return 0
}
smk_final() {
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129d_identity.py || { echo "identity の線 ($SMK_EV/identity.json)"; return 1; }
  scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129d_t.py || { echo "T ($SMK_EV/t_smoke.json)"; return 1; }
  python3 -c "import json,sys;d=json.load(open('$SMK_EV/t_smoke.json'));print('T', d['T_max'], d['within_line']);sys.exit(0 if d['within_line']['v2'] else 1)" || { echo "T が線 8.5 h の外"; return 1; }
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129d_band.py || { echo "帯 (experiments/evidence/submission-p129d-rule/band.json)"; return 1; }
}
# 段 3 だけの再開 (11-07): 1 回目は rest_0 の p125/ctab.parquet の p_c_rel 1 行で答えの一致 (W′) が不一致になり止まった。
# W′ の結果 (answer_match_all.json) は緩めず残し、scripts/p129d_rest0_explain.py (E1〜E4: 揺れの列 lib_r が c_rel の木の閾値を
# またいだ 1 行・下流の答えは一致、を反実仮想で) が通ったときだけ smk_final (identity → T → 帯) へ進む。GPU は使わない
#   CASMI_OWNER=PROP-129 P129D_RESUME=final nohup scripts/notify_run.sh p129d-smk3 data/processed/p129/logs_d/smoke_resume.log -- bash scripts/p129d_smk_chain.sh &
if [ "${P129D_RESUME:-}" = final ]; then
  smk_log "段 3 の再開 (P129D_RESUME=final、smk_final だけ)"
  smk_check_pycache "再開の前"
  bad=0
  for n in $(smk_vis_names) $SMK_LANES; do smk_usable "$SM/$n" "$(smk_nb_of "$n")" >/dev/null 2>&1 || { smk_usable "$SM/$n" "$(smk_nb_of "$n")" --why; bad=1; }; done
  [ $bad = 0 ] || smk_fail "usable でない区画がある"
  smk_fault_check || smk_fail "fault の記録が発火を示さない"
  python3 -c "import json,sys;d=json.load(open('$SMK_EV/answer_match_all.json'));print('W′', d['verdict']);sys.exit(0 if d['pass_'] else 1)" || {
    scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p129d_rest0_explain.py >/dev/null || smk_fail "W′ の不一致を rest0_explain で説明できない ($SMK_EV/rest0_explain.json)"
    echo "W: W′ の不一致は rest0_explain.json の E1〜E4 で説明 (pass)"; }
  smk_log "施策の最後の検査 (smk_final)"; smk_final || smk_fail "施策の最後の検査 (smk_final) が通らない"
  smk_log "p$SMK_PROP smoke DONE (smoke $SM、evidence $SMK_EV、段 3 の再開)"
  exit 0
fi
smk_main
