#!/usr/bin/env bash
# PROP-103 段 3 (p103-s3-i6-rule): δ′4 の提出物そのもの (casmi26-p103s-src の NB、入力は自前の 4 Dataset だけ) の offline smoke + I6 の採点
# (p102s_smoke_chain.sh の写し)。
#   lane 1: visible (全セル) → fault (cell 15 で ranker_v4b を読ませ、LOADED の写しで I4 の禁止の表に自前の ranker を足す = 2 件で止まるか) → mb116 (cell 17 を capture、E1 で止める)
#   lane 2: e180_400 (cell 17 を capture) / lane 3: jnp_c1 (全セル = sub103) / lane 4: jnp_c1 の g1 (提出 NB に p2nodv_s11 の capture を inject、LOADED のセルは外す = 測る腕)
#   lane 1・2 の後: sublists → 再生 (p103_s2_replay.py、腕 p2nodv_s11・sub103、出力 s3/replay_sub) → 全部の後: 採点 p103_s3_i6_score.py
# 落ちたら直して再起動すれば済んだ段を飛ばす (run.json がある run・cands_meta がある panel・p103_variants がある panel)
#   python3 scripts/attention.py claim p103-s3-i6 --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s3-i6 data/processed/p103/logs/s3_i6.log -- scripts/p103_s3_smoke_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S3=$D/s3
L=$D/logs; mkdir -p $L
NB=$(realpath data)/processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb
SM=$S3/psmoke; mkdir -p $SM
CAP=$S3/nodv/c1/p2nodv_s11_capture.pkl
H17='# all molecules -> base lists'
HE1='# [PROP-102p 追加] engine 1 (Q + own_d) の健全性'
HL='# [PROP-102p 追加] LOADED の検査'
test -s $NB && test -s $CAP && test -d $S3/nodv/lists_p2nodv_s11
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {  # name comp nb [extra args...]
  local name=$1 comp=$2 nb=$3; shift 3
  [ -f $SM/$name/run.json ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$SM/$name/run.json'))['ok'] else 1)" && { echo "skip $name"; return 0; }
  [ "$name" = fault ] && [ -f $SM/$name/run.json ] && { echo "skip $name (済み)"; return 0; }
  rm -rf $SM/$name
  G=$(pick); echo "=== $(date '+%F %T') $name (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p103_s3_nbrun.py --nb $nb --comp $comp \
    --work $SM/$name "$@" > $L/s3_psmoke_$name.log 2>&1 || true
  python3 -c "import json;d=json.load(open('$SM/$name/run.json'));print('$name ok', d['ok'], (d.get('error') or '')[:300], round(d.get('secs',0)))"
}
echo "=== $(date '+%F %T') p103-s3-i6 start (NB $(sha256sum $NB | cut -c1-12))"
python3 - <<PY
import json
nb = json.load(open('$NB')); C = nb['cells']; S = lambda c: ''.join(c['source'])
i15 = [i for i, c in enumerate(C) if S(c).startswith('# v1 engine exactly')][0]
ie1 = [i for i, c in enumerate(C) if S(c).startswith('$HE1')][0]
il = [i for i, c in enumerate(C) if S(c).startswith('$HL')][0]
# g1: 測る腕 (cell 17 を inject するので engine 1 の file を読まない → LOADED のセルは外す。提出物ではない)
# [v2 10-26] (a) cell 17 の文字列を capture を保存したときの文字列 (p097 の NB の cell 17、sha 83a0a8b2) に戻す: 提出 NB の cell 17 は
#   engine 1 の呼び出し 1 行だけが [PROP-102p 置換] で違い、inject で走らないセルなので結果は変わらない (p096_nbrun の sha の assert は残す。
#   PROP-102 の測る腕 casmi26-p102q も cell 17 は p097 の文字列)。(b) engine 1 の健全性のセル (HE1) は Q の query の数を見る = inject では
#   query 0 で必ず落ちる → 外し、そのセルの末尾の「Q の 4 net を GPU から外す」だけを残す (提出 NB と同じ GPU の状態で cell 19 以降へ)
import hashlib
g = json.loads(json.dumps(nb)); G = g['cells']
i17 = [i for i, c in enumerate(G) if S(c).startswith('$H17')]; assert len(i17) == 1
p97 = json.load(open('$(realpath data)/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb'))['cells']
c97 = [S(c) for c in p97 if S(c).startswith('$H17')]; assert len(c97) == 1
c97 = c97[0]; assert hashlib.sha256(c97.encode()).hexdigest().startswith('83a0a8b285a910aa'), 'p097 の cell 17 が capture の保存時と違う'
s17 = S(G[i17[0]])
dl = [(a, b) for a, b in zip(c97.split('\n'), s17.split('\n')) if a != b]
assert len(c97.split('\n')) == len(s17.split('\n')) and len(dl) == 1 and '[PROP-102p 置換] engine 1 = Q + own_d' in dl[0][1], dl
G[i17[0]] = dict(G[i17[0]], source=c97)
he = [i for i, c in enumerate(G) if S(c).startswith('$HE1')]; assert len(he) == 1
tl = '_Q102.nets = None; torch.cuda.empty_cache()'
assert S(G[he[0]]).count(tl) == 1
G[he[0]] = dict(G[he[0]], source='# [p103s g1] engine 1 は inject (健全性の検査は外す) — Q の 4 net を GPU から外すだけ (提出 NB の HE1 の末尾と同じ)\n' + tl + '\n')
ilg = [i for i, c in enumerate(G) if S(c).startswith('$HL')]; assert len(ilg) == 1
del G[ilg[0]]
json.dump(g, open('$SM/nb_g1.ipynb', 'w'), indent=1, ensure_ascii=False)
s = S(C[i15]); old = "RK = pickle.load(open(_own102, 'rb'))\n"
assert s.count(old) == 1
C[i15] = dict(C[i15], source=s.replace(old, old + "_fault102 = pickle.load(open(os.path.join(V4MOD, 'ranker_v4b.pkl'), 'rb'))   # [故障注入] Ahmed の ranker を読む\n"))
lc = S(C[il]); a = "_FSIZE103 = {"
assert lc.count(a) == 1
lc = lc.replace(a, "_FORBID103[P102P_OWN_SHA] = ['fault/p103_p2nodv_s11.pkl', os.path.getsize(_own102)]   # [故障注入] I4 の禁止の表に自前の ranker\n" + a)
C.insert(ie1 + 1, dict(C[il], source='# [p103s fault] LOADED の検査の写し\n' + lc))
json.dump(nb, open('$SM/nb_fault.ipynb', 'w'), indent=1, ensure_ascii=False)
PY
lane1() {
  run visible data/raw $NB
  run fault data/raw $SM/nb_fault.ipynb --stop-after '# [p103s fault]'
  echo "fault: 止まるのが期待 (上の ok False は正常)。判定 = 止まった・LOADED の bad がちょうど注入した 2 件"
  python3 -c "
import json, sys
d = json.load(open('$SM/fault/run.json'))
bad = json.load(open('$SM/fault/kroot/kaggle/working/p102p_loaded.json'))['bad']
f = (d['ok'] is False) and len(bad) == 2 and bad[0].startswith('main が Ahmed の重みを読んだ') and bad[0].endswith('ranker_v4b.pkl') and bad[1].startswith('置き換えた第三者の file か δ4 の D・ranker を読んだ')
print('fault fired:', f, bad); sys.exit(0 if f else 1)"
  run mb116 data/processed/p033/panels/mb116 $NB --capture "$H17" --stop-after "$HE1"
}
lane2() { sleep 90; run e180_400 data/processed/p033/panels/e180_400 $NB --capture "$H17" --stop-after "$HE1"; }
lane3() { sleep 180; run jnp_c1 data/processed/p093/diag/jnp_c1/comp $NB --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json; }
lane4() { sleep 270; run c1_g1 data/processed/p093/diag/jnp_c1/comp $SM/nb_g1.ipynb --inject "$H17=$CAP" \
            --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json; }
RENV="P103_RARMS=p2nodv_s11=$S3/nodv/lists_p2nodv_s11,sub103=$S3/lists_sub103 P103_ROUT=$S3/replay_sub"
replay() {
  echo "=== $(date '+%F %T') sublists"
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s3_sublists.py > $L/s3_i6_sublists.log 2>&1 || { tail -n 30 $L/s3_i6_sublists.log; return 1; }
  grep '^\[p103 s3 sublists' $L/s3_i6_sublists.log
  for p in e180_400 mb116; do
    if [ ! -s $S3/replay_sub/cands/$p/cands_meta.json ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage cands --panel $p \
        > $L/s3_i6_cands_$p.log 2>&1 || { tail -n 20 $L/s3_i6_cands_$p.log; return 1; }
    fi
  done
  echo "=== $(date '+%F %T') cands ok"
  local G; G=$(pick) || return 1
  env $RENV CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage gpu \
    > $L/s3_i6_gpu.log 2>&1 || { tail -n 20 $L/s3_i6_gpu.log; return 1; }
  echo "=== $(date '+%F %T') gpu ok"
  for p in e180_400 mb116; do
    if [ ! -s $S3/replay_sub/replay/$p/p103_variants.parquet ]; then
      env $RENV CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_replay.py --stage replay --panel $p \
        > $L/s3_i6_replay_$p.log 2>&1 || { tail -n 20 $L/s3_i6_replay_$p.log; return 1; }
    fi
    grep -h "ALL DONE\|diff_vs_o12" $L/s3_i6_replay_$p.log | cut -c1-300 || true
  done
}
lane1 > $L/s3_i6_lane1.log 2>&1 & P1=$!
lane2 > $L/s3_i6_lane2.log 2>&1 & P2=$!
lane3 > $L/s3_i6_lane3.log 2>&1 & P3=$!
lane4 > $L/s3_i6_lane4.log 2>&1 & P4=$!
rc=0; wait $P1 || rc=1; wait $P2 || rc=1
cat $L/s3_i6_lane1.log $L/s3_i6_lane2.log
test -f $SM/mb116/run.json && test -f $SM/e180_400/run.json || { echo "capture が無い"; rc=1; }
if [ $rc -eq 0 ]; then replay > $L/s3_i6_lane_replay.log 2>&1 || { echo "replay FAILED"; rc=1; }; cat $L/s3_i6_lane_replay.log; fi
wait $P3 || rc=1; wait $P4 || rc=1
cat $L/s3_i6_lane3.log $L/s3_i6_lane4.log
for n in visible mb116 e180_400 jnp_c1 c1_g1; do
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$SM/$n/run.json'))['ok'] else 1)" || { echo "run $n が ok でない"; rc=1; }
done
[ $rc -eq 0 ] || { echo "CHAIN_FAILED: lane が失敗"; exit 1; }
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_i6_score.py > $L/s3_i6_score.log 2>&1 || { tail -n 30 $L/s3_i6_score.log; echo "CHAIN_FAILED: score"; exit 1; }
grep '^\[p103 s3 i6\] verdict\|^sub103 − ' $L/s3_i6_score.log | cut -c1-900
echo "=== $(date '+%F %T') p103-s3-i6 DONE"
