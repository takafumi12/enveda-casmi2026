"""PROP-143 段 2: δ の NB casmi26-p143-src を作る (push はしない)。土台 = 今の本番 casmi26-p136d-src (δ_R+守り、LB 0.401、sha 87bea85b)。

変えるのは 5 セル (NB 全体の番号、見出しで照合):
  1  (markdown) 版の注記
  21 (δ の重み・注入の器・守りの Dataset) C を NP_full@R-fz に: Dataset casmi26-p136d-c → casmi26-p143-c、MANIFEST の sha、腕の名前、θ 2.2415 → 2.1472、
     木 236 → 178、prop (scripts/p136/lb_make_nb.py の rs14 と同じ型)
  22 (δ の e1 の注入) 族 22 列の上書き: 埋め込んだ器 P143_FZ_SRC (= scripts/p143/fzq_src.py、sha で固定) を読み、Q の qfull 4 本 (cell 8 で sha を照合した
     P096_Q_DIR・cell 15 の QCtx・QNETS) を QCtx(dev) で載せ、engine 1 の bank を RecBank で包み、分子ごとに _e1_run の後で X の写しの 22 列を Q の z の
     族で上書きする。set_query_q = QCtx.set_query(sub.iloc[:16]) (O の δ の NB と同じ)。finally で bank を戻し Q を外す。
     健全性 (ICE/GL の前に止める): 上書きした分子 = 計算できた分子、self-test (R_s の z で族を作り直し X と一致、ST_TOL) の外れ 0、Q の族が全部 0 の分子 0、
     上書きで値が替わった行 > 0。記録 p143_health.json
  41 (LOADED) 正の対照の Dataset 名と、Q 4 本を「主プロセスが読んではいけない」から「主プロセスが読んで sha256 が一致」へ
  55 (δ と守りの健全性) hidden の θ の照合
確かめ (どれかが落ちたら NB を書かない): 変えたセルがこの 5 つだけ・古い Dataset 名・θ・重みの名前・MANIFEST が残らない・全 code セルが compile できる・
埋め込んだ器が file と同じ sha・QCtx の class が p136d と同じ
出力: data/processed/kaggle_push/casmi26-p143-src/{casmi26-p143.ipynb,kernel-metadata.json}、experiments/evidence/p143-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p143/make_nb.py   (先に lb_c0.py → lb_dataset.py)
"""
import difflib, hashlib, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KP = PR / 'kaggle_push'
EV = WT / 'experiments/evidence/p143-smoke'
BASE = KP / 'casmi26-p136d-src/casmi26-p136d.ipynb'
BASE_SHA = '87bea85b2c81f43ab44139bd79a1e1648bc415cfacc9655fb512e97c9aaa40a5'
NAME0, NAME, KID, NBN = 'casmi26-p136d-c', 'casmi26-p143-c', 'casmi26-p143-src', 'casmi26-p143.ipynb'
TH0, NT0, ARM0 = '2.241464683384064', 236, 'NP_full_R'
FZ_SRC = WT / 'scripts/p143/fzq_src.py'
CHG = [1, 21, 22, 41, 55]
H = {21: '# [PROP-128] δ の重み・注入の器・守りの Dataset', 22: '# [PROP-128] δ の e1 の注入', 41: '# [PROP-102p 追加] LOADED の検査',
     55: '# [PROP-128] δ と守りの健全性'}

A22 = "assert P136_ARM == 'Rs' and _Q102 is None and E1CFG['bank'] != 'Q', '[p136] δ の注入の engine 1 が R_s でない (Q の経路が残っている)'   # [PROP-136 置換] Q は読み直さない\n"
B22 = A22 + """# [PROP-143 追加] 族 22 列 (fz・fp_*・掛け合わせ 5 列) を前の自前の予測器 Q (qfull 4 本、cell 8 で sha を照合) の z で作り直して上書きする。
# 器は scripts/p143/fzq_src.py を逐語で埋め込んだ物 (engine.py の式の写し、sha で固定)。他の 104 列・engine 1 の ranker・守りの相手は R_s のまま
import types as _ty143, hashlib as _hl143
P143_FZ_SRC = {src!r}
assert _hl143.sha256(P143_FZ_SRC.encode()).hexdigest() == {sha!r}, '[p143] 族の器の sha256'
_FZ143 = _ty143.ModuleType('p143_fzq'); exec(compile(P143_FZ_SRC, 'p143_fzq', 'exec'), _FZ143.__dict__)
from casmi.engine import FEATURES as _F143
assert list(_F143) == list(FEATURES) and all(c in _F143 for c in _FZ143.FZ_COLS + ['lib_max', 'ap', 'fr_int']), '[p143] engine 1 の列'
_COL143 = {{c: i for i, c in enumerate(_F143)}}
assert sorted(P096_Q_SHA) == sorted(x for _ab in QNETS.values() for x in _ab), ('[p143] Q の重みの名前', sorted(P096_Q_SHA))
P143 = dict(prop='PROP-143', fz_sha={sha!r}, q_dir=P096_Q_DIR, q_nets=sorted(P096_Q_SHA), st={{}}, tol=_FZ143.ST_TOL)
_Q143 = QCtx(dev)   # cell 15 の class (O の δ の NB の Q と同じ前処理: 先頭行の付加イオン・ce 25)
def _e1_run143(_sp, _tg):
    E.bank.rec.clear()
    C, X, Fm, names, info = _e1_run(None, _sp, _tg)
    if len(C.pid) == 0:
        return C, X, Fm, names, info
    return C, _FZ143.apply(X, C, _sp, E.bank, _Q143, _COL143, P143['st']), Fm, names, info
"""
R22 = [
    ("# [PROP-136 置換] engine 1 は R_s (cell 15 の E1CFG) で Q を使わないので読み直さない。finally で engine の候補・generate を元に戻し、注入の器を消す (R5・m1)。",
     "# [PROP-136 置換] engine 1 は R_s (cell 15 の E1CFG)。[PROP-143 置換] 族 22 列だけ Q (qfull) の z で上書きする (下の _e1_run143)。"
     "finally で engine の候補・generate・bank を元に戻し、Q と注入の器を消す (R5・m1)。"),
    ("_INJ128 = None\ntry:\n", "_INJ128 = None\n_bank143 = E.bank\ntry:\n    E.bank = _FZ143.RecBank(_bank143)   # [PROP-143] R_s の z を記録 (self-test、答えは変えない)\n"),
    ("lambda _sub: None, lambda _sp, _tg: _e1_run(None, _sp, _tg), _INJ128,", "lambda _sub: _Q143.set_query(_sub.iloc[:16]), _e1_run143, _INJ128,"),
    ("    E.candidates, E.cfg.generate = _cand128, _gen128\n    torch.cuda.empty_cache()\n    del _INJ128\n",
     "    E.candidates, E.cfg.generate = _cand128, _gen128\n    E.bank = _bank143   # [PROP-143]\n    _Q143.nets = None\n    torch.cuda.empty_cache()\n    del _INJ128\n"),
    ("if _bad128e:\n    print('[p128] E1_FAIL', _bad128e, flush=True)",
     """# [PROP-143 追加] 族の上書きの健全性 (0 は配線切れと区別できないので数で見る)
_st143 = P143['st']
P143.update(ok_mols=_rec128['ok_mols'], q_stats=dict(_Q143.stats))
json.dump(P143, open('p143_health.json', 'w'), indent=1, default=str)
print('[p143] FZ', json.dumps({k: P143[k] for k in ('st', 'ok_mols', 'q_stats', 'tol')}, default=str), flush=True)
if _st143.get('mols', 0) < _rec128['ok_mols'] or _rec128['ok_mols'] == 0:   # 上書きの後に本数の食い違いで落ちた分子は mols にだけ入る
    _bad128e.append(f"[p143] 族を上書きした分子 {_st143.get('mols', 0)} < 計算できた分子 {_rec128['ok_mols']}")
if _st143.get('self_bad_rows', 1) != 0:
    _bad128e.append(f"[p143] self-test (R_s の z で作り直した族 ≠ engine の X) の外れ {_st143.get('self_bad_rows')} 行、最大 {_st143.get('self_max')}")
if _st143.get('q_nonzero_mols', 0) != _st143.get('mols', -1):
    _bad128e.append(f"[p143] Q の族が全部 0 の分子 {_st143.get('mols', 0) - _st143.get('q_nonzero_mols', 0)}")
if _st143.get('changed_rows', 0) == 0:
    _bad128e.append('[p143] 上書きで値が替わった行が 0 (配線切れ)')
del _Q143
if _bad128e:
    print('[p128] E1_FAIL', _bad128e, flush=True)"""),
]
R41 = [
    ("for _bn in ('p103_p2nodv_s11.pkl', 'p103_own_d_full.pt') + tuple(_QSHA102):\n",
     "for _bn in ('p103_p2nodv_s11.pkl', 'p103_own_d_full.pt'):   # [PROP-143 置換] Q 4 本は族の上書きで主プロセスも読む (下で正の対照)\n"),
    ("for _f, _h in _QSHA102.items():\n    if _hr.get(_f) != _h:\n",
     "for _f, _h in _QSHA102.items():\n    if _hm.get(_f) != _h:   # [PROP-143 追加] 族の上書き (cell 22) が Q 4 本を読んだ\n"
     "        _bad102L.append(f'[p143] Q の {_f} が主プロセスの LOADED に無いか sha256 が違う')\n    if _hr.get(_f) != _h:\n"),
]


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def S(c):
    return ''.join(c['source'])


def rep(s, pairs, where):
    for a, b, *n in pairs:
        n = n[0] if n else 1
        assert s.count(a) == n, ('置換の元の数', where, a[:80], s.count(a), n)
        s = s.replace(a, b)
    return s


def main():
    raw = BASE.read_bytes(); assert sha_b(raw) == BASE_SHA
    base = json.loads(raw)
    km0 = json.load(open(BASE.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    ds = json.load(open(EV / 'dataset.json'))[0]
    assert ds['name'] == NAME and ds['arm'] == 'NP_full_Rfz' and ds['n_feats'] == 155
    th, nt, man = repr(float(ds['theta'])), int(ds['n_trees']), ds['manifest_sha']
    assert th == '2.1472138640841756' and nt == 178
    src = FZ_SRC.read_text(); fsha = sha_b(src.encode())
    nb = json.loads(json.dumps(base))
    C = nb['cells']
    for k, h in H.items():
        assert S(C[k]).startswith(h), (k, h, S(C[k])[:60])
    man0 = next(l for l in S(C[21]).split('\n') if l.startswith('P128_MAN_SHA = ')).split("'")[1]

    def put(k, s):
        compile(s, f'p143cell{k}', 'exec')
        C[k]['source'] = s.splitlines(keepends=True)
    put(21, rep(S(C[21]), [(NAME0, NAME, 3), (f"P128_MAN_SHA = '{man0}'", f"P128_MAN_SHA = '{man}'"),
                           (f"P128_FJ.get('arm') == '{ARM0}' and P128_THETA_ON == {TH0} and P128_FJ['n_trees'] == {NT0}",
                            f"P128_FJ.get('arm') == 'NP_full_Rfz' and P128_THETA_ON == {th} and P128_FJ['n_trees'] == {nt}"),
                           (f"f'{ARM0}_s{{_s}}.txt'", "f'NP_full_Rfz_s{_s}.txt'"), (f"current_iteration() == {NT0},", f"current_iteration() == {nt},"),
                           ("P128 = dict(prop='PROP-136',", "P128 = dict(prop='PROP-143',")], 'cell 21'))
    put(22, rep(S(C[22]), [(A22, B22.format(src=src, sha=fsha))] + R22, 'cell 22'))
    put(41, rep(S(C[41]), [(NAME0, NAME, 3)] + R41, 'cell 41'))
    put(55, rep(S(C[55]), [(f"P128_THETA_ON == {TH0}", f"P128_THETA_ON == {th}")], 'cell 55'))
    C[1]['source'] = ('> **[PROP-143 の δ (族を O に)+守り]** δ_R+守り (casmi26-p136d-src、LB 0.401) の C を NP_full@R-fz (θ q50 = 2.1472、木 178) にした版。'
                      'C の 155 列のうち engine 1 の指紋の族 22 列 (fz・fp_*・掛け合わせ 5 列) だけを、R_s の bank でなく前の自前の予測器 Q (qfull 4 本、'
                      'casmi26-p103-own) の z で作り直す (cell 22、engine.py の式の写し)。engine 1 の ranker・他の 104 列・守りの相手は R_s のまま。\n\n'
                      + S(C[1])).splitlines(keepends=True)
    allc = '\n'.join(S(c) for c in C if c['cell_type'] == 'code')
    for bad in (NAME0, TH0, f"f'{ARM0}_s{{", man0, f"'{ARM0}'"):
        assert bad not in allc, ('古い文字列が残った', bad)
    for c in C:
        if c['cell_type'] == 'code':
            compile(S(c), 'p143', 'exec')
    chg = [k for k in range(len(C)) if S(C[k]) != S(base['cells'][k])]
    assert chg == CHG, ('変えたセル', chg)
    import re
    q0 = re.search(r'^class QCtx:.*?(?=^class QBank:)', S(base['cells'][15]), re.S | re.M).group(0)
    q1 = re.search(r'^class QCtx:.*?(?=^class QBank:)', S(C[15]), re.S | re.M).group(0)
    assert q0 == q1
    assert S(C[22]).count(src) == 0 and repr(src) in S(C[22])     # 埋め込みは repr の文字列 (exec で同じ文字列に戻る)
    txt = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    srcs = [s.replace(NAME0, NAME) for s in km0['dataset_sources']]
    assert srcs.count(f'kanekotakafumi/{NAME}') == 1 and not any(NAME0 in s for s in srcs), srcs
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [S(c) for c in base['cells']]; b_ = [S(c) for c in C]
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p136d (87bea85b)', KID, lineterm='', n=0))
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(prop='PROP-143', base=str(BASE), base_sha=BASE_SHA, kernel_id=km['id'], out=str(outd / NBN), out_sha=sha_b(txt.encode()),
               manifest_sha=man, theta=ds['theta'], n_trees=nt, changed_cells=chg, fz_src_sha=fsha, dataset_sources=srcs,
               diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
               enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p143 make_nb]', res['out_sha'][:12], chg, 'fz', fsha[:12], 'diff+', res['diff_plus_lines'])


if __name__ == '__main__':
    main()
