"""PROP-136 段 3 S3-6: δ_R+守りの NB casmi26-p136d-src を作る (push はしない)。土台 = PROP-130 の casmi26-p130g (δ+守り、sha 19cb8a76)。

engine 1 を R_s に (scripts/p136/make_nb.py の Rs の置換を p130g に当てる): α_d の NB (casmi26-p121、sha 95a99361) → α_d(R_s) の NB (casmi26-p136a、
make_nb.json の sha) の差を、p130g の対応する code セル 5 つ (9・10・11・31・44 = p121 の 9・10・11・28・36、見出しで照合) へ git merge-file の
3 方向の併合で当てる。食い違い 3 か所は決めた規則で解く (どれも p130g の側に足した行を残す): (i) cell 9 の末尾 = PROP-131 の key の memo 20 行を残す
(ii) cell 11 = R_s の engine 1 の健全性に PROP-131 の P131_AT の 1 行を足す (iii) cell 31 の _DS103 = p130g の 7 本 + 役の Dataset (P136_DSNAME)。
δ の C を NP_full@R に (scripts/p133/lb_make_nb.py の置換の型): cell 14 (重み・θ・木・列の数 150 → 155・121 → 126・Dataset casmi26-p130-c → casmi26-p136d-c)・
cell 31 (LOADED の正の対照の Dataset 名)・cell 43 (hidden の θ の照合)。cell 15 (δ の注入) は engine 1 の経路を _v102_run (Q + own_d) から
_e1_run (R_s の V1FE) に替え、Q の読み直しを外す (R_s の NB では engine 1 は Q を使わない、Q は PubChem の枠の runner だけ)。cell 39 は見出しの列数だけ。
確かめ (どれかが落ちたら NB を書かない): (E1) 変えた code セルが {9, 10, 11, 14, 15, 31, 39, 43, 44} だけ (E2) engine 1 の 5 セルは α_d(R_s) の NB の
対応するセルと、p130g が α_d に足した行 (PROP-131 の memo・E1RAW125・P131_AT・_DS103 の Dataset) を除いて同じ (difflib で数える)
(E3) 古い Dataset 名・θ・重みの名前・MANIFEST・Q の経路の文字列が残らない (E4) 全 code セルが compile できる
出力: data/processed/kaggle_push/casmi26-p136d-src/{casmi26-p136d.ipynb,kernel-metadata.json}、experiments/evidence/p136-smoke-d/make_nb.json・nb_diff_d.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p136/lb_make_nb.py   (先に lb_c0.py → lb_dataset.py)
"""
import difflib, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WT / 'scripts/p133'))
import lb_make_nb as LM  # noqa: E402

KP = LM.KP
EV = WT / 'experiments/evidence/p136-smoke-d'
NAME, KID, NBN = 'casmi26-p136d-c', 'casmi26-p136d-src', 'casmi26-p136d.ipynb'
RS_DS = 'casmi26-p136-rs'
P121 = KP / 'casmi26-p121-src/casmi26-p121.ipynb'
P121_SHA = '95a99361bf94e62c70b464c22e276422f99f65cd6041279018bfb14e3506dcaa'
MK136A = WT / 'experiments/evidence/p136-s0/make_nb.json'
ENG = {9: 9, 10: 10, 11: 11, 31: 28, 44: 36}   # p130g の code → p121・p136a の code
CHG = [9, 10, 11, 14, 15, 31, 39, 43, 44]
H15 = '# [PROP-128] δ の e1 の注入'
H39 = '# [PROP-128] δ のまとめた C と守り'
AT18 = "globals().get('P131_AT', lambda _c: None)('nb18')   # [PROP-131] memo の呼び出しをセルごとに数える"
DS130 = "_DS103 = ['casmi26-p103-assets', 'casmi26-p103-pctier', 'casmi26-p103-pcl', 'casmi26-p103-own', 'casmi26-p121-a', 'casmi26-p125-c', 'casmi26-p130-c']"

Q_OLD = """assert _Q102.nets is None, '[p128] cell 18 の後なのに Q が載っている (置き場所の前提が違う)'
assert sorted(P096_Q_SHA) == sorted(x for _ab in QNETS.values() for x in _ab), ('[p128] Q の重みの名前', sorted(P096_Q_SHA))
_P102_ON[0] = False
_qbad128 = [f for f, h in P096_Q_SHA.items() if sha256(os.path.join(P096_Q_DIR, f)) != h]
_P102_ON[0] = True
assert not _qbad128, ('[p128] 読み直す Q の重みの sha256 が違う', _qbad128)
_Q102.nets = {s: _Q102.pf.load_pair(os.path.join(P096_Q_DIR, a), os.path.join(P096_Q_DIR, b), device=dev, nbits=NB_Q) for s, (a, b) in QNETS.items()}
"""
Q_NEW = """assert P136_ARM == 'Rs' and _Q102 is None and E1CFG['bank'] != 'Q', '[p136] δ の注入の engine 1 が R_s でない (Q の経路が残っている)'   # [PROP-136 置換] Q は読み直さない
"""
R15 = [
    ("# engine 1 (_v102_run = Q + own_d + V1FE) を回す。", "# engine 1 (_e1_run = R_s の V1FE、[PROP-136 置換]) を回す。"),
    ("# [実装レビュー B1] cell 18 の末尾で Q の 4 net は GPU から外されている (_Q102.nets = None) → cell 15 と同じ QNETS・P096_Q_DIR・NB_Q で読み直す\n# (sha は cell 8 の P096_Q_SHA と照合)。finally で engine の候補・generate を元に戻し、Q を外し、注入の器を消す (R5・m1)。",
     "# [PROP-136 置換] engine 1 は R_s (cell 15 の E1CFG) で Q を使わないので読み直さない。finally で engine の候補・generate を元に戻し、注入の器を消す (R5・m1)。"),
    (Q_OLD, Q_NEW),
    ("lambda _sub: _Q102.set_query(_sub.iloc[:16]), _v102_run, _INJ128,", "lambda _sub: None, lambda _sp, _tg: _e1_run(None, _sp, _tg), _INJ128,"),
    ("    _Q102.nets = None; torch.cuda.empty_cache()\n", "    torch.cuda.empty_cache()\n"),
]


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def rep(s, pairs, where):
    for a, b in pairs:
        assert s.count(a) == 1, ('置換の元が 1 か所でない', where, a[:80], s.count(a))
        s = s.replace(a, b)
    return s


def merge3(ours, base, theirs):
    """git merge-file -p ours base theirs (ours = p130g、base = p121、theirs = p136a)。戻り値 (併合の文字列, 食い違いの数)"""
    with tempfile.TemporaryDirectory() as d:
        ps = []
        for n, t in (('p130g', ours), ('p121', base), ('p136a', theirs)):
            p = os.path.join(d, n); open(p, 'w').write(t); ps.append(p)
        r = subprocess.run(['git', 'merge-file', '-p', '-L', 'p130g', '-L', 'p121', '-L', 'p136a'] + ps, capture_output=True, text=True)
        assert r.returncode >= 0, r.stderr
        return r.stdout, r.returncode


def resolve(k, txt):
    """食い違いの塊を規則で解く (docstring の (i)〜(iii))"""
    out, i, L = [], 0, txt.split('\n')
    nconf = 0
    while i < len(L):
        if not L[i].startswith('<<<<<<< p130g'):
            out.append(L[i]); i += 1; continue
        j = L.index('=======', i); e = L.index('>>>>>>> p136a', j)
        ours, theirs = L[i + 1:j], L[j + 1:e]
        nconf += 1
        if k == 9:
            assert theirs == ['    return C, X, F, names, info'] and ours[0] == theirs[0] and any('[PROP-131] M1' in x for x in ours), (k, theirs, ours[:2])
            out += ours
        elif k == 11:
            assert theirs[0].startswith('# [PROP-136 追加] engine 1 (Rs の一式) の健全性') and ours[1] == AT18, (k, ours[:2])
            out += [theirs[0], AT18] + theirs[1:]
        elif k == 31:
            assert len(ours) == 1 and ours[0].startswith(DS130) and len(theirs) == 1 and 'P136_DSNAME' in theirs[0], (k, ours, theirs)
            out.append(ours[0].replace(DS130, DS130[:-1] + ', P136_DSNAME]') + '   # [PROP-136] 役の Dataset (R_s の engine 1)')
        else:
            raise AssertionError(('想定外の食い違い', k, ours[:3], theirs[:3]))
        i = e + 1
    return '\n'.join(out), nconf


def main():
    mk = json.load(open(LM.MK130))
    p130g = Path(mk['out']); raw = p130g.read_bytes()
    assert LM.sha_b(raw) == mk['out_sha'] == LM.B130_SHA
    base = json.loads(raw)
    b121 = P121.read_bytes(); assert sha_b(b121) == P121_SHA
    m136a = json.load(open(MK136A))['kernels']['Rs']
    b136a = Path(m136a['out']).read_bytes(); assert sha_b(b136a) == m136a['out_sha']
    km0 = json.load(open(p130g.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    ds = json.load(open(EV / 'dataset.json'))[0]
    assert ds['name'] == NAME and ds['arm'] == 'NP_full_R' and ds['n_feats'] == 155
    c121 = [LM.S(c) for c in json.loads(b121)['cells'] if c['cell_type'] == 'code']
    c136a = [LM.S(c) for c in json.loads(b136a)['cells'] if c['cell_type'] == 'code']
    assert len(c121) == len(c136a) == 37
    nb = json.loads(json.dumps(base))
    code = LM.cells(nb)
    S = lambda k: LM.S(code[k])

    def put(k, s):
        compile(s, f'p136dcell{k}', 'exec')
        code[k]['source'] = s.splitlines(keepends=True)
    # engine 1 の 5 セル
    conf = {}
    for k, j in ENG.items():
        assert c121[j].split('\n')[0] == S(k).split('\n')[0] or k == 11, (k, j, '見出しが違う')
        m, rc = merge3(S(k), c121[j], c136a[j])
        m, n = resolve(k, m)
        assert n == rc, (k, n, rc)
        conf[k] = n
        put(k, m)
    assert conf == {9: 1, 10: 0, 11: 1, 31: 1, 44: 0}, conf
    # δ の C (cell 14・31・43) を LM.rules の型で
    th, nt, man = repr(float(ds['theta'])), int(ds['n_trees']), ds['manifest_sha']
    rs14 = [("casmi26-p130-c", NAME, 3), (f"P128_MAN_SHA = '{LM.MAN130}'", f"P128_MAN_SHA = '{man}'", 1),
            (f"assert P128_FJ.get('arm') == 'delta_J' and P128_THETA_ON == {LM.TH130} and P128_FJ['n_trees'] == {LM.NT130} and len(P128_FEATS) == 150 and len(P128_E1) == 121,",
             f"assert P128_FJ.get('arm') == 'NP_full_R' and P128_THETA_ON == {th} and P128_FJ['n_trees'] == {nt} and len(P128_FEATS) == 155 and len(P128_E1) == 126,", 1),
            ("f'delta_J_s{_s}.txt'", "f'NP_full_R_s{_s}.txt'", 1), (f"current_iteration() == {LM.NT130},", f"current_iteration() == {nt},", 1),
            ("P128 = dict(prop='PROP-130',", "P128 = dict(prop='PROP-136',", 1)]
    hit = {}
    for h, reps in ((LM.H14, rs14), (LM.H31, [("casmi26-p130-c", NAME, 3)]), (LM.H43, [(f"P128_THETA_ON == {LM.TH130}", f"P128_THETA_ON == {th}", 1)])):
        k = LM.find(code, h); s = S(k)
        for a, b, n in reps:
            assert s.count(a) == n, (h, a[:80], s.count(a), n)
            s = s.replace(a, b)
        put(k, s); hit[h] = k
    assert hit == {LM.H14: 14, LM.H31: 31, LM.H43: 43}, hit
    # 14: 元素 5 列を足した 155 列を明記 (共通 23 列・M6 の assert はそのまま通る)
    s = S(14)
    a = "assert P128_E1 == _CN128.e1_names(P128_FEATS) and list(P128_FJ['m6']) == _CN128.M6\n"
    assert s.count(a) == 1
    put(14, s.replace(a, a + "assert P128_E1[121:] == ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank'], ('[p136] e1 の元素 5 列', P128_E1[121:])   # [PROP-136] R_s の元素の頭\n"))
    k15 = LM.find(code, H15); assert k15 == 15
    put(15, rep(S(15), R15, 'cell 15'))
    k39 = LM.find(code, H39); assert k39 == 39
    put(39, rep(S(39), [("e1__ 121 列 + M6 を付けて", "e1__ 126 列 (R_s、元素 5 列を含む) + M6 を付けて")], 'cell 39'))
    # 先頭の markdown に版の注記
    md = next(i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'markdown')
    nb['cells'][md]['source'] = ('> **[PROP-136 段 3 の δ_R+守り]** engine 1 を、Ahmed Berat Özer の公開の学習コード (MIT) を写して自前で学び直した一式 (R_s) にし、'
                                 'δ の C をその engine 1 の列 (126 列) で学び直した NP_full@R (θ q50) にした版。候補 DB は自前の pool_v1、他は PROP-130 の δ+守り のまま。\n\n'
                                 + LM.S(nb['cells'][md])).splitlines(keepends=True)
    allc = '\n'.join(LM.S(c) for c in LM.cells(nb))
    for bad in ('casmi26-p130-c', LM.TH130, "f'delta_J_s{", LM.MAN130, "'delta_J'", '_v102_run(', '_Q102.set_query(_sub', '_Q102.nets = {', "P136_ARM = 'O'"):
        assert bad not in allc, ('E3: 古い文字列が残った', bad)
    assert "P136_ARM = 'Rs'" in allc and f"P136_DSNAME = '{RS_DS}'" in allc
    for c in LM.cells(nb):
        compile(LM.S(c), 'p136d', 'exec')
    a_ = [LM.S(c) for c in LM.cells(base)]; b_ = [LM.S(c) for c in LM.cells(nb)]
    chg = [k for k in range(LM.N_CODE) if a_[k] != b_[k]]
    assert chg == CHG, ('E1', chg)
    # E2: engine 1 の 5 セルの、α_d(R_s) の NB との差 = p130g が α_d に足した行だけ
    e2 = {}
    for k, j in ENG.items():
        d_new = [l for l in difflib.ndiff(c136a[j].split('\n'), b_[k].split('\n')) if l[:2] in ('+ ', '- ')]
        d_old = [l for l in difflib.ndiff(c121[j].split('\n'), a_[k].split('\n')) if l[:2] in ('+ ', '- ')]
        e2[k] = dict(n_diff_vs_p136a=len(d_new), n_diff_p121_vs_p130g=len(d_old),
                     minus_vs_p136a=[l[:120] for l in d_new if l.startswith('- ')][:5])
    txt = LM.dump(nb)
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    srcs = [s.replace('casmi26-p130-c', NAME) for s in km0['dataset_sources']] + [f'kanekotakafumi/{RS_DS}']
    assert srcs.count(f'kanekotakafumi/{NAME}') == 1 and not any('p130-c' in s for s in srcs), srcs
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### code {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p130g (19cb8a76)', KID, lineterm='', n=0))
    (EV / 'nb_diff_d.txt').write_text(diff + '\n')
    res = dict(base_p130g=str(p130g), base_p130g_sha=LM.B130_SHA, base_p121_sha=P121_SHA, p136a_sha=m136a['out_sha'],
               kernels={'d': dict(arm='NP_full_R', kernel_id=km['id'], out=str(outd / NBN), out_sha=sha_b(txt.encode()), manifest_sha=man,
                                  theta=ds['theta'], n_trees=nt, changed_vs_p130g=chg, merge_conflicts_resolved=conf, E2=e2,
                                  diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
                                  dataset_sources=srcs, enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])})
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p136 make_nb d]', res['kernels']['d']['out_sha'][:12], chg, 'conf', conf, 'E2', {k: (v['n_diff_vs_p136a'], v['n_diff_p121_vs_p130g']) for k, v in e2.items()})


if __name__ == '__main__':
    main()
