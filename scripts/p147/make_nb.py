"""PROP-147 段 4: 提出 NB 5 本を作る (push はしない)。土台 = δ_R の本番 NB casmi26-p136d-src 版 2 (sha 87bea85b、LB 0.401)。

kernel (欄) と C:
  casmi26-p147b2-src  : B2+守り       C = B2_full   (Dataset casmi26-p147b2-c、P128_KERNEL 'g')
  casmi26-p147b2o-src : B2 守りなし   C = B2_full   (Dataset casmi26-p147b2-c、P128_KERNEL 'd')
  casmi26-p147b3n-src : B3mn+守り     C = B3mn_full (Dataset casmi26-p147b3n-c、'g')
  casmi26-p147b3c-src : B3mc 守りなし C = B3mc_full (Dataset casmi26-p147b3c-c、'd')
  casmi26-p147ap-src  : 今の C + pop  C = δ_R の NP_full_R (Dataset casmi26-p136d-c のまま) の 8 本の raw に 0.15·pop0 (scripts/p145/make_nb.py の 4 セルの置換を
                        p136d の文字列に)、守りの θ = θ_off (experiments/evidence/p147-s4/final_theta.json の Apop)
変えるセル (NB 全体の番号、見出しで照合):
  1  (markdown) 版の注記
  21 (B の 4 本) Dataset 名 ×3・MANIFEST の sha・P128_KERNEL・features.json の形 (腕・θ・木・156 列)・重みの名前・木の数・共通 23 列から stk を除く・prop。
     (ap) features.json の assert の後に P145 の定数と θ_off
  41 (B の 4 本) LOADED の正の対照の Dataset 名 ×3
  51 冒頭で cell 50 の submission.csv を submission_pre147.csv へ move (os.replace、copy でない)。このセルが途中で落ちたら submission.csv は無い
     (PROP-149 の型、rule p147-rule-lb4 の quota.assert_previous_submission (1)(2))。
     (B) _F128 = m6(...) の直後に stk (fit_b.stk_q と同じ式: 窓の行 = e1_raw の在る行、e1_raw = cell 17 の E1RAW125 = pop の並べ替えの前の R_s の ranker の生の点、
     分子の中の降順・min の順位 / 窓の行の数、窓の外は欠け)。e1_rank は pop の並べ替えの後の順なので源にしない。健全性 (e1_raw・e1_rank の列が在る・欠けが揃う・
     窓の行 > 0・値が (0, 1]・窓の外は欠け・窓のある分子ごとに順位 1 が在る) を p147_health.json に書いてから、落ちれば raise。P128 に p147 を足す。
     (ap) scripts/p145/make_nb.py の B51・B51b・B51c (seed ごとに raw + 0.15·pop0 → sigmoid、健全性 p145_health.json)
  55 hidden の θ の照合を腕の θ に
確かめ (どれかが落ちたら NB を書かない): 土台の sha・変えたセルがこの集合だけ・置換の元の数・古い Dataset 名・重みの名前・MANIFEST が残らない (B)・
  全 code セルが compile・変えたセルは全部 cell 56 (段の健全性、hidden でも落ちうる) より前・cell 51 の move が他の処理より前で submission.csv を読まない・
  cell 52 (stereo 除去) より後ろの code セルが submission.csv を書き換えない (消すのは落ちるときだけ・読むだけ)
出力: data/processed/kaggle_push/<kernel>/{<nb>.ipynb,kernel-metadata.json}、experiments/evidence/p147-smoke/{make_nb.json,nb_diff_<欄>.txt}
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/make_nb.py   (先に lb_c0.py → lb_dataset.py)
"""
import difflib, hashlib, json, re, subprocess, sys, types
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KP = PR / 'kaggle_push'
KA = PR / 'kaggle_assets'
EV = WT / 'experiments/evidence/p147-smoke'
EV4 = WT / 'experiments/evidence/p147-s4'
BASE = KP / 'casmi26-p136d-src/casmi26-p136d.ipynb'
BASE_SHA = '87bea85b2c81f43ab44139bd79a1e1648bc415cfacc9655fb512e97c9aaa40a5'
NAME0, TH0, NT0, ARM0 = 'casmi26-p136d-c', '2.241464683384064', 236, 'NP_full_R'
P145_COMMIT = '844a81c9'   # main の PROP-145 の取り込み (scripts/p145/make_nb.py の B21・B51 の文字列をこの版から読む)
K = {'p147b2': ('B2_full', 'casmi26-p147b2-c', 'g'), 'p147b2o': ('B2_full', 'casmi26-p147b2-c', 'd'),
     'p147b3n': ('B3mn_full', 'casmi26-p147b3n-c', 'g'), 'p147b3c': ('B3mc_full', 'casmi26-p147b3c-c', 'd'), 'p147ap': (ARM0, NAME0, 'g')}
LABEL = {'p147b2': 'B2+守り', 'p147b2o': 'B2 守りなし', 'p147b3n': 'B3mn+守り', 'p147b3c': 'B3mc 守りなし', 'p147ap': '今の C + pop'}
H = {21: '# [PROP-128] δ の重み・注入の器・守りの Dataset', 41: '# [PROP-102p 追加] LOADED の検査', 51: '# [PROP-128] δ のまとめた C と守り',
     52: '# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理', 55: '# [PROP-128] δ と守りの健全性', 56: '# [PROP-026 追加] 段の健全性'}
WRITE_RE = r"to_csv\(\s*['\"]submission\.csv|open\(\s*['\"]submission\.csv['\"]\s*,\s*['\"][wa]|\b(copy|copyfile|copy2|move|replace|rename)\([^)]*submission\.csv"

A51_AT = "globals().get('P131_AT', lambda _c: None)('nb51')   # [PROP-131] memo の呼び出しをセルごとに数える\n"
B51_MOVE = A51_AT + """# [PROP-147 追加] 答えを書くこのセルの冒頭で cell 50 の submission.csv を move する (copy でない)。このセルが途中で落ちたら submission.csv は無い
# = 前の答えが黙って採点されない (PROP-149、rule p147-rule-lb4 の quota.assert_previous_submission)
if not os.path.exists('submission.csv'):
    raise AssertionError(('[p147]', 'cell 50 の submission.csv が無い'))
os.replace('submission.csv', 'submission_pre147.csv')
"""
A51_F = "_F128 = _CN128.m6(_CN128.e1_attach(P125_F, P128_R, P128_COLS, P128_E1))\n"
B51_F = A51_F + """# [PROP-147 追加] stk = 窓の行 (e1_raw の在る行) の e1_raw (cell 17 の E1RAW125 = pop の並べ替えの前の engine 1 (R_s) の ranker の生の点) の分子の中の
# 順位 (降順・method min) / 窓の行の数、窓の外は欠け (scripts/p147/fit_b.py の stk_q と同じ式)。e1_rank (pop の並べ替えの後の順) は源にしない。
# 健全性を記録してから、落ちれば raise (submission.csv は冒頭で move 済み)
_bad147 = []
_mid147 = _F128.molecule_id.astype(str)
if 'e1_raw' not in _F128.columns or 'e1_rank' not in _F128.columns:
    _bad147.append('C の表に e1_raw・e1_rank の列が無い')
    _ok147 = pd.Series(_np128.zeros(len(_F128), bool), index=_F128.index)
    _stk147 = _rk147 = _np128.full(len(_F128), _np128.nan)
else:
    _ok147 = _F128.e1_raw.notna()
    _nw147 = _ok147.groupby(_mid147).transform('sum').values.astype(float)
    _rk147 = _F128.e1_raw.groupby(_mid147).rank(ascending=False, method='min').values
    _stk147 = _np128.where(_ok147.values, _rk147 / _np128.maximum(_nw147, 1.0), _np128.nan)
    if not (_F128.e1_rank.notna() == _ok147).all():
        _bad147.append('e1_rank と e1_raw の欠けが揃わない')
_okv147 = _ok147.values
_wm147 = _mid147[_okv147]
P147 = dict(prop='PROP-147', arm=P128_FJ['arm'], kernel=P128_KERNEL, rows=int(len(_F128)), win_rows=int(_okv147.sum()),
            win_frac=float(_okv147.mean()) if len(_F128) else None, mols=int(_mid147.nunique()), mols_win=int(_wm147.nunique()),
            stk_min=float(_np128.nanmin(_stk147)) if _okv147.any() else None, stk_max=float(_np128.nanmax(_stk147)) if _okv147.any() else None,
            stk_nan_out=bool(_np128.isnan(_stk147[~_okv147]).all()), stk_top=int((_rk147[_okv147] == 1).sum()) if _okv147.any() else 0,
            mols_top1=int(pd.Series(_rk147[_okv147] == 1).groupby(_wm147.values).any().sum()) if _okv147.any() else 0,
            win_per_mol_median=float(_ok147.groupby(_mid147).sum().median()) if len(_F128) else None)
json.dump(P147, open('p147_health.json', 'w'), indent=1)
print('[p147] STK', json.dumps(P147), flush=True)
if P147['win_rows'] == 0 or P147['mols_win'] == 0:
    _bad147.append('窓の行が 0 (配線切れ)')
elif not (P147['stk_min'] > 0 and P147['stk_max'] <= 1.0 and P147['stk_nan_out']):
    _bad147.append(f"stk の値が (0, 1] でないか窓の外が欠けでない [{P147['stk_min']}, {P147['stk_max']}] {P147['stk_nan_out']}")
elif P147['mols_top1'] != P147['mols_win']:
    _bad147.append(f"窓のある分子 {P147['mols_win']} のうち順位 1 の在る分子 {P147['mols_top1']}")
if P147['mols_win'] < 0.5 * P147['mols']:
    _bad147.append(f"窓のある分子 {P147['mols_win']} / {P147['mols']} が半数未満")
if _bad147:
    raise AssertionError(('[p147]', _bad147))
_F128['stk'] = _stk147.astype(float)
"""
A51c = "            secs_c128=round(time.time() - T128c, 1))\n"
B51c = "            secs_c128=round(time.time() - T128c, 1), p147=P147)   # [PROP-147 追加]\n"
A21_FJ = (f"assert P128_FJ.get('arm') == '{ARM0}' and P128_THETA_ON == {TH0} and P128_FJ['n_trees'] == {NT0} and len(P128_FEATS) == 155 "
          "and len(P128_E1) == 126, ('[p128] features.json の形', P128_THETA_ON)\n")
A21_COM = "_com128 = [f for f in P128_FEATS if not f.startswith('e1__') and f not in _CN128.M6]\n"
B21_COM = ("assert P128_FEATS[-1] == 'stk' and P128_FEATS.count('stk') == 1, '[p147] features.json の末尾が stk でない'   # [PROP-147]\n"
           "_com128 = [f for f in P128_FEATS if not f.startswith('e1__') and f not in _CN128.M6 and f != 'stk']   # [PROP-147 置換] stk は cell 51 で作る\n")
A21_K = "P128_KERNEL = 'g'   # d = δ (守り off)、g = δ+守り (θ = q50)。"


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


def p145_strings():
    src = subprocess.run(['git', '-C', str(WT), 'show', f'{P145_COMMIT}:scripts/p145/make_nb.py'], check=True, capture_output=True, text=True).stdout
    M = types.ModuleType('p145_make_nb'); M.__file__ = str(WT / 'scripts/p145/make_nb.py')
    exec(compile(src, 'p145_make_nb', 'exec'), M.__dict__)
    assert M.B21.startswith(M.A21) and M.B51.startswith(M.A51) and M.W == 0.15
    return M, sha_b(src.encode())


def check_order(C, base):
    """変えたセルは cell 56 より前・cell 51 の move が先頭 (P131_AT の直後) で submission.csv を読まない・cell 52 より後ろは submission.csv を書き換えない"""
    for k, h in H.items():
        assert S(C[k]).startswith(h), (k, h, S(C[k])[:60])
    s51 = S(C[51])
    i_mv, i_w = s51.index("os.replace('submission.csv', 'submission_pre147.csv')"), s51.index("to_csv('submission.csv'")
    first = [m.start() for m in re.finditer(r'_seq128|_F128|_np128\.|_b\.predict', s51)]
    assert i_mv < min(first) < i_w and s51.count("to_csv('submission.csv'") == 1 and "read_csv('submission.csv')" not in s51, 'cell 51 の move の位置'
    code = [k for k, c in enumerate(C) if c['cell_type'] == 'code']
    after = [k for k in code if k > 52]
    wr = {k: [m.group(0) for m in re.finditer(WRITE_RE, S(C[k]))] for k in after}
    assert not any(wr.values()), ('cell 52 の後ろで submission.csv を書き換える', wr)
    rd = {k: sorted(set(re.findall(r"[^\n]*(?<![\w])submission\.csv[^\n]*", S(C[k])))) for k in after}
    for k, v in rd.items():
        for x in v:
            assert ("read_csv('submission.csv')" in x or "os.remove('submission.csv')" in x or "os.path.exists('submission.csv')" in x
                    or x.lstrip().startswith('#')), ('cell 52 の後ろの submission.csv の使い方', k, x[:120])
    chg = [k for k in range(len(C)) if S(C[k]) != S(base['cells'][k])]
    assert max(chg) < 56, chg
    return dict(changed=chg, move_pos=i_mv, write_pos=i_w, after52=after, after52_writes=wr, code_ordinal_51=code.index(51), code_ordinal_52=code.index(52),
                code_ordinal_56=code.index(56), n_code=len(code))


def make(kid, base, km0, c0, ds, M145, th_ap):
    arm, dsn, kern = K[kid]
    nb = json.loads(json.dumps(base)); C = nb['cells']

    def put(k, s):
        compile(s, f'{kid}cell{k}', 'exec')
        C[k]['source'] = s.splitlines(keepends=True)
    if kid != 'p147ap':
        a = c0['arms'][arm]; d = next(x for x in ds if x['arm'] == arm)
        assert d['name'] == dsn and d['n_feats'] == 156 and d['theta'] == a['theta'] and d['n_trees'] == a['n_trees']
        th, nt, man = repr(float(a['theta'])), int(a['n_trees']), d['manifest_sha']
        man0 = next(l for l in S(C[21]).split('\n') if l.startswith('P128_MAN_SHA = ')).split("'")[1]
        put(21, rep(S(C[21]), [(NAME0, dsn, 3), (f"P128_MAN_SHA = '{man0}'", f"P128_MAN_SHA = '{man}'"),
                               (A21_K, A21_K.replace("'g'", f"'{kern}'")),
                               (A21_FJ, A21_FJ.replace(f"'{ARM0}'", f"'{arm}'").replace(TH0, th).replace(f"== {NT0} ", f"== {nt} ").replace('== 155', '== 156')),
                               (f"f'{ARM0}_s{{_s}}.txt'", f"f'{arm}_s{{_s}}.txt'"), (f"current_iteration() == {NT0},", f"current_iteration() == {nt},"),
                               (A21_COM, B21_COM), ("P128 = dict(prop='PROP-136',", "P128 = dict(prop='PROP-147',")], f'{kid} cell 21'))
        put(41, rep(S(C[41]), [(NAME0, dsn, 3)], f'{kid} cell 41'))
        put(51, rep(S(C[51]), [(A51_AT, B51_MOVE), (A51_F, B51_F), (A51c, B51c)], f'{kid} cell 51'))
        put(55, rep(S(C[55]), [(f"P128_THETA_ON == {TH0} and P128['sub']", f"P128_THETA_ON == {th} and P128['sub']")], f'{kid} cell 55'))
        note = (f"> **[PROP-147 段 4 の {LABEL[kid]} ({kid})]** δ_R+守り (casmi26-p136d-src、LB 0.401) の C を {arm} (fit_b の final_train、θ {float(th):.4f}、木 {nt}) にした版。"
                f"C の列は δ_R の 155 列 + stk (engine 1 の ranker の生の点の窓の中の順位の分位、cell 51)。守り {'あり' if kern == 'g' else 'なし'} (P128_KERNEL '{kern}')。"
                f"Dataset は {dsn}。cell 51 は冒頭で cell 50 の submission.csv を move し、全部通った後にだけ書く。\n\n")
        chg_want = [1, 21, 41, 51, 55]
    else:
        th = repr(float(th_ap))
        b21 = A21_FJ + M145.B21[len(M145.A21):].format(w=M145.W, th=float(th_ap))
        put(21, rep(S(C[21]), [(A21_FJ, b21)], f'{kid} cell 21'))
        put(51, rep(S(C[51]), [(A51_AT, B51_MOVE), (M145.A51, M145.B51), (M145.A51b, M145.B51b), (M145.A51c, M145.B51c)], f'{kid} cell 51'))
        put(55, rep(S(C[55]), [(f"P128_THETA_ON == {TH0} and P128['sub']", f"P128_THETA_ON == {th} and P128['sub']")], f'{kid} cell 55'))
        note = (f"> **[PROP-147 段 4 の {LABEL[kid]} ({kid})]** δ_R+守り (casmi26-p136d-src、LB 0.401、Dataset casmi26-p136d-c はそのまま) の C の 8 本の raw 点に "
                f"{M145.W}·pop0 (候補の知名度 = log1p SID + log1p PMID、欠けは 0) を足し、確率を sigmoid で作り直した版 (cell 51、PROP-145 の作り)。"
                f"守りの θ は pop を足した δ_R の H の OOF で選び直した {float(th):.4f} (δ_R は 2.2415、cell 21)。cell 51 は冒頭で cell 50 の submission.csv を move する。\n\n")
        chg_want = [1, 21, 51, 55]
    C[1]['source'] = (note + S(C[1])).splitlines(keepends=True)
    allc = [S(c) for c in C if c['cell_type'] == 'code']
    for c in C:
        if c['cell_type'] == 'code':
            compile(S(c), kid, 'exec')
    if kid != 'p147ap':
        for bad in (NAME0, f"f'{ARM0}_s{{", man0, f"'{ARM0}'", TH0):
            assert not any(bad in s for s in allc), ('古い文字列が残った', kid, bad)
    else:
        assert sum(s.count(TH0) for s in allc) == 1 and S(C[21]).count(TH0) == 1, 'θ の古い値が features.json の assert 以外に残った'
    order = check_order(C, base)
    assert order['changed'] == chg_want, ('変えたセル', kid, order['changed'])
    txt = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    kname, nbn = f'casmi26-{kid}-src', f'casmi26-{kid}.ipynb'
    outd = KP / kname; outd.mkdir(parents=True, exist_ok=True)
    (outd / nbn).write_text(txt)
    srcs = [s.replace(NAME0, dsn) for s in km0['dataset_sources']]
    assert srcs.count(f'kanekotakafumi/{dsn}') == 1 and len(srcs) == 8, srcs
    km = dict(km0, id=f'kanekotakafumi/{kname}', title=kname, code_file=nbn, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [S(c) for c in base['cells']]; b_ = [S(c) for c in C]
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p136d (87bea85b)', kname, lineterm='', n=0))
    (EV / f'nb_diff_{kid}.txt').write_text(diff + '\n')
    return dict(kernel_id=km['id'], label=LABEL[kid], arm=arm, dataset=dsn, kernel=kern, guard=kern == 'g', theta=float(th), out=str(outd / nbn),
                out_sha=sha_b(txt.encode()), manifest_sha=(next(x for x in ds if x['arm'] == arm)['manifest_sha'] if kid != 'p147ap' else None),
                order=order, dataset_sources=srcs, enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'],
                diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')))


def main():
    raw = BASE.read_bytes(); assert sha_b(raw) == BASE_SHA, '土台の NB の sha が違う'
    base = json.loads(raw)
    assert len(base['cells']) == 57
    km0 = json.load(open(BASE.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True and f'kanekotakafumi/{NAME0}' in km0['dataset_sources']
    c0 = json.load(open(EV4 / 'c0.json')); assert all(c0['pass_'].values())
    ds = json.load(open(EV4 / 'dataset.json'))
    tj = json.load(open(EV4 / 'final_theta.json'))
    ap = tj['Apop']; assert not ap['fallback'] and ap['w'] == 0.15 and tj['identity_dR']['pass_'], ap
    M145, s145 = p145_strings()
    EV.mkdir(parents=True, exist_ok=True)
    res = dict(prop='PROP-147', base=str(BASE), base_sha=BASE_SHA, p145_make_nb=dict(commit=P145_COMMIT, sha=s145), kernels={})
    for kid in K:
        res['kernels'][kid] = make(kid, base, km0, c0, ds, M145, ap['theta'])
        print('[p147 make_nb]', kid, res['kernels'][kid]['out_sha'][:12], res['kernels'][kid]['order']['changed'], 'θ', res['kernels'][kid]['theta'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    # 欄ごとの smoke の器 (SMK_EV = p147-smoke/<欄>) の前段が読む make_nb.json・dataset.json
    ds136 = json.load(open(WT / 'experiments/evidence/p136-smoke-d/dataset.json'))
    for kid, v in res['kernels'].items():
        d = EV / kid; d.mkdir(parents=True, exist_ok=True)
        json.dump(dict(prop='PROP-147', base_sha=BASE_SHA, kernels={kid: v}), open(d / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
        dx = [x for x in ds if x['name'] == v['dataset']] if kid != 'p147ap' else [dict(x, note='δ_R (PROP-136) の Dataset をそのまま使う') for x in ds136]
        assert len(dx) == 1 and dx[0]['name'] == v['dataset'], (kid, [x['name'] for x in dx])
        assert sha_b((Path(dx[0]['tree']) / 'MANIFEST.json').read_bytes()) == dx[0]['manifest_sha'], (kid, 'Dataset の木が dataset.json と違う')
        json.dump(dx, open(d / 'dataset.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
