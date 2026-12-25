"""PROP-102 段 4 (`submission-p102-s4-rule`): 提出版 δ の Dataset casmi26-p102-own と提出 NB casmi26-p102s-src を作る (push はしない)。

Dataset (自前の物だけ、data/processed/kaggle_assets/casmi26-p102-own/):
  fp_{single,merged}_all_qfull_s{7,17}_last.pt  Q 全 train (scripts/p102_s4_qfull_chain.sh、--include-j)
  p102_own_d_full.pt                            D 全 train (scripts/p102_dft.py --dft-dir dft_full、seed 11 の EMA、DreaMS の ssl ckpt から)
  p102_own3d_nodv.pkl                           ranker (scripts/p102_s4.py、derivation 19 列なしの 141 列)
  fragnet/{stageA.npz,stageB.txt}               自前の fragnet の表 full (scripts/p102_s1_fragnet.py)
  fragnet/rec_*.npy                             自前の pool の記録 (scripts/p102_s4_rec.py)
  MANIFEST.json (sha256)・LICENSE-NOTICE.txt (DreaMS の MIT)・dataset-metadata.json
  derivation の表は同梱しない (並べ替えモデルが使わない)。Ahmed の重み・表・ranker は同梱しない
NB = probe v2 の提出 NB (casmi26-p102p-src、smoke `p102-probe-smoke-v2` 済み、sha256 を assert) に置換を足す:
  cell 8  : 枠の Q を qfull に (名前・sha256)。runner の Q の名前も
  cell 15 : engine 1 の Q を qfull に / D = p102_own_d_full.pt (fe_D は読まない) / V1FE を作る前に fams.fragnet.RES と
            PoolRecords の既定の path (def のときに束縛) を自前の fragnet に / families から derivation を外す (import しない・表を開かない) /
            derivation の self_test (Ahmed の parity_fixture と比べる) は走らない / ranker = p102_own3d_nodv.pkl (141 列、derivation__ 0 件を assert)
  cell 36 : LOADED: 自前の物 (ranker・Q 4 本・D・fragnet の stageA/rec_*) が読まれ sha256 が MANIFEST と一致 /
            Ahmed の ranker_v4b・ranker_0・fpnet_full1・fe_A・fe_B・fpnet_0/1・fe_D・p096 の Q 4 本・p102p の own_d_fix の名前か sha256、
            Ahmed の fe_v4/res/fragnet・fe_v4/res/derivation の下の path が 0 件 (rec の一部は Ahmed と同じ中身なので path で見る)
  V4CODE (Ahmed の MIT のコード、p071-assets の写し) は変えない。analog_struct・frag2 の res もそこから (この PROP の棚卸しの外、要確認)
--revert <Q|D|F の組> (submission-p102-s4-i6-rule の選び方の結果): その部品を測る版 (J ∪ H 抜きの学習) の file に替えて同梱する
  Q: casmi26-p096-q の fp_*_all_q_* 4 本 (枠も engine 1 も、名前はそのまま) / D: p102_own_d_jh.pt (dft/own_d_s11) / F: fragnet の stageA・stageB を tables/jh
  (rec_* は自作のまま)。--revert なしは 10-25 の全 train 版 (NB sha 23ad8067) と同じ物を作る
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p102s_make_nb.py [--revert Q]
"""
import hashlib, json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P102 = os.path.join(MAIN, 'processed/p102')
BASE = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p102p-src/casmi26-p102p.ipynb')
BASE_SHA = None   # 下で nb_build.json の out_sha と照らす
OUTD = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p102s-src')
SLUG, NBNAME = 'casmi26-p102s-src', 'casmi26-p102s.ipynb'
DS = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p102-own')
DS_ID = 'kanekotakafumi/casmi26-p102-own'
TAG = '# [PROP-102s'
Q_OLD = {f'fp_{k}_all_q_s{s}_last.pt' for k in ('single', 'merged') for s in (7, 17)}
SRC = {f'fp_{k}_all_qfull_s{s}_last.pt': os.path.join(P102, 'qfull', f'fp_{k}_all_qfull_s{s}_last.pt') for k in ('single', 'merged') for s in (7, 17)}
SRC.update({'p102_own_d_full.pt': os.path.join(P102, 'dft_full/own_d_full_s11/dft_ema.pt'),
            'p102_own3d_nodv.pkl': os.path.join(P102, 'rankers/own3d_nodv.pkl'),
            'fragnet/stageA.npz': os.path.join(P102, 'tables/full/res/fragnet/stageA.npz'),
            'fragnet/stageB.txt': os.path.join(P102, 'tables/full/res/fragnet/stageB.txt')})
SRC.update({f'fragnet/rec_{x}.npy': os.path.join(P102, 'tables/full/res/fragnet_rec_own', f'rec_{x}.npy') for x in ('ok', 'aoff', 'atom', 'boff', 'bond')})
AHMED_RES = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code/fe_v4/res')
REV = set()
DNAME = 'p102_own_d_full.pt'
LBL = dict(Q='全 train', D='全 train', F='全 train')


def configure(rev):
    """--revert の部品を測る版の file に替える (SRC・DNAME・LBL を書き換える)"""
    global DNAME
    REV.clear(); REV.update(rev)
    assert REV <= {'Q', 'D', 'F'}, rev
    if 'Q' in REV:
        for k in ('single', 'merged'):
            for sd in (7, 17):
                SRC.pop(f'fp_{k}_all_qfull_s{sd}_last.pt')
                SRC[f'fp_{k}_all_q_s{sd}_last.pt'] = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p096-q', f'fp_{k}_all_q_s{sd}_last.pt')
    if 'D' in REV:
        SRC.pop('p102_own_d_full.pt')
        DNAME = 'p102_own_d_jh.pt'
        SRC[DNAME] = os.path.join(P102, 'dft/own_d_s11/dft_ema.pt')
    if 'F' in REV:
        for f in ('stageA.npz', 'stageB.txt'):
            SRC[f'fragnet/{f}'] = os.path.join(P102, 'tables/jh/res/fragnet', f)
    for c in REV:
        LBL[c] = 'J・H 抜き'


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rep(s, old, new, what, n=1):
    assert s.count(old) == n, (what, s.count(old), old[:100])
    return s.replace(old, new)


def build_ds():
    import pickle
    rk = pickle.load(open(SRC['p102_own3d_nodv.pkl'], 'rb'))
    assert len(rk['features']) == 141 and not any(f.startswith('derivation') for f in rk['features']) and len(rk['boosters']) == 4
    os.makedirs(os.path.join(DS, 'fragnet'), exist_ok=True)
    man = dict(prop='PROP-102 stage 4 (delta: self-trained engine 1; ranker without the derivation-table features)', sha256={}, files={})
    if REV:   # --revert なしは 10-25 の版と同じバイト列の MANIFEST (acc72e2c) にする (NB の cell 15 が MANIFEST の sha を持つ)
        man['reverted_to_jh_trained'] = sorted(REV)
    ah = {}
    for root, _, fs in os.walk(AHMED_RES):
        for f in fs:
            ah.setdefault(os.path.relpath(os.path.join(root, f), AHMED_RES), fsha(os.path.join(root, f)))
    for rel, src in SRC.items():
        dst = os.path.join(DS, rel)
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copyfile(src, dst)
        man['sha256'][rel] = fsha(dst)
        assert man['sha256'][rel] == fsha(src)
        man['files'][rel] = os.path.relpath(src, MAIN)
    # Ahmed の表と同じ中身の file (rec の一部) は記録する (LOADED は path で見る)
    man['same_bytes_as_ahmed_res'] = sorted(r for r, h in man['sha256'].items() if h in ah.values())
    assert not any(r.endswith(('stageA.npz', 'stageB.txt', 'rec_atom.npy')) for r in man['same_bytes_as_ahmed_res']), man['same_bytes_as_ahmed_res']
    json.dump(man, open(os.path.join(DS, 'MANIFEST.json'), 'w'), indent=1)
    lic = open(os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/LICENSE-NOTICE.txt')).read()
    i = lic.index('MIT License')
    open(os.path.join(DS, 'LICENSE-NOTICE.txt'), 'w').write(
        f'{DNAME} is fine-tuned by us (competition train data only) from the DreaMS self-supervised checkpoint '
        '(Bushuiev et al., Nature Biotechnology 2025; weights MIT / CC-BY-4.0, code MIT). Redistributed under the same terms with this attribution.\n'
        'All other files were trained / built by us from the competition train data and the candidate pool, with our own code.\n\n' + lic[i:])
    json.dump(dict(title='casmi26-p102-own', id=DS_ID, licenses=[dict(name='other')],
                   description=f'PROP-102 stage 4: self-trained engine-1 assets (FPNet Q {"x4" if "Q" in REV else "full-train x4"}, DreaMS fine-tune D, LightGBM ranker without '
                               'derivation features, fragnet tables). Built from competition train data only. No third-party trained weights.'),
              open(os.path.join(DS, 'dataset-metadata.json'), 'w'), indent=1)
    return man


def build_nb(man):
    nbb = json.load(open(os.path.join(os.path.dirname(BASE), 'nb_build.json')))
    bsha = fsha(BASE)
    assert bsha in json.dumps(nbb), f'probe v2 の NB の sha256 が nb_build.json に無い {bsha}'
    nb = json.load(open(BASE))
    C = nb['cells']
    S = lambda i: ''.join(C[i]['source'])  # noqa: E731
    i8 = [i for i, c in enumerate(C) if 'P096_Q_SHA = ' in ''.join(c['source'])]
    i15 = [i for i, c in enumerate(C) if ''.join(c['source']).startswith('# v1 engine exactly')]
    i36 = [i for i, c in enumerate(C) if ''.join(c['source']).startswith('# [PROP-102p 追加] LOADED の検査')]
    assert len(i8) == len(i15) == len(i36) == 1
    i8, i15, i36 = i8[0], i15[0], i36[0]
    qold_sha = {}
    for f in Q_OLD:
        qold_sha[f] = fsha(os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p096-q', f))
    new = {}
    for i in (i8, i15, i36):
        s = S(i)
        if 'Q' not in REV:
            for f in sorted(Q_OLD):
                s = s.replace(qold_sha[f], man['sha256'][f.replace('_q_', '_qfull_')])
            s = s.replace('fp_single_all_q_s', 'fp_single_all_qfull_s').replace('fp_merged_all_q_s', 'fp_merged_all_qfull_s')
        new[i] = s
    if 'Q' not in REV:
        assert all(h not in ''.join(new.values()) for h in qold_sha.values())
        assert new[i8].count('qfull') >= 6 and new[i15].count('qfull') >= 4 and new[i36].count('qfull') == 4, (new[i8].count('qfull'), new[i15].count('qfull'), new[i36].count('qfull'))
    else:   # Q は測る版 (casmi26-p096-q と同じバイト列) を casmi26-p102-own に同梱。名前・sha256 は probe v2 の NB のまま
        assert all(man['sha256'][f] == qold_sha[f] for f in Q_OLD) and 'qfull' not in ''.join(new.values())
    s = new[i8]
    s = rep(s, "Q の重みは private Dataset casmi26-p096-q", f"Q の重みは private Dataset casmi26-p102-own ({LBL['Q']} の Q、PROP-102s)", 'c8 doc')
    new[i8] = s
    # ---------------- cell 15
    s = new[i15]
    own_d_sha, rk_sha, man_sha = man['sha256'][DNAME], man['sha256']['p102_own3d_nodv.pkl'], fsha(os.path.join(DS, 'MANIFEST.json'))
    s = rep(s, "_FE102 = [os.path.join(V4MOD, m['file']) for m in MAN['fe_models'] if m['file'] == 'fe_D.pt']   # [PROP-102p] fe_A・fe_B は読まない\n"
               "assert [os.path.basename(p) for p in _FE102] == ['fe_D.pt'], _FE102\n"
               "V = v1engine.V1FE(E, _FE102, MAN['families'], device=dev)\n",
            f"{TAG} 置換] D = 自前の {DNAME} ({LBL['D']} の DreaMS fine-tune)。fe_A・fe_B・fe_D (Ahmed) は読まない\n"
            f"P102S_DS = os.path.dirname(find('p102_own3d_nodv.pkl'))\n"
            f"_FE102 = [os.path.join(P102S_DS, '{DNAME}')]\n"
            f"_P102_ON[0] = False\n"
            f"assert sha256(_FE102[0]) == '{own_d_sha}', '[p102s] 自前の D の sha256 が違う'\n"
            f"_P102_ON[0] = True\n"
            f"{TAG} 置換] fragnet の表 = 自前 ({'stageA・stageB は ' + LBL['F'] + '、rec_* は pool から自作' if 'F' in REV else 'stageA・stageB・rec_*'})。PoolRecords の既定の path は def のときに束縛されるので __defaults__ も替える\n"
            f"import fams.fragnet as _fn102s\n"
            f"_FRAG102S = os.path.join(P102S_DS, 'fragnet')\n"
            f"_fn102s.RES = _FRAG102S\n"
            f"_fn102s.PoolRecords.__init__.__defaults__ = (None, _FRAG102S)\n"
            f"{TAG} 置換] families から derivation を外す (並べ替えモデルが derivation の 19 列を使わない、submission-p102-s4-rule)\n"
            f"_FAM102S = [f for f in MAN['families'] if f != 'derivation']\n"
            f"assert _FAM102S == ['frag2', 'analog_struct', 'model_views', 'fragnet'], _FAM102S\n"
            f"V = v1engine.V1FE(E, _FE102, _FAM102S, device=dev)\n"
            f"assert 'derivation' not in V.mods and 'fams.derivation' not in sys.modules, '[p102s] derivation が import された'\n"
            f"assert V.mods['fragnet'] is _fn102s and _fn102s.RES == _FRAG102S, '[p102s] fragnet の RES の差し替え'\n", 'c15 D/fragnet/families')
    s = rep(s, "if 'derivation' in MAN['families']:\n", "if 'derivation' in V.mods:   # [PROP-102s] 外したので走らない (Ahmed の parity_fixture は自前の表と比べられない)\n", 'c15 self_test')
    s = rep(s, "slots A, B, D = Q s7, Q s17, fe_D", f"slots A, B, D = Q s7, Q s17, 自前の D ({LBL['D']})", 'c15 slots')
    i = s.index("P102P_OWN_SHA, P102P_MAN_SHA = '")
    j = s.index('\n', i)
    s = s[:i] + f"P102P_OWN_SHA, P102P_MAN_SHA = '{rk_sha}', '{man_sha}'" + s[j:]
    s = rep(s, "_own102 = find('p102_own_d_fix.pkl')\n", "_own102 = os.path.join(P102S_DS, 'p102_own3d_nodv.pkl')   # [PROP-102s] derivation 19 列なしの ranker\n", 'c15 own')
    s = rep(s, "assert len(RK['boosters']) == 4 and len(RK['features']) == 160 and int(RK['rounds']) == 500, '[p102p] own_d_fix の形'\n",
            "assert len(RK['boosters']) == 4 and len(RK['features']) == 141 and int(RK['rounds']) == 500, '[p102s] own3d_nodv の形'\n"
            "assert not any(f.startswith('derivation') for f in RK['features']), '[p102s] ranker が derivation の列を持つ'\n", 'c15 rk shape')
    s = rep(s, "# [PROP-102p 置換] ranker = 自前の own_d_fix (scripts/p102_fix.py、PROP-100 の own の行の ENS4 を直した列、160 特徴・500 round・seed 0-3)。ranker_v4b は読まない\n",
            f"{TAG} 置換] ranker = 自前の own3d_nodv (scripts/p102_s4.py、own3d_fix の行から derivation 19 列を除いた 141 特徴・500 round・seed 0-3)。ranker_v4b は読まない\n", 'c15 rk comment')
    new[i15] = s
    # ---------------- cell 36
    s = new[i36]
    s = s.replace("'p102_own_d_fix.pkl'", "'p102_own3d_nodv.pkl'")
    assert s.count("'p102_own3d_nodv.pkl'") == 2, s.count("'p102_own3d_nodv.pkl'")
    s = rep(s, "_FORBID102 = {", "_FORBID102 = {'fe_D.pt': '8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362', "
               + ('' if 'Q' in REV else ''.join(f"'{f}': '{h}', " for f, h in sorted(qold_sha.items())))
               + "'p102_own_d_fix.pkl': '3152d4c36a7d916732cd6e5894a87d7aaeed5d1f6ad2fc7f314dfc6b36c44245', ", 'c36 forbid')
    s = rep(s, "        if _bn in _FORBID102 or (_h is not None and _h in _FORBID102.values()):\n",
            "        if '/fe_v4/res/fragnet/' in _p or '/fe_v4/res/derivation/' in _p:   # [PROP-102s] Ahmed の fragnet・derivation の表 (path で見る)\n"
            "            _bad102L.append(f'{_who} が Ahmed の表を読んだ: {_p}')\n"
            "        if _bn in _FORBID102 or (_h is not None and _h in _FORBID102.values()):\n", 'c36 path')
    s = rep(s, "if _hm.get('fe_D.pt') != '8ae5bee2c978f4f01ea7cfe29b514cd3e9112006ab51aa8b13f20e26e9365362':\n"
               "    _bad102L.append('fe_D (測る版の範囲で Ahmed のまま) が LOADED に無い')\n",
            f"if _hm.get('{DNAME}') != '{own_d_sha}' or P102P_MAN['sha256'].get('{DNAME}') != '{own_d_sha}':\n"
            "    _bad102L.append('自前の D が LOADED に無いか MANIFEST と違う')\n"
            "for _f in ('fragnet/stageA.npz', 'fragnet/rec_ok.npy', 'fragnet/rec_aoff.npy', 'fragnet/rec_atom.npy', 'fragnet/rec_boff.npy', 'fragnet/rec_bond.npy'):\n"
            "    _p = os.path.join(P102S_DS, _f)\n"
            "    if _p not in _LM102 or (_LM102[_p] or sha256(_p)) != P102P_MAN['sha256'].get(_f):   # [PROP-102s v2] .npy は _W102 に無く LOADED の sha が None\n"
            "        _bad102L.append(f'自前の fragnet の {_f} が LOADED に無いか MANIFEST と違う')\n"
            "if sha256(os.path.join(P102S_DS, 'fragnet/stageB.txt')) != P102P_MAN['sha256'].get('fragnet/stageB.txt') or _fn102s.RES != _FRAG102S:\n"
            "    _bad102L.append('自前の fragnet の stageB (lightgbm が C で読むので LOADED に出ない) か RES が違う')\n"
            "if any(_p.endswith(('prior_tables.pkl', 'parity_fixture.pkl')) for _p in list(_LM102) + list(_LR102)) or 'fams.derivation' in sys.modules:\n"
            "    _bad102L.append('derivation の表が開かれたか fams.derivation が import された')\n", 'c36 own D/fragnet')
    new[i36] = s
    s = rep(s, "# 正の対照: 自前の ranker・Q 4 本・fe_D が読まれて", f"# 正の対照: 自前の ranker・Q 4 本 ({LBL['Q']})・D ({LBL['D']})・fragnet が読まれて", 'c36 comment')
    new[i36] = s
    i24 = [i for i, c in enumerate(C) if "               families=MAN['families'],\n" in ''.join(c['source'])]
    assert len(i24) == 1
    new[i24[0]] = rep(S(i24[0]), "               families=MAN['families'],\n", "               families=globals().get('_FAM102S', MAN['families']),   # [PROP-102s] derivation を外した組 (cell 26 の合成の陽性対照は別の名前空間で exec するので globals から)\n", 'c24 families')
    for i, s in new.items():
        C[i] = dict(C[i], source=s.splitlines(True))
    os.makedirs(OUTD, exist_ok=True)
    json.dump(nb, open(os.path.join(OUTD, NBNAME), 'w'), indent=1, ensure_ascii=False)
    km = json.load(open(os.path.join(os.path.dirname(BASE), 'kernel-metadata.json')))
    ds = [d for d in km['dataset_sources'] if d not in ('kanekotakafumi/casmi26-p096-q', 'kanekotakafumi/casmi26-p102p-own')] + [DS_ID]
    assert len(ds) == len(km['dataset_sources']) - 1
    km.update(id=f'kanekotakafumi/{SLUG}', title=SLUG, code_file=NBNAME, dataset_sources=ds, enable_gpu=False)
    json.dump(km, open(os.path.join(OUTD, 'kernel-metadata.json'), 'w'), indent=1)
    out = dict(revert=sorted(REV), base=BASE, base_sha=bsha, out_sha=fsha(os.path.join(OUTD, NBNAME)), changed_cells=sorted(new), dataset=DS_ID,
               manifest_sha=man_sha, ranker_sha=rk_sha, own_d_sha=own_d_sha, dataset_sources=ds,
               cell_sha={i: hashlib.sha256(''.join(c['source']).encode()).hexdigest() for i, c in enumerate(C)})
    json.dump(out, open(os.path.join(OUTD, 'nb_build.json'), 'w'), indent=1)
    print('[p102s nb]', json.dumps({k: out[k] for k in ('out_sha', 'changed_cells', 'manifest_sha', 'ranker_sha', 'dataset_sources')}, ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--revert', default='', help='測る版に戻す部品 (Q・D・F の組、例 Q)')
    configure(set(ap.parse_args().revert))
    m = build_ds()
    print('[p102s ds]', json.dumps(dict(n=len(m['sha256']), same_bytes_as_ahmed_res=m['same_bytes_as_ahmed_res'])))
    build_nb(m)
