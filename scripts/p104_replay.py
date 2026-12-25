"""PROP-104 段 0: δ′4 の提出 NB の下流 (cell 12 の gl_of 以降 → v4 → fraggap → c19 → XF → rank2 → stereo 除去) を CPU で再生する腕。
(.venv_fwd、rdkit 2025.3.6)。p079_replay.run_arm の型だが、セルは PROP-097 の NB でなく **δ′4 の提出 NB そのもの**、入力は **T0 の run の capture**:
  名前空間 = data/processed/p104/t0/<panel>/capture/cell12.pkl (cell 12 の後の状態: BASE・ENG・PC・GL_SCORES・ICE_SCORES・定数)
  2 回目の GL = capture/cell26.pkl の GL2_SCORES (足りない候補は None = XF は動かさない側、数を記録)
  合意の表 = T0 の kroot/kaggle/working/p086_agree.json
腕 (knob 以外は base と同じ):
  base       : そのまま (T0 identity: post の 25 本の key の列 = T0 の submission.csv、v4・c19 は capture の sub・out とも照合)
  mu<v>      : BASE を知名度の前の点から μ = v で並べ直す (p104_t1_mu.order_at、cell 10 と同じ並べ替え)
  tau<a>_<b> : 枠の昇格の閾値 τ′ (143.1243・653.0493) を a・b に
  alpha<v>   : c19 の融合の ALPHA 0.6 を v に
  gate<th>   : (PROP-107) cell 15 の promote に門 (scripts/p107_gate.py、th 0 = identity control)
GL/ICE の点が無い候補は None (欠測の数を腕ごとに記録、base の 2 倍を超えたら記録して止める — p104-rule-amend)。
出力: data/processed/p104/replay/<panel>/{variants.parquet, meta.json, exec_<arm>.log}
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p104_replay.py --panel e180_400 --arms base,mu0.085,alpha0.8 [--mids pep_free]
"""
import argparse, contextlib, copy, gc, io, json, os, pickle, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
NB = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p103s-src/casmi26-p103s.ipynb')
T0 = os.path.join(MAIN, 'processed/p104/t0')
OUT = os.path.join(MAIN, 'processed/p104/replay')
MI_OLD = ("@lru_cache(maxsize=150000)\ndef metric_identity(smiles):\n    key = canonicalize_smiles_to_ik14(smiles)\n"
          "    return (key, heavy_atom_composition(smiles)) if key else None\n")
MI_NEW = ("def metric_identity(smiles):   # [p104 再生] 腕をまたぐ memo (値は lru_cache 版と同じ)\n    if smiles in _MI104:\n        return _MI104[smiles]\n"
          "    key = canonicalize_smiles_to_ik14(smiles)\n    r = (key, heavy_atom_composition(smiles)) if key else None\n    _MI104[smiles] = r\n    return r\n")
TAU150, TAU600 = '143.1243', '653.0493'


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__['_state'] = st


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith('casmi.engine'):
            return _Stub
        return super().find_class(module, name)


def cap(panel, cell):
    with open(os.path.join(T0, panel, 'capture', f'cell{cell}.pkl'), 'rb') as f:
        return _U(f).load()['names']


def one(cells, h):
    ii = [i for i, c in enumerate(cells) if c.startswith(h)]
    assert len(ii) == 1, (h, ii)
    return ii[0]


def mu_base(BASE, mu, panel):
    """BASE の scs (= z_ + 0.15·pop) から z_ を戻し、μ で並べ直した BASE を返す (smis・keys・scs・forms を同じ順に)"""
    import numpy as np
    import p104_t1_mu as M
    k2p, POP = M.pool('v1')
    out, n_moved = {}, 0
    for m, v in BASE.items():
        smis, keys, lib, scs, forms = list(v[0]), list(v[1]), v[2], list(v[3]), list(v[4])
        if len(smis) < 2:
            out[m] = v; continue
        gen = np.array([str(f).endswith('|gen') for f in forms])
        pop = np.array([0.0 if g else float(POP[k2p[k]]) if k in k2p else 0.0 for k, g in zip(keys, gen)])
        z = np.array(scs, float) - M.MU0 * pop
        o0 = M.order_at(z, pop, gen, M.MU0)
        assert list(o0) == list(range(len(smis))), f'{panel} {m}: μ 0.15 の並べ直しが保存の順と違う (z_ の戻しの誤り)'
        o = M.order_at(z, pop, gen, mu)
        n_moved += int(keys[o[0]] != keys[0])
        sc = z + mu * np.where(gen, 0.0, pop)
        out[m] = ([smis[i] for i in o], [keys[i] for i in o], lib, [float(sc[i]) for i in o], [forms[i] for i in o])
    return out, n_moved


def _miss_counter(MISS):
    """rerank の入力で、同じ式の 2 本以上の群 (上位 top_n) にいる候補のうち、その分子で空でない点の dict に無い候補を数える。
    kind = 'ice' (fuse.rerank の dict か rerank_multi の 1 つ目) / 'gl' (rerank_multi の 2 つ目以降)。base との比で止める (p104-rule-amend)"""
    def cnt(kind, smis, keys, formulas, sc, top_n):
        if not isinstance(sc, dict) or not sc:
            return
        m = min(int(top_n), len(smis))
        g = {}
        for i in range(m):
            g.setdefault(formulas[i], []).append(i)
        for idx in g.values():
            if len(idx) < 2:
                continue
            for i in idx:
                MISS[kind + '_cand'] += 1
                v = sc.get(smis[i])
                if v is None and keys is not None:
                    v = sc.get(keys[i])
                MISS[kind + '_missing'] += int(v is None)
    return cnt


def run_arm(panel, arm, cells, NS0, GL2, mids, od, MI):
    import pandas as pd
    t0 = time.time()
    gl2_log = []

    def fake_run_gl(pkg_dir, items, workdir='', **kw):
        o = {}
        for it in items:
            m, cs = it['mid'], list(it['cands'])
            sv = GL2.get(m) or {}
            gl2_log.append(dict(molecule_id=m, n_missing=sum(c not in sv for c in cs)))
            o[m] = {c: sv.get(c) for c in cs}
        return o
    ns = dict(NS0)
    for k in ('BASE', 'PC', 'te'):
        ns[k] = copy.deepcopy(NS0[k])
    gl_mod = types.SimpleNamespace(**{k: getattr(NS0['gl_fuse'], k) for k in dir(NS0['gl_fuse']) if not k.startswith('__')})
    gl_mod.run_gl = fake_run_gl
    MISS = dict(ice_cand=0, ice_missing=0, gl_cand=0, gl_missing=0)
    cnt = _miss_counter(MISS)
    _rm0 = NS0['gl_fuse'].rerank_multi
    _ir0 = NS0['ice_fuse'].rerank

    def rerank_multi(smis, keys, scs, forms, dicts, lams, top_n=60, **kw):
        for j, d in enumerate(dicts):
            cnt('ice' if j == 0 else 'gl', smis, keys, forms, d, top_n)
        return _rm0(smis, keys, scs, forms, dicts, lams, top_n=top_n, **kw)

    def ice_rerank(smis, keys, scs, forms, d, lam=0.5, top_n=60, **kw):
        cnt('ice', smis, keys, forms, d, top_n)
        return _ir0(smis, keys, scs, forms, d, lam=lam, top_n=top_n, **kw)
    gl_mod.rerank_multi = rerank_multi
    ice_mod = types.SimpleNamespace(**{k: getattr(NS0['ice_fuse'], k) for k in dir(NS0['ice_fuse']) if not k.startswith('__')})
    ice_mod.rerank = ice_rerank
    ns.update(_P104_FSC={}, gl_fuse=gl_mod, ice_fuse=ice_mod, _MI104=MI, __name__='__main__', T0=time.time())
    i12, i15, ifg, i19 = one(cells, '# --- CLAW FIX'), one(cells, '# [PROP-033 置換 A+p4'), one(cells, '# [PROP-060 追加: fraggap'), one(cells, '# [PROP-042 置換: cell 19')
    ixf, ir2, ir2h, ipost = one(cells, '# [PROP-062 追加 (採点経路)]'), one(cells, '# [PROP-068 追加 (採点経路)]'), one(cells, '# [PROP-068 追加] rank2 の健全性'), one(cells, '# [PROP-026 追加] 採点経路の唯一の改変')
    c12 = cells[i12][cells[i12].index('def gl_of(m):'):].replace("'/kaggle/working/", "'" + os.path.join(T0, panel, 'kroot/kaggle/working') + '/')   # N1 の raw も T0 から
    kw = os.path.join(T0, panel, 'kroot/kaggle/working')
    c15 = cells[i15]
    assert c15.count("'/kaggle/working/p086_agree.json'") == 1
    c15 = c15.replace('/kaggle/working/', kw + '/')     # 合意の表・ICE/GL の meta は T0 の run の /kaggle/working から
    c19 = cells[i19]
    assert c19.count(MI_OLD) == 1 and c19.count('ALPHA, KRR = 0.6, 3.0') == 1
    c19 = c19.replace(MI_OLD, MI_NEW)
    F2 = '            fsm, fk, fsc = fuse2(vs, e[\'smiles\'], e[\'keys\'])\n'
    assert c19.count(F2) == 1
    c19 = c19.replace(F2, F2 + '            _P104_FSC[str(mid)] = dict(zip(fsm, (float(x) for x in fsc)))   # [p104] T2 の同点 (融合の点) の記録\n')
    fgc = cells[ifg]
    assert fgc.count("'/kaggle/working") == 3
    fgc = fgc.replace("'/kaggle/working", "'" + od)
    cxf = cells[ixf].replace("'/kaggle/working/", "'" + od + '/')
    for part in arm.split('+'):     # 組合せの腕 (例 mu0.175+tau142.3911_621.4675+alpha0.8)
        if part.startswith('alpha'):
            c19 = c19.replace('ALPHA, KRR = 0.6, 3.0', f'ALPHA, KRR = {float(part[5:])}, 3.0')
        elif part.startswith('tau'):
            a, b = part[3:].split('_')
            assert c15.count(TAU150) >= 1, c15.count(TAU150)
            c15 = c15.replace(TAU150, a)
            ns['REL_TH'] = float(b)
        elif part.startswith('gate'):     # [PROP-107] promote の門 (gate<th>、th 0 = identity control)
            import p107_gate
            c15 = p107_gate.patch_c15(c15, c19, MI_NEW, int(part[4:]))
        elif part.startswith('mu'):
            ns['BASE'], nmv = mu_base(ns['BASE'], float(part[2:]), panel)
            ns['_p104_mu_moved'] = nmv
        else:
            assert part == 'base', part
    seq = [('c12', c12), ('v4', c15), ('fg', fgc), ('c19', c19), ('xf', cxf), ('r2', cells[ir2]), ('r2h', cells[ir2h]), ('post', cells[ipost])]
    rows, cwd = [], os.getcwd()
    os.chdir(od)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            for st, code in seq:
                exec(compile(code, f'{panel}:{arm}:{st}', 'exec'), ns)
                f = {'v4': 'submission.csv', 'c19': 'submission.csv', 'xf': 'submission.csv', 'post': 'submission.csv', 'r2': 'submission_p68.csv'}.get(st)
                if f:
                    s = pd.read_csv(f)
                    rows += [(arm, st, str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
    finally:
        os.chdir(cwd)
    L = log.getvalue()
    with open(os.path.join(od, f'fsc_{arm}.pkl'), 'wb') as f:
        pickle.dump(ns['_P104_FSC'], f)
    open(os.path.join(od, f'exec_{arm}.log'), 'w').write(L)
    assert 'fused ICE rerank failed' not in L and 'FRAG FAILED' not in L and 'gl rerank failed' not in L, f'{panel}:{arm}: except'
    assert '[p068] HEALTH_OK' in L, f'{panel}:{arm}: rank2 の健全性が通らない'
    meta = dict(arm=arm, merge=dict(ns['stats']), xf=dict(ns['P62']), r2=dict(ns['P68']), n_c19_fail=int(ns['N_C19_FAIL']),
                n_fg_reordered=int(ns['N_FG_REORDERED']), mu_moved_top1=ns.get('_p104_mu_moved'),
                gl2_missing_mol=len({g['molecule_id'] for g in gl2_log if g['n_missing']}),
                gl2_missing_cand=int(sum(g['n_missing'] for g in gl2_log)), miss=dict(MISS), secs=round(time.time() - t0, 1))
    if '_G107' in ns:     # [PROP-107] 門の数と門を通った分子
        meta.update(g107=dict(ns['_G107']), g107_mids=list(ns['_G107_MIDS']))
    return rows, meta


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p071_replay as R
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--arms', default='base')
    ap.add_argument('--tag', default='')
    ap.add_argument('--mids', default='', help="'pep_free' = mb116 の非ペプチド 32 分子だけ (i6_per_molecule の pep、32 を assert)")
    a = ap.parse_args()
    panel, arms = a.panel, a.arms.split(',')
    od = os.path.join(OUT, panel + (f'_{a.tag}' if a.tag else ''))
    od += '_pepfree' if a.mids == 'pep_free' else ''
    os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'variants.parquet')), f'{od} に出力が既にある'
    raw = json.load(open(NB))
    cells = [''.join(c['source']) for c in raw['cells'] if c['cell_type'] == 'code']
    chem, ice_fuse, gl_fuse = R._mods()
    C = cap(panel, 12)        # cell 12 が新たに束縛した名前だけ (GL_SCORES・ICE_SCORES・GL_LAM・N1 …)
    NS0 = {k: v for k, v in C.items() if not isinstance(v, (_Stub, types.ModuleType))}
    kw = os.path.join(T0, panel, 'kroot/kaggle/working')
    PS = os.path.join(MAIN, 'processed/p103/s3/psmoke', panel.split('_fail')[0], 'capture/cell10.pkl')   # T0 が inject した engine 1
    with open(PS, 'rb') as f:
        NS0['BASE'] = _U(f).load()['names']['BASE']
    NS0['ENG'] = json.load(open(os.path.join(kw, 'eng_lists.json')))
    NS0['PC'] = json.load(open(os.path.join(kw, 'pc_lists.json')))
    te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', panel.split('_fail')[0], 'test.parquet'))
    te['molecule_id'] = te.molecule_id.astype(str)
    if a.mids == 'pep_free':
        I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
        keep = set(I6[(I6.panel == panel.split('_fail')[0]) & ~I6.pep.astype(bool)].molecule_id.astype(str))
        assert panel.startswith('mb116') and len(keep) == 32, (panel, len(keep))
        te = te[te.molecule_id.isin(keep)].reset_index(drop=True)
        assert te.molecule_id.nunique() == 32
        NS0['BASE'] = {m: v for m, v in NS0['BASE'].items() if str(m) in keep}     # cell 12 の後半は BASE の全分子を回す
        assert len(NS0['BASE']) == 32, len(NS0['BASE'])
    elif a.mids:
        raise SystemExit(f'--mids {a.mids} は未対応')
    NS0['te'] = te
    # cell 1 の定数 (提出 NB の値、capture に無い)
    NS0.update(LIB_TAU=0.9, REL_TH=653.0493, TOPN=60, ICE_LAM=1.0, ICE_BUDGET=5400, ICE_PC=True,
               SLOTS_AGG=[2, 4, 6, 8, 10], SLOTS_GENTLE=[4, 8, 12, 16, 20], COMP=os.path.join(od, 'comp'), MAN={'families': None}, n_err=0)
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    pd.DataFrame({'molecule_id': list(dict.fromkeys(te.molecule_id)), 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    assert NS0['BASE'] and NS0['ENG'] and NS0['PC'] and NS0.get('GL_SCORES') is not None, '入力が無い'
    # cell 12 の前半 (ICE の入力作り、再生では走らせない) が PC に足す pc_form を同じ式で (門の外 = lib_max < LIB_TAU の分子だけ)
    def _form(x):
        try:
            return CalcMolFormula(Chem.MolFromSmiles(x))
        except Exception:
            return x
    n_pf = 0
    for m, p in NS0['PC'].items():
        if p and p.get('pc') and m in NS0['BASE'] and NS0['BASE'][m][2] < NS0['LIB_TAU']:
            p['pc_form'] = [_form(x) for x in p['pc']]; n_pf += 1
    assert n_pf > 0, 'pc_form を足した分子が 0 (配線)'
    NS0.update(ice_stats=dict(molecules=0, changed_top25=0, changed_top1=0), gl_stats=dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0))
    GL2 = cap(panel, 26).get('GL2_SCORES') or {}
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    NS0.update(np=__import__('numpy'), pd=pd, json=json, os=os, sys=sys, gc=gc, time=time, chem=chem, ice_fuse=ice_fuse, gl_fuse=gl_fuse,
               torch=torch_stub, _Ch2=Chem, _CMF2=CalcMolFormula, IS_RERUN=True, _sig='p104-replay', dev='cpu')
    for k in ('te', 'ICE_SCORES', 'GL_SCORES', 'REL_TH', 'LIB_TAU', 'TOPN', 'GL_LAM', 'SLOTS_AGG'):
        assert k in NS0, f'capture に {k} が無い'
    mids = list(dict.fromkeys(NS0['te'].molecule_id.astype(str)))
    sub = pd.read_csv(os.path.join(T0, panel, 'kroot/kaggle/working/submission.csv'))
    T0S = dict(zip(sub.molecule_id.astype(str), sub.smiles.astype(str)))
    MI, allrows, metas = {}, [], {}
    for arm in arms:
        rows, meta = run_arm(panel, arm, cells, NS0, GL2, mids, od, MI)
        P = {m: x for _, st, m, x in rows if st == 'post'}
        meta['post_str_diff_vs_t0'] = sum(P[m] != T0S[m] for m in mids)
        metas[arm] = meta
        allrows += rows
        print(f'[p104 replay] {panel} {arm}', json.dumps(meta, ensure_ascii=False, default=str), flush=True)
    pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'variants.parquet'), index=False)
    json.dump(dict(panel=panel, n_mol=len(mids), arms=metas), open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
    print(f'[p104 replay] {panel} ALL DONE', flush=True)
    if 'base' in metas:     # 出力を書いてから止める (照合に使う)
        b = metas['base']['miss']
        for arm, mt in metas.items():
            for k in ('ice', 'gl'):
                if b[k + '_missing'] > 0 and mt['miss'][k + '_missing'] > 2 * b[k + '_missing']:
                    print(f'[p104 replay] STOP {panel} {arm}: {k} の欠測 {mt["miss"][k + "_missing"]} > base の 2 倍 ({b[k + "_missing"]})', flush=True)
                    raise SystemExit(3)
        assert metas['base']['post_str_diff_vs_t0'] == 0, f'T0 identity: base の post が T0 の submission と {metas["base"]["post_str_diff_vs_t0"]} 分子で違う (文字列の完全一致 = key の列の一致より強い)'


if __name__ == '__main__':
    main()
