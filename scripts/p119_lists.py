"""PROP-119: 腕ごとに v5 の c12 の入力 (BASE = e1 60・PC・ENG = e2 40・_ag86 の rank) を A の集合に合わせる変換 (rdkit を import しない:
.venv の p119_prep と .venv_fwd の p119_alpha の両方から読む)。規則は experiments/evidence/p119-rule/rules.json の list_rule。

所属 = 候補の key が a_out (`p118-aout`) の A_a_inB の key に居るか。key は保存の key (BASE・ENG・pc_lists) と probe の再実行の key、
_ag86 の rank の SMILES は上の表から引く (無ければ keyfn = chem.score_key)。
"""
import json, os, pickle

import p114_spec as SP

ARMS = ['alpha_id', 'alpha_d', 'alpha_f', 'alpha_U', 'alpha_e1', 'alpha_e2', 'alpha_keep']
DEEP = os.path.join(SP.PR, 'p119/pc_deep')


def load_lane(name, deep_tag=''):
    import pandas as pd
    sp = SP.spec(name)
    kw = sp['kw']
    B = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{name}.pkl'), 'rb'))
    PC = json.load(open(os.path.join(kw, 'pc_lists.json')))
    ENG = json.load(open(os.path.join(kw, 'eng_lists.json')))
    AG = json.load(open(os.path.join(kw, 'p086_agree.json')))
    dp = json.load(open(os.path.join(DEEP, f'{name}{"_" + deep_tag if deep_tag else ""}.json')))['mol']
    asrc = os.environ.get('P119_A_SRC')   # PROP-121: A′ の表の dir (集合と深い PC を A′ から。既定は a_out と pc_deep)
    if asrc:
        a = pd.read_parquet(os.path.join(asrc, f'{name}.parquet'), columns=['molecule_id', 'key', 'A_a', 'A_a_inB', 'from_pc', 'f_pool', 'deep_smi', 'deep_S', 'deep_pop'])
    else:
        a = pd.read_parquet(os.path.join(SP.PR, 'p118/a_out', f'{name}.parquet'), columns=['molecule_id', 'key', 'A_a', 'A_a_inB', 'from_pc', 'f_pool'])
    a['molecule_id'] = a.molecule_id.astype(str); a['key'] = a.key.astype(str)
    if asrc:   # deep = A′ の PC の entry (key ごとの S の最大)。v5・pc50_keys は p119 の pc_deep のまま (alpha_id・alpha_U 用、A に依らない)
        d = a[a.deep_smi.notna()]
        assert len(d) > 0, f'{name}: A′ に深い PC の entry が無い (配線)'
        assert d.deep_S.notna().all() and d.deep_pop.notna().all(), f'{name}: deep_S / deep_pop に欠け'
        dd = {}
        for m, k, s_, S_, p_ in zip(d.molecule_id, d.key, d.deep_smi, d.deep_S, d.deep_pop):
            dd.setdefault(m, {})[k] = [str(s_), float(S_), float(p_)]
        dp = {m: dict(dp.get(m) or {}, deep=dd.get(m, {})) for m in set(dp) | set(dd)}
    inB = a[a.A_a_inB].groupby('molecule_id').key.agg(set).to_dict()
    S = a[a.A_a_inB & a.from_pc & ~a.f_pool].sort_values(['molecule_id', 'A_a'], ascending=[True, False], kind='stable')
    horder = S.groupby('molecule_id').key.agg(list).to_dict()   # H′ の順 (同点は表の順 = stable)
    assert sum(map(len, inB.values())) > 0, f'{name}: 集合が空 (配線)'
    built = set(a.molecule_id) if asrc else None   # PROP-121: A を作れない分子 (表に行が無い) は NB と同じく v5 の list のまま
    return dict(name=name, BASE=B, PC=PC, ENG=ENG, AG=AG, deep=dp, inB=inB, horder=horder, a_src=asrc or 'p118/a_out', built=built)


def _smi2key(D, m):
    t = {}
    b = D['BASE'].get(m)
    if b:
        t.update(zip(b[0], b[1]))
    e = D['ENG'].get(m) or {}
    t.update(zip(e.get('smiles') or [], e.get('keys') or []))
    p = D['PC'].get(m) or {}
    t.update(zip(p.get('pc') or [], p.get('pc_keys') or []))
    for k, v in ((D['deep'].get(m) or {}).get('deep') or {}).items():
        t.setdefault(v[0], k)
    return t


def deep_pc_list(D, m):
    """集合 ∩ pass 2 ∖ pool を H′ の順に (probe の再実行で見つかった key だけ)。返り値 = (pc, pc_fz, pc_keys, pc_pop)"""
    dd = (D['deep'].get(m) or {}).get('deep') or {}
    ks = [k for k in D['horder'].get(m, []) if k in dd]
    return [dd[k][0] for k in ks], [float(dd[k][1]) for k in ks], ks, [float(dd[k][2]) for k in ks]


def _filt_base(b, keep):
    idx = [i for i, k in enumerate(b[1]) if keep(k)]
    return ([b[0][i] for i in idx], [b[1][i] for i in idx], b[2], [b[3][i] for i in idx], [b[4][i] for i in idx])


def _filt_ag(ag, keep_smi):
    if not ag:
        return ag
    r = ag.get('rank') or {}
    rem = sorted(v for s, v in r.items() if not keep_smi(s))
    import bisect
    nr = {s: v - bisect.bisect_left(rem, v) for s, v in r.items() if keep_smi(s)}   # 除いた entry の分だけ上げる (dict に無い候補は分からないので詰めない)
    return dict(ag, rank=nr)


def transform(arm, D, m, keyfn=None):
    """1 分子の (BASE, PC, ENG, AG) を腕の規則で返す。info = 記録用"""
    b0, p0, e0, ag0 = D['BASE'][m], D['PC'].get(m), D['ENG'].get(m), D['AG'].get(m)
    dv = (D['deep'].get(m) or {}).get('v5') or {}
    s = D['inB'].get(m, set())
    if D.get('built') is not None and m not in D['built'] and arm != 'alpha_id':
        return b0, p0, e0, ag0, dict(cannot=True)
    if arm == 'alpha_id':
        mem = lambda k: True
    elif arm == 'alpha_U':
        uk = set(list(dict.fromkeys(b0[1]))[:20]) | set((D['deep'].get(m) or {}).get('pc50_keys') or []) | set((e0 or {}).get('keys') or [])
        mem = lambda k: k in uk
    else:
        mem = lambda k: k in s
    f_e1 = arm in ('alpha_id', 'alpha_d', 'alpha_f', 'alpha_U', 'alpha_e1', 'alpha_keep')
    f_e2 = arm in ('alpha_id', 'alpha_d', 'alpha_f', 'alpha_U', 'alpha_e2', 'alpha_keep')
    b = _filt_base(b0, mem) if f_e1 else b0
    e = e0
    if f_e2 and e0:
        ix = [i for i, k in enumerate(e0['keys']) if mem(k)]
        e = dict(e0, smiles=[e0['smiles'][i] for i in ix], keys=[e0['keys'][i] for i in ix])
    ag = ag0
    if f_e2 and ag0:
        t = _smi2key(D, m)
        n_unk = [0]

        def ks(x):
            if x not in t:
                assert keyfn is not None, 'rank の SMILES の key が表に無い (keyfn が要る)'
                t[x] = keyfn(x); n_unk[0] += 1
            return t[x]
        ag = _filt_ag(ag0, lambda x: mem(ks(x)))
    p = p0
    info = {}
    if p0 is not None and arm in ('alpha_id', 'alpha_d', 'alpha_f', 'alpha_U', 'alpha_keep'):
        if arm == 'alpha_d' or arm == 'alpha_keep':
            pc, fz, kk, pp = deep_pc_list(D, m)
        else:
            pops = dv.get('pc_pop') or []
            assert len(pops) == len(p0['pc']) or not p0['pc'], f'{m}: probe の再実行の 25 本と pc_lists の本数が違う'
            ix = [i for i, k in enumerate(p0['pc_keys']) if mem(k)]
            pc, fz, kk, pp = [p0['pc'][i] for i in ix], [p0['pc_fz'][i] for i in ix], [p0['pc_keys'][i] for i in ix], [pops[i] for i in ix]
        p = dict(p0, pc=pc, pc_fz=fz, pc_keys=kk)
        if arm == 'alpha_keep':
            p['S'], p['top_pop'] = p0.get('S'), p0.get('top_pop')
        else:
            p['S'] = fz[0] if fz else 0.0
            p['top_pop'] = pp[0] if pp else 0.0
        info = dict(pc_n=len(pc), pc_top_changed=bool(pc[:1] != p0['pc'][:1]))
    return b, p, e, ag, info
