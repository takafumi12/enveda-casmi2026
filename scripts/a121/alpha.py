"""a121.alpha (α だけ): A の表で v5 の c12 の入力 (BASE = e1・PC・ENG = e2) と c15 の _ag86 の rank を p119-rule の list_rule (alpha_d)
で変換する。手元の再生 (p119_lists.transform の alpha_d、P119_A_SRC = A′) の逐語で、rdkit を import しない (NB の主プロセスと .venv の
両方から呼ぶ)。

  所属 = 候補の key が A の表の A_a_inB の key に居るか (e1・e2・_ag86 の rank を絞る)
  PC   = 集合 ∩ pass 2 ∖ pool (A_a_inB ∧ from_pc ∧ ¬f_pool) を A_a の降順 (同点は表の順) に、文字列・S・知名度は deep_* (key ごとの
         S の最大の entry)。S = 先頭の S、top_pop = 先頭の知名度 (空なら 0.0)
  _ag86 = 除いた entry の数だけ順位を上げる (dict に無い候補は詰めない)。SMILES の key は BASE・ENG・PC・deep の表から、無ければ keyfn
  A を作れない分子 (表に行が無い) は v5 の list のまま (info の cannot)
"""
import bisect

COLS = ['molecule_id', 'key', 'A_a', 'A_a_inB', 'from_pc', 'f_pool', 'deep_smi', 'deep_S', 'deep_pop']


def lane_sets(A):
    """A の表 (DataFrame、COLS を含む) → dict(inB, horder, deep, built)"""
    a = A[COLS].copy()
    a['molecule_id'] = a.molecule_id.astype(str); a['key'] = a.key.astype(str)
    inB = a[a.A_a_inB].groupby('molecule_id').key.agg(set).to_dict()
    S = a[a.A_a_inB & a.from_pc & ~a.f_pool].sort_values(['molecule_id', 'A_a'], ascending=[True, False], kind='stable')
    horder = S.groupby('molecule_id').key.agg(list).to_dict()
    d = a[a.deep_smi.notna()]
    assert d.deep_S.notna().all() and d.deep_pop.notna().all(), 'a121.alpha: deep_S / deep_pop に欠け'
    deep = {}
    for m, k, s_, S_, p_ in zip(d.molecule_id, d.key, d.deep_smi, d.deep_S, d.deep_pop):
        deep.setdefault(m, {})[k] = (str(s_), float(S_), float(p_))
    assert sum(map(len, inB.values())) > 0, 'a121.alpha: 集合が空 (配線)'
    return dict(inB=inB, horder=horder, deep=deep, built=set(a.molecule_id))


def deep_pc_list(St, m):
    dd = St['deep'].get(m) or {}
    ks = [k for k in St['horder'].get(m, []) if k in dd]
    return [dd[k][0] for k in ks], [float(dd[k][1]) for k in ks], ks, [float(dd[k][2]) for k in ks]


def _smi2key(b, p, e, dd):
    t = {}
    if b:
        t.update(zip(b[0], b[1]))
    e = e or {}
    t.update(zip(e.get('smiles') or [], e.get('keys') or []))
    p = p or {}
    t.update(zip(p.get('pc') or [], p.get('pc_keys') or []))
    for k, v in (dd or {}).items():
        t.setdefault(v[0], k)
    return t


def transform(St, m, b0, p0, e0, ag0, keyfn):
    """1 分子の (BASE, PC, ENG, AG) を alpha_d の規則で返す。b0 = (smis, keys, lib_max, scs, forms)、p0 = pc_lists の 1 分子、
    e0 = eng_lists の 1 分子、ag0 = _ag86 の 1 分子。返り値 (b, p, e, ag, info)"""
    if m not in St['built']:
        return b0, p0, e0, ag0, dict(cannot=True)
    s = St['inB'].get(m, set())
    mem = lambda k: k in s
    idx = [i for i, k in enumerate(b0[1]) if mem(k)]
    b = ([b0[0][i] for i in idx], [b0[1][i] for i in idx], b0[2], [b0[3][i] for i in idx], [b0[4][i] for i in idx])
    e = e0
    if e0:
        ix = [i for i, k in enumerate(e0['keys']) if mem(k)]
        e = dict(e0, smiles=[e0['smiles'][i] for i in ix], keys=[e0['keys'][i] for i in ix])
    ag = ag0
    n_unk = 0
    if ag0:
        t = _smi2key(b0, p0, e0, St['deep'].get(m))
        r = ag0.get('rank') or {}
        for x in r:
            if x not in t:
                t[x] = keyfn(x); n_unk += 1
        keep = lambda x: mem(t[x])
        rem = sorted(v for x, v in r.items() if not keep(x))
        ag = dict(ag0, rank={x: v - bisect.bisect_left(rem, v) for x, v in r.items() if keep(x)})
    p = p0
    info = dict(n_unk=n_unk)
    if p0 is not None:
        pc, fz, kk, pp = deep_pc_list(St, m)
        p = dict(p0, pc=pc, pc_fz=fz, pc_keys=kk)
        p['S'] = fz[0] if fz else 0.0
        p['top_pop'] = pp[0] if pp else 0.0
        info.update(pc_n=len(pc), pc_top_changed=bool(pc[:1] != p0['pc'][:1]))
    return b, p, e, ag, info
