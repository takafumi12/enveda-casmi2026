"""PROP-134 段 0: 構造の台帳 roles_v1 を作る (CPU だけ、学習しない)。規則は ledger p134-rule (値の前に凍結) に従う。
段は 3 つ (中間物は data/processed/p134/roles_work/、git 外):
  --stage struct (.venv)  : 節点 (材料 ∪ enveda-180 の材料 ∪ fold J ∪ 使った構造 ∪ 守りの正解) の Tc >= 0.85 の辺と連結成分 (塊) を作り、
                            成分の大きさを出し、構造ごとの属性 (印・窓の内の印・COCONUT・MSG・PubChem・C1 の候補・使った) と
                            問いだけ外す候補の問いの単位 (tasks.parquet) を書く
  roles_r95.py (.venv_fwd): tasks の問いごとに写し (R95 ∪ 同じ測定 ∪ 1.007 Da の対) と写しでない参照の数 (r95.parquet)
  --stage alloc (.venv)   : FC1 -> EV1 -> HOLDX の順に取り分け (塊と直接の近傍で)、roles_v1 の表・K1〜K3・SE の見込み・§2.4 の表・交差の行数を
                            data/processed/splits/roles_v1/ と experiments/evidence/p134-roles/roles.json に書く (集計だけ)
usage:
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p134/roles.py --stage struct
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p134/roles_r95.py
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p134/roles.py --stage alloc
"""
import argparse, json, os, sys, time, zlib
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed'); SPLIT = os.path.join(PR, 'splits/split_v2')
AUD = os.path.join(PR, 'p134/audit'); WK = os.path.join(PR, 'p134/roles_work'); RV = os.path.join(PR, 'splits/roles_v1')
EV = os.path.join(ROOT, 'experiments/evidence/p134-roles')
NW = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
CAP = 200          # 成分の上限 (p134-rule)
T0 = time.time()


def log(*a):
    print(f'[roles {time.time()-T0:.0f}s]', *a, flush=True)


def crc(s):
    return zlib.crc32(str(s).encode()) & 0xffffffff


def seed(gid):
    return np.random.default_rng(zlib.crc32(f'{gid}#p134'.encode()) & 0xffffffff)


# ---------------------------------------------------------------- 辺 (Tc >= 0.85)
_FP = []


def _edges_chunk(ix):
    from rdkit import DataStructs
    out = []
    for i in ix:
        if _FP[i] is None or i + 1 >= len(_FP):
            continue
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(_FP[i], _FP[i + 1:]))
        j = np.where(s >= 0.85)[0]
        out.extend((i, i + 1 + int(k)) for k in j)
    return out


def tc_edges(smiles):
    import p130_g0 as G
    global _FP
    # BulkTanimoto は None を受けないので、解析できない SMILES は空の指紋の代わりに単独の節点にする
    fps = G.fps(smiles)
    from rdkit import DataStructs
    empty = DataStructs.ExplicitBitVect(2048)
    _FP = [f if f is not None else empty for f in fps]
    n = len(_FP); idx = np.arange(n)
    chunks = [idx[k::NW * 8] for k in range(NW * 8)]
    with mp.get_context('fork').Pool(NW) as P:
        res = P.map(_edges_chunk, chunks)
    E = np.array([e for r in res for e in r], np.int64).reshape(-1, 2)
    nofp = np.array([f is None for f in fps])
    if len(E):
        E = E[~nofp[E[:, 0]] & ~nofp[E[:, 1]]]
    return E, nofp


def components(n, E):
    par = np.arange(n)

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in E:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[max(ra, rb)] = min(ra, rb)
    return np.array([f(i) for i in range(n)])


_IX = None


def inpc(smi):
    """PubChem に居るか: 質量の窓 1 ppm -> hform -> metric key"""
    from casmi import pubchem as PC, metric
    rs, ss, m, q, hf = PC.process_smiles(smi)
    if rs != PC.OK:
        return False
    w = _IX.window(np.array([m]), ppm=1.0)
    if not len(w):
        return False
    w = w[_IX.hform[w] == hf]
    k0 = metric.metric_key(smi)
    for s in _IX.smiles(w):
        try:
            if metric.metric_key(s) == k0:
                return True
        except Exception:
            pass
    return False


# ---------------------------------------------------------------- struct
def stage_struct():
    from casmi import metric
    import p130_g0 as G
    import p116_r0 as R
    assert metric.rdkit_version_ok()
    os.makedirs(WK, exist_ok=True)
    g = pd.read_parquet(f'{SPLIT}/groups.parquet', columns=['group_id', 'fold', 'np_score', 'metric_key', 'ik14_rdkit', 'normalized_smiles', 'mono_mass'])
    gk = g.groupby('group_id').metric_key.agg(lambda x: set(x.dropna()))
    g1 = g.drop_duplicates('group_id').set_index('group_id')
    r = pd.read_parquet(f'{SPLIT}/rows.parquet', columns=['row', 'group_id', 'fold', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(f'{SPLIT}/excluded_rows.parquet')['row'])
    meta = pd.read_parquet(f'{PR}/train_meta.parquet', columns=['row', 'num_peaks', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'])
    rc = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(meta, on='row')
    rc = rc[rc.num_peaks > 0].copy()
    rc['ht'] = (rc.ingest_lib == 'gnps') & (rc.instrument_type == 'ToF')
    from casmi.pool import neutral_mass
    nm = neutral_mass(rc.precursor_mz.values.astype(np.float64), rc.adduct.values)
    mm = g1.mono_mass.reindex(rc.group_id).values
    rc['ppm'] = (mm - nm) / nm * 1e6
    rc['ht_win'] = rc.ht & (np.abs(rc.ppm) < 10)
    U = pd.read_parquet(f'{AUD}/universe.parquet')                       # fold 0-4・NP >= 0.48 (p134-audit-b)
    us = pd.read_parquet(f'{AUD}/usage.parquet')                          # 使った構造 (14,266 key)
    H = set(pd.read_parquet(f'{PR}/p096/h_set.parquet').metric_key)
    MSG = set(pd.read_parquet(f'{PR}/p003/msg_keys.parquet').key.dropna())
    pan = pd.read_parquet(f'{SPLIT}/panels.parquet')
    # enveda-180 の材料 (p133-g2: fold 0-4・H・MSG の外・別の library にも行・9 lane / J-np / J の兄弟の外 = 2,244)
    f04 = g1[g1.index.isin(set(rc.group_id)) & g1.fold.astype(str).isin(list('01234'))]
    e180g = set(rc.group_id[rc.ingest_lib == 'enveda-180'])
    nl = rc.groupby('group_id').ingest_lib.nunique()
    e = f04[f04.index.isin(e180g) & ~f04.metric_key.isin(H) & ~f04.metric_key.isin(MSG)].copy()
    e = e[e.index.map(nl).fillna(0) >= 2]
    mem = pd.read_parquet(f'{PR}/p114/member.parquet', columns=['lane', 'smiles'])
    jn = pd.read_parquet(f'{PR}/p096/panels/j_np/truth.parquet')
    J = pd.concat([pd.read_parquet(f'{PR}/p096/panels/{l}/truth.parquet') for l in ('j_alt', 'j_e180', 'j_np')], ignore_index=True)
    ref_p = list(mem.smiles.astype(str)) + list(jn.smiles.astype(str)); ref_J = list(J.smiles.astype(str))
    def sibflag(D, ref):
        FS = G.fps(D.normalized_smiles.astype(str).tolist()); K = G.keys_of(ref); rk = set(v for v in K.values() if v)
        return D.metric_key.isin(rk) | (np.nan_to_num(G.maxsim(FS, G.fps(ref))) >= 0.85)
    e['sib'] = sibflag(e, ref_p) | sibflag(e, ref_J)
    e180 = set(e.index[~e.sib]); assert len(e180) == 2244, len(e180)
    log('e180 material', len(e180))
    # ---- 節点: group (材料 ∪ e180 ∪ fold J ∪ usage の group) と外部の正解 (usage の group の無い key)
    gJ = set(g1.index[g1.fold.astype(str) == 'J'])
    ug = set(us.group_id.dropna().astype(int))
    gids = sorted(set(U.group_id) | e180 | gJ | ug)
    N = pd.DataFrame({'group_id': gids})
    N['key'] = g1.metric_key.reindex(N.group_id).values
    N['smiles'] = g1.normalized_smiles.reindex(N.group_id).values
    ext = us[us.group_id.isna() & ~us.key.isin(set(N.key.dropna()))][['key', 'smiles']].drop_duplicates('key')
    N = pd.concat([N, ext.assign(group_id=-1)], ignore_index=True)
    assert N.key.notna().all()
    # 同じ key の group は同じ節点 (塊の単位は key)
    N['node'] = pd.factorize(N.key)[0]
    nodes = N.drop_duplicates('node').sort_values('node').reset_index(drop=True)
    log('nodes', len(nodes), 'groups', int((N.group_id >= 0).sum()), 'external', int((N.group_id < 0).sum()))
    E, nofp = tc_edges(nodes.smiles.astype(str).tolist())
    comp = components(len(nodes), E)
    nodes['comp'] = comp
    sz = nodes.comp.map(nodes.comp.value_counts())
    nodes['comp_size'] = sz.values
    # 単位: 成分 <= CAP はその成分、超えたら節点そのもの (p134-rule)
    nodes['unit'] = np.where(nodes.comp_size <= CAP, 'c' + nodes.comp.astype(str), 'n' + nodes.node.astype(str))
    top = nodes.comp.value_counts().head(10)
    comp_info = dict(n_nodes=int(len(nodes)), n_edges=int(len(E)), n_nofp=int(nofp.sum()), n_comp=int(nodes.comp.nunique()),
                     top10_sizes=[int(x) for x in top.values], n_comp_over_cap=int((nodes.comp.value_counts() > CAP).sum()),
                     nodes_in_over_cap=int((nodes.comp_size > CAP).sum()), n_units=int(nodes.unit.nunique()))
    log('components', json.dumps(comp_info))
    np.save(f'{WK}/edges.npy', E)
    N = N.merge(nodes[['node', 'comp', 'comp_size', 'unit']], on='node')
    # ---- 構造の属性
    N['used'] = N.key.isin(set(us.key))
    N['used_sets'] = N.key.map(dict(zip(us.key, us.sets))).fillna('')
    pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
    coco = set(pm.key[pm.src.isin([2, 3])])
    N['coco'] = N.key.isin(coco) | N.group_id.map(lambda x: bool(gk.get(x, set()) & coco) if x >= 0 else False)
    mk = pd.read_parquet(f'{PR}/p003/msg_keys.parquet'); s2k = dict(zip(mk.smiles, mk.key))
    mf = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym1.5.tsv'), sep='\t', usecols=['smiles', 'fold'])
    mf['key'] = mf.smiles.map(s2k)
    MSG_TV = set(mf.key[mf.fold.isin(['train', 'val'])].dropna())
    N['in_msg'] = N.key.isin(MSG) | N.group_id.map(lambda x: bool(gk.get(x, set()) & MSG) if x >= 0 else False)
    N['in_msg_tv'] = N.key.isin(MSG_TV)
    N['in_H'] = N.key.isin(H)
    N['fold'] = g1.fold.astype(str).reindex(N.group_id).values
    N['np_score'] = g1.np_score.reindex(N.group_id).values
    N['nlib'] = N.group_id.map(nl).fillna(0).astype(int)
    hts = set(rc.group_id[rc.ht]); htw = set(rc.group_id[rc.ht_win])
    N['ht'] = N.group_id.isin(hts); N['ht_win'] = N.group_id.isin(htw)
    N['holdx_np'] = N.group_id.isin(set(U.group_id[U.holdx_np])); N['holdx_e180'] = N.group_id.isin(e180)
    assert N.holdx_np.sum() == 12152, N.holdx_np.sum()
    N['in_univ'] = N.group_id.isin(set(U.group_id))
    t9 = pd.read_parquet(f'{AUD}/train9c_structs.parquet')
    N['e1_learned'] = N.key.isin(set(t9.key.dropna()))
    lk = set(nodes.node[nodes.key.isin(set(t9.key.dropna()))])
    nb = set(int(b) for a, b in E if a in lk) | set(int(a) for a, b in E if b in lk)
    N['e1_sib'] = N.node.isin(nb) & ~N.e1_learned
    N['mm2b_key'] = N.key.isin(set(us.key[us['in_MM2-B']]))
    # PubChem に居るか (C2b と C3 の分け): 質量の窓 1 ppm -> hform -> metric key
    global _IX
    from casmi import pubchem as PC
    _IX = PC.PubChemIndex()
    need = N[(N.group_id >= 0) & N.in_univ & ~N.coco | N.holdx_e180].copy()
    with mp.get_context('fork').Pool(NW) as P:
        res = P.map(inpc, need.smiles.astype(str).tolist(), chunksize=50)
    N['in_pubchem'] = N.node.map(dict(zip(need.node, res)))
    log('pubchem done', int(np.sum(res)), '/', len(res))
    # ---- 問いだけ外す候補の問いの単位 (p134-rule query_holdout_unit)。種は audit_b_r95 と同じ
    ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
    rc['meas_s'] = pd.factorize(pd.MultiIndex.from_frame(pd.DataFrame({'a': rc.adduct.astype(str), 'm': rc.ionization_mode.astype(str),
                                 'i': rc.instrument_type.astype(str), 'p': np.round(rc.precursor_mz.values.astype(float), 2)})))[0]
    byg = {k: d for k, d in rc.groupby('group_id')}
    def unit_ht(gid):
        d = byg[gid]; d = d[d.ht_win.values]
        ms = np.sort(d.meas_s.unique()); pick = ms[seed(gid).integers(len(ms))]
        return 'ht', d.row.values[d.meas_s.values == pick]
    def unit_h(gid):
        d = byg[gid]; lib = d.ingest_lib.value_counts().index[0]; d2 = d[d.ingest_lib == lib]
        rng = seed(gid); kk = int(min(len(d2), rng.choice(ks)))
        return 'hrule', d2.row.values[np.sort(rng.choice(len(d2), kk, replace=False))]
    def unit_meas(gid):
        d = byg[gid]; ms = np.sort(d.meas_s.unique()); pick = ms[seed(gid).integers(len(ms))]
        return 'meas', d.row.values[d.meas_s.values == pick]
    T = []
    G1 = N[N.group_id >= 0].drop_duplicates('group_id')
    base = G1[G1.in_univ & ~G1.in_H & (G1.fold.isin(list('01234')))]
    # FC1 の C1 の候補: 窓の内の印を持つ材料 (未使用かどうかは alloc で塊で見る)
    for gid in base.group_id[base.ht_win]:
        T.append(('fc1', int(gid)) + unit_ht(gid))
    # EV1 の C1 の候補: MSG の内・印なし・HOLDX の材料の外
    for gid, nlb in zip(*[base[base.in_msg & ~base.ht & ~base.holdx_np][c] for c in ('group_id', 'nlib')]):
        T.append(('ev1', int(gid)) + (unit_h(gid) if nlb >= 2 else unit_meas(gid)))
    # HOLDX の材料 (天然物型): 窓の内の印を持つ構造は印の単位、他は 2 library 以上 = H の規則・1 library = 測定 1 つ
    for gid, nlb, hw in zip(*[base[base.holdx_np][c] for c in ('group_id', 'nlib', 'ht_win')]):
        T.append(('holdx', int(gid)) + (unit_ht(gid) if hw else unit_h(gid) if nlb >= 2 else unit_meas(gid)))
    # np-examples (J-np 250): enveda-np-examples の行の全部
    for gid in pan.group_id[pan.panel == 'J-np'].astype(int):
        d = byg[gid]; q = d.row.values[d.ingest_lib.values == 'enveda-np-examples']; assert len(q)
        T.append(('npex', int(gid), 'npex', q))
    TT = pd.DataFrame(T, columns=['pool', 'group_id', 'rule', 'qrows'])
    TT['qrows'] = TT.qrows.map(lambda a: [int(x) for x in a])
    assert (TT.qrows.map(len) > 0).all()
    TT.to_parquet(f'{WK}/tasks.parquet', index=False)
    N.drop(columns=['smiles']).to_parquet(f'{WK}/nodes.parquet', index=False)
    nodes[['node', 'key', 'smiles', 'comp', 'comp_size', 'unit']].to_parquet(f'{WK}/node_smiles.parquet', index=False)
    os.makedirs(EV, exist_ok=True)
    json.dump(dict(components=comp_info, tasks=TT.groupby(['pool', 'rule']).size().astype(int).reset_index().values.tolist(),
                   e180=len(e180), n_ht_win_groups=int(base.ht_win.sum()), n_ht_groups=int(base.ht.sum())),
              open(f'{EV}/struct.json', 'w'), ensure_ascii=False, indent=1)
    log('tasks', TT.groupby('pool').size().to_dict())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    if a.stage == 'struct':
        stage_struct()
    elif a.stage == 'alloc':
        import roles_alloc
        roles_alloc.main()
