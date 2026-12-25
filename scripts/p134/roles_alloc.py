"""PROP-134 段 0 --stage alloc (.venv): FC1 -> EV1 -> HOLDX の取り分け (p134-rule) と roles_v1 の表・K1〜K3・SE の見込み・§2.4 の表・交差の行数。
入力: roles_work/ の nodes・edges・tasks・r95・msg (roles.py --stage struct・roles_r95.py・roles_msg.py)
出力: data/processed/splits/roles_v1/ (structs・excl_keys・spectra・learned・meta.json、git 外) と experiments/evidence/p134-roles/roles.json (集計だけ)
FC1 の key の一覧は roles_v1 にだけ置き、evidence には sha だけを書く。--variant で §2.4 の案 (F1・F2・F3) を数えるだけの走り (表は書かない)。
"""
import hashlib, json, os, sys, time, zlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from roles import PR, SPLIT, WK, RV, EV, ROOT, log, crc

SD = dict(C1=0.208, C2a=0.128, C2b=0.087); WT = dict(C1=0.2, C2a=0.3, C2b=0.3)
N_EV_C1, N_EV_C2A, N_EV_C2B, N_HX_1LIB, N_HX_SUP = 250, 240, 280, 3300, 750


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def se_of(layers):
    """layers: {layer: n_cl} -> D の SE の見込み (層の SD / sqrt(塊の数))"""
    v = sum((WT[l] * SD[l]) ** 2 / n for l, n in layers.items() if n > 0)
    return float(np.sqrt(v))


def jalt_usable():
    """p130-g0 の J-alt の usable (inset ∧ 9 lane と重ならない ∧ MSG の外) を層つきで。p130_g0.main と同じ式"""
    import p130_g0 as G
    from casmi import metric
    Q = G.stage_q()
    t = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    grp = [mem[mem.lane.str.startswith('mm2a')], mem[mem.lane == 'jnp_c1'], mem[mem.lane == 'mb32'],
           mem[mem.lane.isin(['e180_400', 'rest_0', 'rest_1', 'rest_2'])]]
    m = pd.read_csv(os.path.join(ROOT, 'data/external/massspecgym/MassSpecGym.tsv'), sep='\t', usecols=['smiles', 'fold'])
    K = G.keys_of(list(m.smiles.astype(str)) + list(t.smiles.astype(str)) + [s for d in grp for s in d.smiles.astype(str)])
    tv = set(m[m.fold.isin(['train', 'val'])].smiles.astype(str).map(K).dropna())
    smi = t.smiles.astype(str).tolist(); ks = [K[s] for s in smi]; F = G.fps(smi)
    ov = np.zeros(len(t), bool)
    for d in grp:
        gk = set(k for k in (K[s] for s in d.smiles.astype(str)) if k)
        ov |= np.array([k in gk for k in ks]) | (np.nan_to_num(G.maxsim(F, G.fps(d.smiles.astype(str)))) >= 0.85)
    ins = set(Q['j_alt']['_mids_inset']); lay = Q['j_alt']['_layer']
    msg_in = np.array([k in tv for k in ks])
    t['layer'] = t.molecule_id.map(lay).fillna('none')
    u = t[t.molecule_id.isin(ins).values & ~ov & ~msg_in & t.layer.isin(['C2a', 'C2b']).values]
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    gm = dict(zip(pan.molecule_id.astype(str), pan.group_id))
    u = u.assign(group_id=u.molecule_id.map(gm))
    assert u.group_id.notna().all()
    return u[['molecule_id', 'group_id', 'layer']]


class Graph:
    def __init__(self, nodes, E):
        self.n = int(nodes.node.max()) + 1
        self.nb = [[] for _ in range(self.n)]
        for a, b in E:
            self.nb[a].append(int(b)); self.nb[b].append(int(a))
        self.unit_nodes = nodes.groupby('unit').node.agg(lambda x: sorted(set(x))).to_dict()

    def touch(self, unit, mark):
        """unit の節点か、その直接の近傍に mark (bool 配列) が立つか。成分 <= 200 の unit は成分そのものなので近傍は成分の中"""
        for v in self.unit_nodes[unit]:
            if mark[v] or any(mark[w] for w in self.nb[v]):
                return True
        return False


def allocate(N, Gr, R95, MSGH, JA, variant='F4'):
    """N: group ごとの属性 (nodes.parquet の group 行)。返り値 = group_id -> (role, holdout, layer, source) と数え"""
    n = Gr.n
    mk = {k: np.zeros(n, bool) for k in ('used', 'H', 'guard', 'final', 'dev', 'sim')}
    for col, k in (('used', 'used'), ('in_H', 'H')):
        mk[k][N.node[N[col]].values] = True
    mk['guard'][N.node[N.used_sets.str.contains('MM2-A|MB32|E180', regex=True)].values] = True
    mk['sim'] |= mk['H']
    ok_q = lambda pool: set(R95.group_id[(R95.pool == pool) & ((R95.n_nc_other + R95.n_nc_same) > 0)]) - set(MSGH.get(pool, set()))
    A = {}  # group_id -> dict
    def put(gids, role, hold, layer, src):
        for g in gids:
            assert g not in A, (g, role, A[g])
            A[g] = dict(role=role, holdout=hold, layer=layer, source=src)
    def setmark(gids, k):
        mk[k][N.set_index('group_id').node.reindex(list(gids)).values] = True
    base = N[N.in_univ & ~N.in_H & N.fold.isin(list('01234'))]
    stats = {}
    # ---- FC1
    if variant != 'F3':
        fc1q = ok_q('fc1')
        c = base[base.ht_win].copy()
        c['elig'] = [not Gr.touch(u, mk['used'] | mk['sim'] | mk['guard']) for u in c.unit]
        c = c[c.elig]
        c['L'] = np.where(~c.in_msg & c.coco, 'C2a', np.where(c.group_id.isin(fc1q), 'C1',
                          np.where(~c.in_msg & ~c.coco & (c.in_pubchem == True), 'C2b', 'none')))
        if variant == 'F4':
            take = c.L.isin(['C1', 'C2a']) | ((c.L == 'C2b') & (c.unit.map(lambda u: crc(f'{u}#p134fc') % 4) == 0))
        elif variant == 'F1':
            take = c.L != 'none'
        elif variant == 'F2':
            take = (c.L != 'none') & (c.unit.map(lambda u: crc(f'{u}#p134fc') % 2) == 0)
        f = c[take]
        for L in ('C1', 'C2a', 'C2b'):
            put(f.group_id[f.L == L], 'final', 'query' if L == 'C1' else 'struct', L, 'fc1_ht')
        setmark(f.group_id, 'final')
        stats['fc1_pool'] = c.L.value_counts().astype(int).to_dict()
    # ---- EV1
    blk = lambda: mk['sim'] | mk['guard'] | mk['final']
    npx = N[N.group_id.isin(set(R95.group_id[R95.pool == 'npex']))]
    npok = ok_q('npex')
    drop = {}
    keep = [g for g, u in zip(npx.group_id, npx.unit) if g in npok and not Gr.touch(u, blk())]
    drop['npex'] = int(len(npx) - len(keep)); drop['npex_noref_or_msg'] = int(len(set(npx.group_id) - npok))
    put(keep, 'dev', 'query', 'C1', 'np_examples'); setmark(keep, 'dev')
    ja = JA.merge(N[['group_id', 'unit']].drop_duplicates('group_id'), on='group_id', how='left')
    assert ja.unit.notna().all()
    ja['ok'] = [not Gr.touch(u, blk()) for u in ja.unit]
    drop['j_alt'] = int((~ja.ok).sum())
    for L in ('C2a', 'C2b'):
        put(ja.group_id[ja.ok & (ja.layer == L)], 'dev', 'struct', L, 'j_alt')
    setmark(ja.group_id[ja.ok], 'dev')
    def draw(cands, k, tag, layer, hold, src):
        cands = cands[~cands.group_id.isin(A.keys())].copy()
        cands['o'] = cands.unit.map(lambda u: crc(f'{u}#{tag}'))
        out = []
        for u, d in cands.sort_values(['o', 'group_id']).groupby('o', sort=True):
            if len(out) >= k:
                break
            if Gr.touch(d.unit.iloc[0], blk() | mk['used']):
                continue
            out.extend(d.group_id.tolist())
        put(out, 'dev', hold, layer, src); setmark(out, 'dev')
        return out
    evq = ok_q('ev1')
    c1s = base[base.in_msg & ~base.ht & ~base.holdx_np & base.group_id.isin(evq)]
    draw(c1s, N_EV_C1, 'p134ev1', 'C1', 'query', 'dev_np_c1')
    hx = N[(N.holdx_np | N.holdx_e180) & ~N.group_id.isin(A.keys())]
    c2a = hx[hx.holdx_np & (hx.nlib == 1) & hx.coco & ~hx.in_msg & ~hx.ht]
    draw(c2a, N_EV_C2A, 'p134ev2a', 'C2a', 'struct', 'dev_np_c2a')
    # HOLDX が選ぶ 1 library の COCONUT に居ない 3,300 (窓の内の印が先、次に crc32(group_id)) の外から
    one = hx[hx.holdx_np & (hx.nlib == 1) & ~hx.coco & ~hx.group_id.isin(A.keys())].copy()
    one['o'] = list(zip(~one.ht_win, one.group_id.map(lambda g: crc(g))))
    one = one.sort_values('o')
    res1 = set(one.group_id.head(N_HX_1LIB))
    c2b = one[~one.group_id.isin(res1) & ~one.ht & (one.in_pubchem == True)]
    draw(c2b, N_EV_C2B, 'p134ev2b', 'C2b', 'struct', 'dev_np_c2b')
    stats['ev1_drop'] = drop
    # ---- HOLDX (133 の上限)
    blk2 = mk['final'] | mk['dev']
    hx = N[(N.holdx_np | N.holdx_e180) & ~N.group_id.isin(A.keys()) & ~N.mm2b_key].copy()
    hx['ok'] = [not Gr.touch(u, blk2) for u in hx.unit]
    stats['holdx_blocked'] = int((~hx.ok).sum()); stats['holdx_mm2b_key'] = int(N.mm2b_key[N.holdx_np | N.holdx_e180].sum())
    hx = hx[hx.ok]
    two = hx[hx.holdx_np & (hx.nlib >= 2)]
    one = hx[hx.holdx_np & (hx.nlib == 1) & ~hx.coco].copy()
    one['o'] = list(zip(~one.ht_win, one.group_id.map(lambda g: crc(g)))); one = one.sort_values('o').head(N_HX_1LIB)
    htc = hx[hx.holdx_np & (hx.nlib == 1) & hx.coco & hx.ht]
    sup = hx[hx.holdx_np & (hx.nlib == 1) & hx.coco & ~hx.ht].copy()
    sup['o'] = sup.group_id.map(lambda g: crc(f'{g}#p134sup')); sup = sup.sort_values('o').head(N_HX_SUP)
    e18 = hx[hx.holdx_e180]
    hq = ok_q('holdx')
    sel = pd.concat([two.assign(source='holdx_np2'), one.assign(source='holdx_np1'), htc.assign(source='holdx_np1_ht_coco'),
                     sup.assign(source='holdx_np1_c2a_sup'), e18.assign(source='holdx_e180')])
    sel['c1cand'] = sel.group_id.isin(hq) & sel.holdx_np
    half = sel.unit.map(lambda u: crc(f'{u}#p134h') % 2)
    sel['hold'] = np.where(sel.c1cand & (half == 1), 'query', 'struct')
    for (s_, h_), d in sel.groupby(['source', 'hold']):
        put(d.group_id, 'sim', h_, None, s_)
    stats['holdx'] = sel.groupby(['source', 'hold']).size().astype(int).reset_index().values.tolist()
    # HOLDX の層ごとの試す問いの材料 (構造の数): C1 = C1 の候補 (両方の半分)、C2 = 構造ごとの側の COCONUT の内 / 外 (MSG の外は材料の定義)
    st = sel[sel.hold == 'struct']
    stats['holdx_trial'] = dict(C1=int(sel.c1cand.sum()), C2a=int((st.coco & st.holdx_np).sum()), C2b=int((~st.coco & st.holdx_np).sum()),
                                e180=int(len(e18)))
    return A, stats


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--stage'); ap.add_argument('--variant', default='F4')
    a, _ = ap.parse_known_args()
    nodes = pd.read_parquet(os.path.join(WK, 'node_smiles.parquet'))
    N0 = pd.read_parquet(os.path.join(WK, 'nodes.parquet'))
    E = np.load(os.path.join(WK, 'edges.npy'))
    R95 = pd.read_parquet(os.path.join(WK, 'r95.parquet'))
    MS = pd.read_parquet(os.path.join(WK, 'msg.parquet'))
    MSGH = {p: set(d.group_id[d.hit_tv]) for p, d in MS.groupby('pool')}
    Gr = Graph(nodes, E)
    N = N0[N0.group_id >= 0].drop_duplicates('group_id').reset_index(drop=True)
    JA = jalt_usable()
    log('j_alt usable', JA.layer.value_counts().to_dict())
    out = {'rule': 'p134-rule', 'components': json.load(open(os.path.join(EV, 'struct.json')))['components']}
    # 反事実 (FC1・EV1・問いだけの半分・補いなし) と案ごとの数え
    var = {}
    for v in ('F1', 'F2', 'F3', 'F4'):
        var[v] = allocate(N, Gr, R95, MSGH, JA, variant=v)
    A, S = var[a.variant]
    # 反事実 = FC1・EV1・問いだけの半分・補いなしで HOLDX だけを 133 の規則で選んだ数
    def holdx_only():
        sel = N[(N.holdx_np | N.holdx_e180) & ~N.mm2b_key]
        two = sel[sel.holdx_np & (sel.nlib >= 2)]
        one = sel[sel.holdx_np & (sel.nlib == 1) & ~sel.coco].copy()
        one['o'] = list(zip(~one.ht_win, one.group_id.map(lambda g: crc(g)))); one = one.sort_values('o').head(N_HX_1LIB)
        htc = sel[sel.holdx_np & (sel.nlib == 1) & sel.coco & sel.ht]
        hq = set(R95.group_id[(R95.pool == 'holdx') & ((R95.n_nc_other + R95.n_nc_same) > 0)]) - MSGH.get('holdx', set())
        al = pd.concat([two, one, htc])
        return dict(C1=int(al.group_id.isin(hq).sum()), C2a=int(al.coco.sum()), C2b=int((~al.coco).sum()))
    base_cf = holdx_only()
    red = {L: round(1 - S['holdx_trial'][L] / base_cf[L], 4) for L in ('C1', 'C2a', 'C2b')}
    out['holdx_trial_counterfactual'] = base_cf; out['holdx_trial'] = S['holdx_trial']; out['holdx_reduction'] = red
    # ---- 層ごとの数・塊・SE の見込み (案ごと)
    def cells(A_):
        D = pd.DataFrame([dict(group_id=g, **v) for g, v in A_.items()])
        D = D.merge(N[['group_id', 'unit', 'comp', 'ht', 'np_score', 'in_msg', 'nlib']], on='group_id')
        o = {}
        for role in ('dev', 'final'):
            d = D[D.role == role]
            o[role] = {L: dict(n_mol=int((d.layer == L).sum()), n_cl=int(d.unit[d.layer == L].nunique()),
                               n_comp=int(d.comp[d.layer == L].nunique()),
                               by_source=d[d.layer == L].source.value_counts().astype(int).to_dict()) for L in ('C1', 'C2a', 'C2b')}
            o[role]['SE_ncl'] = round(se_of({L: o[role][L]['n_cl'] for L in ('C1', 'C2a', 'C2b')}), 5)
            o[role]['SE_ncomp'] = round(se_of({L: o[role][L]['n_comp'] for L in ('C1', 'C2a', 'C2b')}), 5)
            o[role]['SE_nmol'] = round(se_of({L: o[role][L]['n_mol'] for L in ('C1', 'C2a', 'C2b')}), 5)
        return o, D
    tab = {}
    for v in ('F1', 'F2', 'F3', 'F4'):
        o, _ = cells(var[v][0])
        tr = var[v][1]['holdx_trial']
        tab[v] = dict(fc1={L: o['final'][L]['n_mol'] for L in ('C1', 'C2a', 'C2b')}, fc1_SE=o['final']['SE_ncl'],
                      ev1_SE=o['dev']['SE_ncl'], holdx_reduction={L: round(1 - tr[L] / base_cf[L], 4) for L in ('C1', 'C2a', 'C2b')})
    out['sec24_table'] = tab
    o, D = cells(A)
    out['cells'] = o; out['stats'] = {k: v for k, v in S.items()}
    lines = dict(SE_DEV1_gt_0035=bool(o['dev']['SE_ncl'] > 0.0035), holdx_reduction_ge_0_2={L: bool(r >= 0.2) for L, r in red.items()})
    out['stage0_lines'] = lines
    log('cells', json.dumps({r: {L: o[r][L]['n_mol'] for L in ('C1', 'C2a', 'C2b')} for r in ('dev', 'final')}), 'SE', o['dev']['SE_ncl'], o['final']['SE_ncl'])
    log('holdx trial', S['holdx_trial'], 'cf', base_cf, 'reduction', red)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'alloc.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    D.to_parquet(os.path.join(WK, 'assign.parquet'), index=False)


if __name__ == '__main__':
    main()
