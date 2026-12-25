"""PROP-130 段 1: tims300 (MM2-A と同じ 300 構造・同じ spectrum、装置の印だけ timsTOF) の δ の表 (rules_pre_v5)。
集合は MM2-A の同じ 300 分子の δ の表 (p128/feat/mm2a_k) の行のまま。動かすのは装置の印が通る列だけ: A の列 (tims の z の A′)・
e1__ (NB を tims の comp で)・e1 の窓 (tims の capture × v5 ranker)。GL/ICE/frag は token が同じ ('QTOF') なので MM2-A のまま。
  --stage z     (.venv_gpu、GPU ~1 分): p116_mm2z.zs_of で tims の z。control: QTOF の z が p116/mm2z と一致
  --stage base  (.venv): tims の capture × v5 ranker の上位 60 (n_B 用) と e1 の窓の長い表。control: MM2-A の capture で p114/base_v5 と一致
  --stage a     (.venv_fwd、CPU): p121_a の器を mm2a_k の WORK のまま z・test・base だけ tims に。control: QTOF で先頭 10 分子が p121/a0/A と一致
  --stage cands (.venv): 集合の行 (p128/feat/mm2a_k の 300 分子) → cands.parquet (NB の P128_CANDS)・t0.parquet
  --stage table (.venv): A の差し替え・e1__ (NB の p111_feats.pkl)・e1 の窓 → data/processed/p130/feat/tims300.parquet
出力 (git 外): data/processed/p130/tims300/、evidence experiments/evidence/p130-feat/tims300.json
"""
import argparse, json, os, pickle, sys, time

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
W = os.path.join(PR, 'p130/tims300')
COMP = os.path.join(PR, 'p110/panels/mm2a_tims300')
CAP_T = os.path.join(PR, 'p111/e1/dprime/mm2a_tims300/kroot/kaggle/working/p111_feats.pkl')
LN = ['mm2a_0', 'mm2a_1', 'mm2a_2']
EV = os.path.join(ROOT, 'experiments/evidence/p130-feat')
OUTF = os.path.join(PR, 'p130/feat/tims300.parquet')


def log(*a):
    print('[p130 t300]', *a, flush=True)


def lane_of():
    t = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    t['molecule_id'] = t.molecule_id.astype(str)
    lm = {}
    for l in LN:
        q = pd.read_parquet(os.path.join(PR, f'p111/judge/comp/{l}/test.parquet'))
        q['molecule_id'] = q.molecule_id.astype(str)
        j = t.merge(q, on='spectrum_id', suffixes=('', '_q'))
        for c in t.columns:
            if c in ('spectrum_id', 'instrument_type'):
                continue
            assert (j[c].astype(str) == j[c + '_q'].astype(str)).all(), ('H6: 装置の印以外が違う', l, c)
        assert (j.instrument_type == 'timsTOF').all() and (j.instrument_type_q == 'QTOF').all()
        for m in j.molecule_id.unique():
            lm[m] = l
    assert len(lm) == 300 and set(lm) == set(t.molecule_id), len(lm)
    return t, lm


def stage_z():
    import torch
    import p116_mm2z as Z
    from casmi.channels import pubfp
    assert torch.cuda.is_available()
    os.makedirs(W, exist_ok=True)
    t, lm = lane_of()
    nets = [pubfp.load_pair(os.path.join(Z.QD, f'fp_single_all_qfull_s{s}_last.pt'), os.path.join(Z.QD, f'fp_merged_all_qfull_s{s}_last.pt'),
                            device='cuda', nbits=Z.NB) for s in (7, 17)]
    ctl = {}
    for l in LN:
        q = pd.read_parquet(os.path.join(PR, f'p111/judge/comp/{l}/test.parquet'))
        q = q[q.molecule_id.astype(str).isin([m for m, v in lm.items() if v == l])]
        Zq = Z.zs_of(q, nets)
        d = np.load(os.path.join(PR, f'p116/mm2z/{l}.npz')); ref = dict(zip(d['molecule_id'].astype(str), d['z']))
        dif = [float(np.abs(Zq[m] - ref[m]).max()) for m in Zq]
        sc = float(np.median([np.abs(ref[m]).max() for m in Zq]))
        ctl[l] = dict(n=len(dif), maxabs_max=max(dif), scale=sc)
        assert max(dif) < 1e-3 * sc, ('control z', l, ctl[l])
    Zt = Z.zs_of(t, nets)
    mids = sorted(Zt); A = np.stack([Zt[m] for m in mids])
    assert np.isfinite(A).all() and (np.abs(A).sum(1) > 0).all()
    d = {}
    for l in LN:
        r = np.load(os.path.join(PR, f'p116/mm2z/{l}.npz')); d.update(zip(r['molecule_id'].astype(str), r['z']))
    dq = np.array([float(np.abs(Zt[m] - d[m]).max()) for m in mids])
    np.savez(os.path.join(W, 'z.npz'), molecule_id=np.asarray(mids), z=A)
    meta = dict(n=len(mids), control_qtof=ctl, tims_minus_qtof_maxabs=dict(median=float(np.median(dq)), max=float(dq.max()),
                frac_gt_1e3=float((dq > 1e-3).mean())))
    json.dump(meta, open(os.path.join(W, 'z_meta.json'), 'w'), indent=1)
    log('z', json.dumps(meta))
    assert meta['tims_minus_qtof_maxabs']['median'] > 0, '装置の印で z が動いていない (Q の入力に instr が入っていない?)'


def _base_of(cap, mids):
    from p111_score import ranker, predict, pop_v1
    from p100_score import order_list
    import p114_spec as SP
    d = pickle.load(open(cap, 'rb'))
    assert d['sha']['p103_p2nodv_s11.pkl'][1].startswith('aa48ddfb'), cap
    rk = ranker(SP.RANKER_9C); pop = pop_v1()
    mol = {str(m): r for m, r in d['mol'].items()}; B0 = {str(m): v for m, v in d['BASE'].items()}
    out, win = {}, []
    for m in mids:
        r = mol.get(m)
        if r is None:
            assert not (B0.get(m) or {}).get('smis'), m
            out[m] = ([], [], float((B0.get(m) or {}).get('lib_max', 0.0)), [], []); continue
        s = predict(r['M'], d['cols'], rk)
        idx, scs, forms = order_list(s, r, pop)
        out[m] = ([r['smiles'][i] for i in idx], [r['key'][i] for i in idx], float(B0[m]['lib_max']), [float(x) for x in scs], list(forms))
        for i, j in enumerate(idx):
            win.append((m, r['smiles'][j], float(s[j]), i + 1))
    return out, win


def stage_base():
    import p114_spec as SP
    import p120_feat as PF
    t, lm = lane_of()
    mids = sorted(lm)
    ctl = {}
    Bq, _ = _base_of(SP.FEATS_MM2A, mids)
    for l in LN:
        R = pickle.load(open(os.path.join(PR, 'p114/base_v5', f'{l}.pkl'), 'rb')); R = R[0] if isinstance(R, tuple) else R
        ms = [m for m in mids if lm[m] == l]
        bad = sum(list(Bq[m][1]) != list(R[m][1]) for m in ms)
        ctl[l] = dict(n=len(ms), key_list_mismatch=int(bad))
        assert bad == 0, ('control base', l, ctl[l])
    B, win = _base_of(CAP_T, mids)
    assert sum(len(v[0]) for v in B.values()) > 0
    pickle.dump(B, open(os.path.join(W, 'base.pkl'), 'wb'))
    E = pd.DataFrame(win, columns=['molecule_id', 'smiles', 'e1_raw', 'e1_rank'])
    E['mkey'] = PF.mkeys(E.smiles.tolist())
    E = E.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')
    E['e1_gap'] = E.e1_raw - E.groupby('molecule_id').e1_raw.transform('max')
    E.to_parquet(os.path.join(W, 'e1win.parquet'), index=False)
    same = sum(list(B[m][1]) == list(Bq[m][1]) for m in mids)
    meta = dict(control_qtof=ctl, n_mol=len(mids), n_empty=int(sum(not v[0] for v in B.values())), e1win_rows=int(len(E)),
                base_same_as_qtof=int(same))
    json.dump(meta, open(os.path.join(W, 'base_meta.json'), 'w'), indent=1)
    log('base', json.dumps(meta))


def _build_a(p, info, tasks, cannot, lay, boosters, B, ENG, nw):
    import a121.feat as AF, a121.head as AH
    import multiprocessing as mp
    res, tabs = {}, {}
    with mp.get_context('fork').Pool(nw) as Pl:
        for r, tab in Pl.imap_unordered(AF.probe, tasks, chunksize=1):
            res[r['molecule_id']] = r
            if tab is not None:
                tabs[r['molecule_id']] = tab
    order = [x[0] for x in tasks]
    T = AH.tables_to_frame([(m, tabs[m]) for m in order if m in tabs])
    M = pd.DataFrame([dict(molecule_id=m, n_pc_window=res[m]['n_pc_window'], n_query_used=res[m]['n_query_used'],
                           lib_max=res[m]['lib_max'], lay=lay[m]) for m in order if m in tabs])
    T = AH.derive(T, M)
    nB = {}
    for m in order:
        if m in tabs:
            b = B.get(m); e = ENG.get(m) or {}
            nB[m] = AH.n_B_of(b[1] if b else [], res[m]['pc_keys'], e.get('keys'))
    return AH.build(T, M, boosters, nB), res, nB


SPEC_SRC = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')   # spec_* の実体が残る WORK (spec_meta の sha が同じ)
SPEC_FILES = ('spec_it.npy', 'spec_mz.npy', 'spec_off.npy')


def _sha(f):
    import hashlib
    h = hashlib.sha256()
    with open(f, 'rb') as fo:
        for b in iter(lambda: fo.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def work_dir(l, src):
    """mm2a_k の WORK は spec_it・spec_mz・spec_off が片付けで消えている → WORK の残りの file + spec_* を p042 の実体へのリンクで
    (spec_meta.parquet の sha の一致を assert。A の control (QTOF で p121/a0/A と一致) が組み直しの identity)"""
    d = os.path.join(W, f'work_{l}')
    os.makedirs(d, exist_ok=True)
    assert _sha(os.path.join(src, 'spec_meta.parquet')) == _sha(os.path.join(SPEC_SRC, 'spec_meta.parquet')), ('spec_meta が違う', l)
    for f in os.listdir(src):
        t = os.path.join(d, f)
        if not os.path.lexists(t):
            os.symlink(os.path.realpath(os.path.join(src, f)), t)
    for f in SPEC_FILES:
        t = os.path.join(d, f)
        assert not os.path.exists(os.path.join(src, f))
        if not os.path.lexists(t):
            os.symlink(os.path.realpath(os.path.join(SPEC_SRC, f)), t)
    return d


def stage_a():
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p121_a as PA
    import a121.feat as AF, a121.head as AH
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    n0b = json.load(open(os.path.join(ROOT, 'experiments/evidence/p121-a0/n0b.json')))
    assert n0b['N0b_pass']
    boosters, _ = AH.load_heads(PA.HEAD, {int(k): v['sha256'] for k, v in n0b['models'].items()})
    t, lm = lane_of()
    Bt = pickle.load(open(os.path.join(W, 'base.pkl'), 'rb'))
    os.makedirs(os.path.join(W, 'A'), exist_ok=True)
    meta = {}
    for l in LN:
        T0 = time.time()
        p = PA.lane_paths(l)
        p['work'] = work_dir(l, p['work'])
        info = AF.init(p)
        ms = set(m for m, v in lm.items() if v == l)
        ENG = json.load(open(p['eng']))
        # control: QTOF の z・test・base で先頭 10 分子 → p121/a0/A と一致
        tq, cq, lq = PA.tasks_of(p, 0)
        tq = [x for x in tq if x[0] in ms][:10]
        Bq = pickle.load(open(p['base'], 'rb'))
        Aq, _, _ = _build_a(p, info, tq, cq, lq, boosters, Bq, ENG, nw)
        R = pd.read_parquet(os.path.join(PR, f'p121/a0/A/{l}.parquet'))
        R['molecule_id'] = R.molecule_id.astype(str); Aq['molecule_id'] = Aq.molecule_id.astype(str)
        j = Aq.merge(R, on=['molecule_id', 'key'], suffixes=('', '_r'), validate='one_to_one')
        assert len(j) == len(Aq) == int(R.molecule_id.isin(set(Aq.molecule_id)).sum()), ('control A 行', l, len(j), len(Aq))
        cd = {c: float(np.nanmax(np.abs(j[c].astype(float) - j[c + '_r'].astype(float)))) for c in ('A_a', 'fz', 'lib')}
        assert max(cd.values()) <= 1e-5, ('control A 値', l, cd)
        # tims: z と test だけ差し替え
        sub = t[t.molecule_id.isin(ms)]
        tp = os.path.join(W, f'test_{l}.parquet'); sub.to_parquet(tp, index=False)
        p2 = dict(p, z=os.path.join(W, 'z.npz'), test=tp)
        tk, ck, lk = PA.tasks_of(p2, 0)
        assert len(tk) + len(ck) == len(ms), (l, len(tk), len(ck), len(ms))
        A, res, nB = _build_a(p2, info, tk, ck, lk, boosters, Bt, ENG, nw)
        A.to_parquet(os.path.join(W, 'A', f'{l}.parquet'), index=False)
        meta[l] = dict(n_mol=len(ms), n_tasks=len(tk), cannot=ck, rows=int(len(A)), control_maxabs=cd, control_rows=int(len(j)),
                       n_B_median=float(np.median(list(nB.values()))), secs=round(time.time() - T0, 1))
        log('A', l, json.dumps({k: v for k, v in meta[l].items() if k != 'cannot'}))
    json.dump(meta, open(os.path.join(W, 'A_meta.json'), 'w'), indent=1)


def stage_cands():
    t, lm = lane_of()
    Ts = []
    for l in LN:
        F = pd.read_parquet(os.path.join(PR, f'p128/feat/{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        F = F[F.molecule_id.isin([m for m, v in lm.items() if v == l])]
        Ts.append(F.assign(src_lane=l))
    T = pd.concat(Ts, ignore_index=True)
    assert T.molecule_id.nunique() == 300, T.molecule_id.nunique()
    T.to_parquet(os.path.join(W, 't0.parquet'), index=False)
    T[['molecule_id', 'key', 'mkey', 'smiles']].to_parquet(os.path.join(W, 'cands.parquet'), index=False)
    log('cands', len(T), 'rows', int(T.y.sum()), 'truth rows')


def stage_table():
    import p128_table as PT
    import p120_feat as PF
    from p123_fit import A_SWAP
    T = pd.read_parquet(os.path.join(W, 't0.parquet'))
    n0 = len(T)
    # A の差し替え
    A = pd.concat([pd.read_parquet(os.path.join(W, 'A', f'{l}.parquet'), columns=['molecule_id', 'key'] + A_SWAP) for l in LN], ignore_index=True)
    A['molecule_id'] = A.molecule_id.astype(str)
    assert not A.duplicated(['molecule_id', 'key']).any()
    M = T[['molecule_id', 'key']].merge(A, on=['molecule_id', 'key'], how='left', validate='many_to_one')
    assert len(M) == n0
    miss = M['A_a'].isna().values
    T['a_qtof_kept'] = miss
    n_miss, n_miss_tr = int(miss.sum()), int((miss & T.y.values.astype(bool)).sum())
    n_tr = int(T.y.sum())
    if n_miss > 0.10 * n0 or n_miss_tr > 0.05 * n_tr:
        raise SystemExit(f'tims の A′ に居ない行が線を越えた ({n_miss}/{n0} 行・正解 {n_miss_tr}/{n_tr}) → 司令へ (rules_pre_v5)')
    adiff = {}
    for c in A_SWAP:
        x = T[c].astype(float).values; y = M[c].astype(float).values
        y = np.where(miss, x, y)
        adiff[c] = dict(rows_changed=int((~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-6))).sum()))
        T[c] = y.astype(T[c].dtype) if T[c].dtype.kind == 'f' else y
    T['A_a_gap'] = T.A_a - T.groupby('molecule_id').A_a.transform('max')
    # e1__ (NB の注入)
    d = pickle.load(open(os.path.join(W, 'lane/kroot/kaggle/working/p111_feats.pkl'), 'rb'))
    assert d['p128']['mode'] == 'set' and d['n_err'] == 0, (d['p128']['mode'], d['n_err'])
    E1 = PT.e1_cols(d['rk_feats']); cols = d['cols']; ci = [cols.index(c) for c in E1]
    V = np.full((n0, len(E1)), np.nan, np.float32); okall = np.zeros(n0, bool); keyne = 0
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        r = d['mol'][m]; ok = np.asarray(d['p128']['ok'][m], bool); ks = list(r['key'])
        assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == r['M'].shape[0], (m, len(ok), len(ii))
        jj = ii[ok]; keyne += int((T.key.values[jj] != np.asarray(ks)).sum())
        V[jj] = r['M'][:, ci].astype(np.float32); okall[jj] = True
    ec = ['e1__' + c for c in E1]
    old = T[ec].values.astype(np.float32)
    T[ec] = V; T['e1_ok'] = okall
    X = T.loc[okall, ec]
    nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
    assert nonfin == 0
    allnan = [c for c in ec if X[c].isna().all()]; allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
    e1_changed = float(np.mean(~((np.isnan(old) & np.isnan(V)) | (np.abs(old - V) <= 1e-6))))
    # e1 の窓
    Ew = pd.read_parquet(os.path.join(W, 'e1win.parquet'))
    T = T.drop(columns=['e1_raw', 'e1_rank', 'e1_gap']).merge(Ew[['molecule_id', 'mkey', 'e1_raw', 'e1_rank', 'e1_gap']],
                                                             on=['molecule_id', 'mkey'], how='left')
    assert len(T) == n0
    # M6 は不変のはず (gl・ice・frag は MM2-A のまま)
    m6 = {}
    for c, (rk, gp) in (('gl', ('gl_mrank', 'gl_mgap')), ('ice', ('ice_mrank', 'ice_mgap'))):
        a, b = PT.mol_rank_gap(T, c)
        m6[c] = bool(np.allclose(a.fillna(-1), T[rk].fillna(-1)) and np.allclose(b.fillna(-1), T[gp].fillna(-1)))
    assert all(m6.values()), m6
    T.to_parquet(OUTF, index=False)
    res = dict(prop='PROP-130', stage='tims300 の δ の表 (rules_pre_v5)', rows=n0, mols=int(T.molecule_id.nunique()), truth_rows=n_tr,
               a_qtof_kept=dict(rows=n_miss, truth_rows=n_miss_tr), a_rows_changed=adiff, e1_ok=int(okall.sum()),
               truth_not_ok=int((T.y.astype(bool) & ~T.e1_ok).sum()), score_key_ne_table_key=keyne, allnan_cols=allnan, allzero_cols=allzero,
               e1__frac_changed_vs_mm2a=e1_changed, e1_window_frac=float(T.e1_raw.notna().mean()),
               truth_e1_rank1=int((T.y.astype(bool) & (T.e1_rank == 1)).sum()), m6_same=m6,
               common_glice_same='gl・ice・frag と群の列は MM2-A の行のまま (装置に依らない token)')
    for f in ('z_meta.json', 'base_meta.json', 'A_meta.json'):
        res[f.split('_')[0]] = json.load(open(os.path.join(W, f)))
    json.dump(res, open(os.path.join(EV, 'tims300.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('table', json.dumps({k: v for k, v in res.items() if k not in ('z', 'base', 'A', 'a_rows_changed')}, default=float))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['z', 'base', 'a', 'cands', 'table'])
    a = ap.parse_args()
    os.makedirs(W, exist_ok=True)
    dict(z=stage_z, base=stage_base, a=stage_a, cands=stage_cands, table=stage_table)[a.stage]()
