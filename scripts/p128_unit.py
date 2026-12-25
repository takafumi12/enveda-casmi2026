"""PROP-128 段 3 の単体の検査 (.venv、CPU、smoke の前)。
  (u1) 行の順: PROP-125 の smoke の run (lane ごと) の A.parquet に c125.load_set を掛けた (molecule_id, key, smiles) の列
       = その run の C の表 (p125/ctab.parquet) の列 = δ の手元の表 (data/processed/p128/feat/<lane>.parquet) の列 (順も)
       → NB の e1 のセル (cell 22 の前に load_set の順で注入) と C128 のセル (P125_F に揃える) の前提、手元の δ の表と同じ集合・同じ順
  (u2) C128 のセルの数式の再生: p125 の smoke の ctab に手元の δ の表の e1__・M6 を (molecule_id, key) の順で付け、保存の重み (Dataset の木) で
       s̄・r̄ → c127 の ranked_table・guard → 位置 = p128-c0 の参照 (data/processed/p128/c0/ref/<lane>.parquet の pos_c・pos_g) と一致
  (u2b) 実装レビュー R3: u2 と同じで e1 の注入に失敗した分子 2 つ (bp_allow ≠ α_d の分子) → on・off の list = PROP-125 の bp_allow の list、健全性は通る
  (u3) NB 2 本の cell が compile でき、p128_make_nb の build の assert を通る (make_nb.json の sha と一致)
出力: experiments/evidence/p128-smoke/unit.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p128_unit.py
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True  # 11-04: Dataset の木 (c128・c127) から import するので __pycache__ を作らない (smoke の chain の検査が止めた)

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p128-smoke')
TREE = os.path.join(PR, 'kaggle_assets/casmi26-p128-c/casmi26-p128-c')
C125 = os.path.join(PR, 'kaggle_assets/casmi26-p125-c/casmi26-p125-c')
LANES = ['e180_400', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']


def main():
    sys.path.insert(0, C125); sys.path.insert(0, TREE)
    from c125 import feat as CF
    import c128, c127
    from c128 import nb as CN
    import lightgbm as lgb
    assert os.path.realpath(c128.__file__).startswith(TREE) and os.path.realpath(c127.__file__).startswith(TREE)
    FJ = json.load(open(os.path.join(TREE, 'features.json')))
    B = [lgb.Booster(model_file=os.path.join(TREE, 'models', f'delta_s{s}.txt')) for s in FJ['seeds']]
    out = dict(u1={}, u2={})
    for l in LANES:
        w = os.path.join(PR, 'p125/smoke', l, 'kroot/kaggle/working')
        A = pd.read_parquet(os.path.join(w, 'p121/A.parquet'))
        S = CF.load_set(A, lambda s: None)[['molecule_id', 'key', 'smiles']].reset_index(drop=True)
        ct = pd.read_parquet(os.path.join(w, 'p125/ctab.parquet'))
        T = pd.read_parquet(os.path.join(PR, f'p128/feat/{l}.parquet'))
        T['molecule_id'] = T.molecule_id.astype(str)
        eq = lambda a, b, c: bool(len(a) == len(b) and (a[c].fillna('').astype(str).values == b[c].fillna('').astype(str).values).all())  # noqa: E731
        n = min(len(ct), len(T))
        r = dict(rows_set=len(S), rows_ctab=len(ct), rows_table=len(T),
                 ctab_vs_table_ne=dict(smiles=int((ct.smiles.fillna('').values[:n] != T.smiles.fillna('').values[:n]).sum()),
                                       mkey=int((ct.mkey.fillna('#').values[:n] != T.mkey.fillna('#').values[:n]).sum())),
                 set_eq_ctab={c: eq(S, ct, c) for c in ('molecule_id', 'key', 'smiles')},
                 ctab_eq_table={c: eq(ct, T, c) for c in ('molecule_id', 'key', 'smiles')})
        out['u1'][l] = r
        print('[u1]', l, r, flush=True)
        if l == 'jnp_c1':   # A′ の差し替えの無い lane = C の表と手元の δ の表の行が SMILES まで同じ
            out['u2'] = u2_exec(l, w, ct, T, S, CF, CN, c127, c128, B, FJ, lgb)
            print('[u2]', l, out['u2'], flush=True)
            out['u2b'] = u2_exec(l, w, ct, T, S, CF, CN, c127, c128, B, FJ, lgb, n_err=2)   # R3: e1 の失敗 2 分子 → PROP-125 の bp_allow の list
            print('[u2b]', l, out['u2b'], flush=True)
    mk = json.load(open(os.path.join(EV, 'make_nb.json')))
    u3 = {}
    for k, v in mk['kernels'].items():
        nb = json.load(open(v['out']))
        for i, c in enumerate(nb['cells']):
            if c['cell_type'] == 'code':
                compile(''.join(c['source']), f'{k}:{i}', 'exec')
        u3[k] = dict(compiled=True, sha_eq=hashlib.sha256(open(v['out'], 'rb').read()).hexdigest() == v['out_sha'])
    out['u3'] = u3
    out['pass_'] = dict(u1=all(all(r['set_eq_ctab'].values()) for r in out['u1'].values()),
                        u2=bool(out['u2'].get('pass_')), u2b=bool(out['u2b'].get('pass_')),
                        u3=all(v['compiled'] and v['sha_eq'] for v in u3.values()))
    json.dump(out, open(os.path.join(EV, 'unit.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p128 unit]', out['pass_'], flush=True)


def u2_exec(l, w, ct, T, S, CF, CN, c127, c128, B, FJ, lgb, n_err=0):
    """C128 のセルと健全性のセルの本文 (p128_make_nb の CELL_C・CELL_H) を NB の変数の写しの名前空間で exec する。
    P125_F = smoke の C の表 (行・key・mkey・smiles)、特徴は手元の δ の表の値 (smoke の GL/ICE は GPU で揺れるので共通 23 列も手元に揃える)、
    P128_R = 9 lane の capture の注入の出力 (p111_feats.pkl)、α_d・上限の分子は smoke の run の出力。P121_HIDDEN = True・kernel g の分岐を通す"""
    import pickle, tempfile, time as _time
    sys.path.insert(0, HERE)
    import p128_make_nb as MK
    F = ct.copy()
    com = [c for c in FJ['feats'] if not c.startswith('e1__') and c not in CN.M6]
    gl_ne = {c: int((~np.isclose(F[c].astype(float).values, T[c].astype(float).values, rtol=0, atol=0, equal_nan=True)).sum()) for c in com + ['gl', 'ice', 'frag']}
    for c in com + ['gl', 'ice', 'frag', 'e1_rank', 'A_a_rank']:
        F[c] = T[c].values
    d = pickle.load(open(os.path.join(PR, f'p128/lane/{l}/kroot/kaggle/working/p111_feats.pkl'), 'rb'))
    R = {m: (np.asarray(d['p128']['ok'][m], bool), r['M']) for m, r in d['mol'].items()}
    sa = pd.read_csv(os.path.join(w, 'p125/submission_alpha_d.csv'))
    MKD = json.load(open(os.path.join(w, 'p125/mk_nb.json')))
    miss = []
    def mk(s):
        if s not in MKD:
            miss.append(s)
        return MKD.get(s)
    cap = json.load(open(os.path.join(w, 'p125/capped.json')))
    L125 = json.load(open(os.path.join(w, 'p125/lists.json')))
    FB = {str(m) for v in cap.values() for m in v}
    alp = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(sa.molecule_id, sa.smiles.fillna(''))}
    cused = {m for m in alp if m not in FB and m in set(F.molecule_id.astype(str))}
    # R3 の検査: C を使い bp_allow の list が α_d と違う分子から n_err 個を e1 の失敗にする
    errm = sorted(m for m in cused if L125['bp_allow'][m] != alp[m])[:n_err]
    assert len(errm) == n_err, ('bp_allow と α_d が違う分子が足りない', len(errm))
    ERR = {m: '例外 RuntimeError(単体の検査)' for m in errm}
    ns = dict(os=os, json=json, time=_time, pd=pd, sys=sys, P125_F=F, P128_SEQ=S, P128_R=R, P128_COLS=list(d['cols']), P128_ERR=ERR, P125_LISTS=L125, P125_CUSED={'bp_allow': cused},
              P128_E1=list(FJ['e1_names']), P128_FEATS=list(FJ['feats']), P128_B=B, P128_THETA_ON=float(FJ['theta']), P128_FJ=FJ, P128_GUARD=True,
              P128_KERNEL='g', P121_HIDDEN=True, P128=dict(n_models=len(B), e1=dict(mols=int(S.molecule_id.nunique()), err=len(ERR), err_ex=dict(ERR), err_kind=dict(data=0, exception=len(ERR), mismatch=0), keyne=0, keyne_frac=0.0),
                       e1_cols_missing=[], e1_line=max(3, 0.01 * int(S.molecule_id.nunique()))),
              _CF125=CF, _CN128=CN, _c127g=c127, _fsa125=sa, _alp125=alp,
              P125_FB125=FB, _mk125=mk)
    cwd = os.getcwd(); tmp = tempfile.mkdtemp(prefix='p128u2_')
    os.chdir(tmp)
    try:
        exec(compile(MK.CELL_C, 'CELL_C', 'exec'), ns)
        exec(compile(MK.CELL_H, 'CELL_H', 'exec'), ns)
    finally:
        os.chdir(cwd)
    ref = pd.read_parquet(os.path.join(PR, f'p128/c0/ref/{l}.parquet'))
    R128, Gon, F128 = ns['_R128'], ns['_Gon128'], ns['_F128']
    keep = np.zeros(len(F), bool); keep[R128._row.values] = True
    pc = R128.set_index('_row').pos.reindex(range(len(F))).fillna(0).astype(int).values
    pg = Gon.set_index('_row').pos.reindex(range(len(F))).fillna(0).astype(int).values
    ec = ['e1__' + c for c in FJ['e1_names']] + CN.M6
    e1ne = sum(int((~((F128[c].values.astype(np.float32) == T[c].values.astype(np.float32)) | (np.isnan(F128[c].values.astype(np.float32)) & np.isnan(T[c].values.astype(np.float32))))).sum()) for c in ec)
    P = ns['P128']
    u2 = dict(lane=l, smoke_vs_local_ne_info=gl_ne, e1_m6_ne=e1ne, s_maxabs=float(np.abs(ns['_D128'].s.values - ref.s.values).max()),
              pos_c_ne=int((pc[keep] != ref.pos_c.values[keep]).sum()), pos_g_ne=int((pg[keep] != ref.pos_g.values[keep]).sum()),
              bad=P['bad'], g0=P['g0'], g3=P['g3'], fire=dict(n=P['fire']['n'], frac=P['fire']['frac']), used=P['used'], why=P['why'],
              e1_rows=P['e1_rows'], mk_miss=len(miss), sub_rows=int(len(pd.read_csv(os.path.join(tmp, 'submission.csv')))) if os.path.exists(os.path.join(tmp, 'submission.csv')) else 0)
    LL = ns['P128_LISTS']
    u2['err_mols'] = errm
    u2['err_to_bp_allow'] = bool(all(LL[k][m] == L125['bp_allow'][m] for k in ('on', 'off') for m in errm))
    u2['why_e1_err'] = {k: (v['e1_err'], v['e1_err_c125']) for k, v in P['why'].items()}
    u2['pass_'] = bool(e1ne == 0 and u2['s_maxabs'] == 0.0 and u2['pos_c_ne'] == 0 and u2['pos_g_ne'] == 0 and not P['bad'] and u2['sub_rows'] == len(sa)
                       and u2['err_to_bp_allow'] and all(v == (n_err, n_err) for v in u2['why_e1_err'].values()))
    return u2


if __name__ == '__main__':
    main()
