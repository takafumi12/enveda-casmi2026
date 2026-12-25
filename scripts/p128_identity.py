"""PROP-128 段 3 の smoke の identity (.venv、CPU)。線 (LINES) は smoke の出力を見る前にこのファイルで固定して commit する (実装レビュー B2・B3・R2・R7)。

  --stage cands --run <run> --comp <comp> : H5a の器の入力。NB の p128/ctab.parquet の (molecule_id, smiles) を行の順のまま
                                             data/processed/p128/smoke_h5/cands/<run>.parquet に (test に居て ctab に居ない分子は 'C' 1 行 = 比べない)
  --stage u4    : (.venv_fwd で起動する: capture の pickle の rng に torch.Tensor が入る) 単体の検査 (実際に走った CELL_L・CELL_E): visible_d の capture (CELL_E の後の名前) の P128_R (211 列の M) と、同じ集合を
                  p128_inject の器 (data/processed/p128/nb/p128_e1.ipynb) で回した M を列ごとに比べる + e1 の記録 (失敗 0・例外 0)
  (既定) 全部   : 下の B2・G0・G3・H5a・H5b・E1・m5・S5・T を runs で
  B2  : NB の ctab の 150 特徴を手元の text の重み (Dataset の木、sha を照合) で predict / raw → p_{seed}・raw_{seed}・s・r と照合 (LINES['pred'])、
        その s̄・r̄ から c127 の ranked_table → guard (θ=0・q50) → cut → α_d (上限・C に居ない)・PROP-125 の bp_allow (e1 の失敗、R3)・fill_short
        (NB と同じ規則を独立に書いた) → NB の p128/lists.json の off・on と全分子の文字列一致
  G0  : 手元の guard(θ=0) → cut = c125.order(ctab, s̄)、NB の健全性の g0。G3: 手元の変わった分子 = 発火した分子・1 位 = e の行 + NB の g3
  H5a : 各 run の ctab の e1__ 121 列・e1_ok と、同じ (molecule_id, smiles) の行の順を p128_inject の器で回した M (列 = rules の e1 の名前) を列ごとに比べる (LINES['h5a'])
  H5b : 手元の δ の表 (data/processed/p128/feat/<lane>.parquet) と、mkey の多重集合が ctab と完全に同じ分子だけ比べる (行は (molecule_id, mkey, 出現順))。mb32 は見ない (R7)
  E1  : NB の e1 の記録: 失敗の型 exception・mismatch が 0 (R2 (b))、keyne の割合 (R4)、secs_e1
  m5  : 最終の submission.csv = list[sub] の stereo 除去 (.venv_fwd = NB の rdkit、--sub)
  S5  : fault の error。T: LINES['T']
出力: experiments/evidence/p128-smoke/identity.json (u4 は u4.json、m5 は sub.json)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p128_identity.py [--stage cands|u4] [--runs ...]
       R4 (Web): kg.sh kernels output → data/processed/p128/web/<d|g>/kroot (+ status.txt)、続けて同じ起動に --web (出力 experiments/evidence/p128-smoke/web/)
"""
import argparse, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.path.join(PR, 'p128/smoke'); H5 = os.path.join(PR, 'p128/smoke_h5')
EV = os.path.join(ROOT, 'experiments/evidence/p128-smoke')
RUNS = ['visible_d', 'visible_g', 'e180_400', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
H5B_LANES = ['e180_400', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
THETA_ON = 1.9543314552835986
HARNESS_NB = os.path.join(PR, 'p128/nb/p128_e1.ipynb')
FLOOR_REF = os.path.join(PR, 'p128/lane/jnp_c1')          # 手元の器の 1 回目 (p128-feat、同じ器・同じ候補の表 p128/cands/jnp_c1)
FLOOR_NEW = os.path.join(H5, 'floor_jnp_c1')               # 手元の器の 2 回目 (smoke の chain、別の GPU・別の時刻)

LINES = dict(
    pred=dict(rule='B2: NB の ctab の s・r・p_{seed}・raw_{seed} と手元の predict の差が全行で |Δ| ≤ 8 × ULP(max(|NB|, |手元|)) (float64)。'
                   '同じ lightgbm・同じ機械の local smoke では 0 の見込み (Web check で Kaggle の image の差が出たら線の外 = 司令へ)', ulp_mult=8.0),
    scale=dict(rule='seed ごとに max|sigmoid(raw) − prob| ≤ 1e-12 (手元・NB)', tol=1e-12),
    lists=dict(rule='B2・G0: off・on の list が全分子で文字列一致 (分子の集合も同じ)、不一致 0'),
    g3=dict(rule='G3: 手元と NB の健全性の g3 が全部真'),
    h5a=dict(rule='e1__ の列 c ごとに 線_c = max(2 × 床_c, 8 × ULP_f32(max|x_c|))。床_c = 手元の器を 2 回回した (FLOOR_REF と FLOOR_NEW、jnp_c1 の同じ候補の表) '
                  'ok の行の max|Δ|。各 run で 行数・e1_ok の印が一致 かつ 全 121 列で max|NB − 器| ≤ 線_c なら通る。線は床から作り、NB との差を見る前に u4.json・identity.json に書く',
             mult=2.0, ulp_mult=8.0),
    h5b=dict(rule='mkey の多重集合が NB の ctab と同じ分子 (mb32 を除く 5 lane) で、全 121 列が H5a の線の内の分子の割合 ≥ 0.99 (分子ごと、R7)', min_frac=0.99),
    e1=dict(rule='各 run で e1 の失敗の型 exception = 0 かつ mismatch = 0 (R2 (b))。data の失敗・keyne は記録 (NB の中で max(3, 1%)・0.5% の線)'),
    sub=dict(rule='m5: 最終の submission.csv = list[sub] を cell 40 の式で stereo 除去した文字列 (全分子)、不一致 0。sub は visible_d だけ off'),
    T=dict(rule='e180_400 の secs_e1 ≤ 1800 s (K5 の手元 664 s の ~2.7 倍) かつ secs ≤ PROP-125 の e180_400 の smoke 6560 s + secs_e1 + 600 s、'
                'secs_c128 ≤ 300 s。超えたら記述して司令へ (値で止めない)', p125_e180_secs=6560.0, e1_max=1800.0, slack=600.0, c128_max=300.0),
    s5=dict(rule="fault の run.json の error に 'casmi26-p128-c のファイルが MANIFEST と違う'"),
)


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


WEB = os.environ.get('P128_ID_WEB', os.path.join(PR, 'p128/web'))   # PROP-131 R4 で p131/web に向ける                       # R4: kg.sh kernels output の置き場 (data/processed/p128/web/<d|g>/kroot、git 外)
WEB_RUNS = {'web_d': 'd', 'web_g': 'g'}                  # Web の GPU 版 (casmi26-p128d-src・casmi26-p128g-src) の visible
EVW = os.environ.get('P128_ID_EVW', os.path.join(EV, 'web'))                            # R4 の出力 (smoke の identity.json・sub.json を上書きしない)


def wk(run):
    if run in WEB_RUNS:
        from pathlib import Path
        hits = sorted(Path(WEB, WEB_RUNS[run], 'kroot').rglob('p128_health.json'))
        assert len(hits) == 1, ('Web の p128_health.json が 1 つでない', run, hits)
        return str(hits[0].parent)
    return os.path.join(SM, run, 'kroot/kaggle/working')


def sub_of(run):
    """submission の腕: d の kernel (visible_d・web_d) は off、他は on"""
    return 'off' if run in ('visible_d', 'web_d') else 'on'


def comp_test(comp):
    import pandas as pd
    return pd.read_parquet(os.path.join(comp, 'test.parquet'), columns=['molecule_id'])


# ======================================================================== H5a の入力
def stage_cands(run, comp):
    import pandas as pd
    T = pd.read_parquet(os.path.join(wk(run), 'p128/ctab.parquet'), columns=['molecule_id', 'smiles'])
    T['molecule_id'] = T.molecule_id.astype(str)
    T['smiles'] = T.smiles.fillna('')
    te = set(comp_test(comp).molecule_id.astype(str))
    miss = sorted(te - set(T.molecule_id))
    out = pd.concat([T, pd.DataFrame(dict(molecule_id=miss, smiles=['C'] * len(miss)))], ignore_index=True)
    os.makedirs(os.path.join(H5, 'cands'), exist_ok=True)
    p = os.path.join(H5, 'cands', f'{run}.parquet')
    out.to_parquet(p, index=False)
    print('[p128 id cands]', run, len(T), 'rows', len(miss), 'dummy mols', p, flush=True)


# ======================================================================== 器の出力・床・線
def harness(w):
    import pickle
    import numpy as np
    rj = json.load(open(os.path.join(w, 'run.json')))
    assert rj['nb_sha256'] == sha256(HARNESS_NB), ('器の NB の sha が違う', w)
    d = pickle.load(open(os.path.join(w, 'kroot/kaggle/working/p111_feats.pkl'), 'rb'))
    assert d['p128']['mode'] == 'set', d['p128']['mode']
    return {m: (np.asarray(d['p128']['ok'][m], bool), r['M']) for m, r in d['mol'].items()}, list(d['cols'])


def maxabs_cols(A, B):
    import numpy as np
    A = A.astype(np.float64); B = B.astype(np.float64)
    both = np.isnan(A) & np.isnan(B)
    d = np.where(both, 0.0, np.abs(A - B))
    d = np.where(np.isnan(d), np.inf, d)
    return d.max(0) if len(d) else np.zeros(A.shape[1]), np.nanmax(np.abs(np.where(np.isnan(A), 0, A)), 0) if len(A) else np.zeros(A.shape[1])


def floor_lines(e1):
    import numpy as np
    R1, c1 = harness(FLOOR_REF); R2, c2 = harness(FLOOR_NEW)
    assert c1 == c2 and set(R1) == set(R2), ('床の 2 回の列・分子が違う', len(R1), len(R2))
    ci = [c1.index(c) for c in e1]
    okne = sum(int(not np.array_equal(R1[m][0], R2[m][0])) for m in R1)
    A = np.concatenate([R1[m][1][:, ci] for m in sorted(R1)]); B = np.concatenate([R2[m][1][:, ci] for m in sorted(R1)])
    assert A.shape == B.shape and len(A) > 0, (A.shape, B.shape)
    fl, mx = maxabs_cols(A, B)
    line = np.maximum(LINES['h5a']['mult'] * fl, LINES['h5a']['ulp_mult'] * np.spacing(np.maximum(mx, 1.0).astype(np.float32)).astype(np.float64))
    return dict(rows=int(len(A)), ok_mask_ne=okne, floor_nonzero_cols=[e1[i] for i in np.flatnonzero(fl > 0)][:30], n_floor_nonzero=int((fl > 0).sum()),
                floor_max=float(fl.max()), floor={e1[i]: float(fl[i]) for i in range(len(e1))}, line={e1[i]: float(line[i]) for i in range(len(e1))}), line


def h5a_run(run, e1, line):
    import numpy as np
    import pandas as pd
    T = pd.read_parquet(os.path.join(wk(run), 'p128/ctab.parquet'))
    T['molecule_id'] = T.molecule_id.astype(str)
    R, cols = harness(os.path.join(H5, run))
    ci = [cols.index(c) for c in e1]
    ec = ['e1__' + c for c in e1]
    rows_ne, ok_ne, mol_missing, A, B = 0, 0, 0, [], []
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        if m not in R:
            mol_missing += 1; continue
        ok, M = R[m]
        if len(ok) != len(ii):
            rows_ne += 1; continue
        okn = T.e1_ok.values[ii].astype(bool)
        if not np.array_equal(ok, okn):
            ok_ne += 1; continue
        A.append(T[ec].values[ii][okn].astype(np.float64)); B.append(M[:, ci].astype(np.float64))
    A = np.concatenate(A) if A else np.zeros((0, len(e1))); B = np.concatenate(B) if B else np.zeros((0, len(e1)))
    d, _ = maxabs_cols(A, B)
    over = [e1[i] for i in np.flatnonzero(d > line)]
    nrow_over = int(((np.where(np.isnan(A) & np.isnan(B), 0, np.abs(A - B))) > line).any(1).sum()) if len(A) else 0
    r = dict(mols=int(T.molecule_id.nunique()), rows=int(len(A)), mol_missing=mol_missing, rows_ne_mols=rows_ne, ok_ne_mols=ok_ne,
             cols_over=over[:20], n_cols_over=len(over), rows_over=nrow_over, max_abs=float(d.max()) if len(d) else 0.0,
             n_cols_nonzero=int((d > 0).sum()))
    r['pass_'] = bool(len(A) > 0 and mol_missing == 0 and rows_ne == 0 and ok_ne == 0 and not over)
    return r


def h5b_run(run, e1, line):
    import numpy as np
    import pandas as pd
    ec = ['e1__' + c for c in e1]
    T = pd.read_parquet(os.path.join(wk(run), 'p128/ctab.parquet')); L = pd.read_parquet(os.path.join(PR, f'p128/feat/{run}.parquet'))
    for X in (T, L):
        X['molecule_id'] = X.molecule_id.astype(str); X['mk'] = X.mkey.fillna('#' + X.key.astype(str)); X['occ'] = X.groupby(['molecule_id', 'mk']).cumcount()
    ms_t = T.groupby('molecule_id').mk.agg(lambda x: tuple(sorted(x))); ms_l = L.groupby('molecule_id').mk.agg(lambda x: tuple(sorted(x)))
    same = [m for m in ms_t.index if m in ms_l.index and ms_t[m] == ms_l[m]]
    J = T[T.molecule_id.isin(same)].merge(L[L.molecule_id.isin(same)], on=['molecule_id', 'mk', 'occ'], suffixes=('', '_l'))
    okb = J.e1_ok.astype(bool).values & J.e1_ok_l.astype(bool).values
    A = J[ec].values.astype(np.float64); B = J[[c + '_l' for c in ec]].values.astype(np.float64)
    dd = np.where(np.isnan(A) & np.isnan(B), 0, np.abs(A - B)); dd = np.where(np.isnan(dd), np.inf, dd)
    bad_row = (dd > line).any(1) & okb
    bad_m = set(J.molecule_id.values[bad_row]) | set(J.molecule_id.values[J.e1_ok.astype(bool).values != J.e1_ok_l.astype(bool).values])
    r = dict(mols=int(len(ms_t)), mols_same=len(same), rows=int(len(J)), mols_bad=len(bad_m), ex=sorted(bad_m)[:5],
             frac_ok=1 - len(bad_m) / max(len(same), 1), cols_over=sorted({ec[j] for j in np.flatnonzero((dd[okb] > line).any(0))})[:10] if okb.any() else [])
    r['pass_'] = bool(len(same) > 0 and r['frac_ok'] >= LINES['h5b']['min_frac'])
    return r


# ======================================================================== u4 (実際に走った CELL_L・CELL_E)
def stage_u4():
    import pickle
    import numpy as np
    FJ = json.load(open(os.path.join(json.load(open(os.path.join(EV, 'dataset.json')))['tree'], 'features.json')))
    e1 = list(FJ['e1_names'])
    fr, line = floor_lines(e1)
    rj = json.load(open(os.path.join(SM, 'visible_d', 'run.json')))
    cp = [c for c in rj['cells'] if c.get('capture') and str(c.get('head', '')).startswith('# [PROP-128] δ の e1 の注入')]
    assert len(cp) == 1, ('CELL_E の capture が無い', [c.get('head') for c in rj['cells'] if c.get('capture')])
    d = pickle.load(open(cp[0]['capture'], 'rb'))
    ns = d.get('names', d) if isinstance(d, dict) else d
    PR_, cols, err, rec = ns['P128_R'], ns['P128_COLS'], ns['P128_ERR'], ns['_rec128']
    H, hc = harness(os.path.join(H5, 'visible_d'))
    assert cols == hc, ('NB と器の M の列が違う', len(cols), len(hc))
    okne = sum(int(not np.array_equal(PR_[m][0], H[m][0])) for m in PR_ if m in H)
    A = np.concatenate([PR_[m][1] for m in sorted(PR_) if m in H]); B = np.concatenate([H[m][1] for m in sorted(PR_) if m in H])
    dall, _ = maxabs_cols(A, B)
    ci = [cols.index(c) for c in e1]
    over = [e1[k] for k, i in enumerate(ci) if dall[i] > line[k]]
    u4 = dict(floor=fr, e1_rec=rec, err=err, mols_nb=len(PR_), mols_missing_in_harness=len(set(PR_) - set(H)), ok_mask_ne=okne, rows=int(len(A)),
              e1_cols_over=over, max_abs_e1=float(max(dall[i] for i in ci)), n_cols211_nonzero=int((dall > 0).sum()),
              cols211_nonzero=[cols[i] for i in np.flatnonzero(dall > 0)][:20])
    u4['pass_'] = bool(rec['err'] == 0 and rec['ok_mols'] == rec['mols'] > 0 and not err and okne == 0 and not over and u4['mols_missing_in_harness'] == 0
                       and rec['err_kind']['exception'] == 0 and rec['err_kind']['mismatch'] == 0)
    json.dump(u4, open(os.path.join(EV, 'u4.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p128 id u4]', json.dumps({k: u4[k] for k in ('pass_', 'mols_nb', 'ok_mask_ne', 'rows', 'e1_cols_over', 'max_abs_e1', 'n_cols211_nonzero')}, default=str), flush=True)
    return u4['pass_']


# ======================================================================== B2・G0・G3
def ulp_line(a, b, mult):
    import numpy as np
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = np.abs(a - b)
    tol = mult * np.spacing(np.maximum(np.abs(a), np.abs(b)))
    return dict(max_abs=float(d.max()) if len(d) else 0.0, n_nonzero=int((d > 0).sum()), n_over=int((d > tol).sum()), n=int(len(d)))


def boosters():
    import lightgbm as lgb
    ds = json.load(open(os.path.join(EV, 'dataset.json')))
    FJ = json.load(open(os.path.join(ds['tree'], 'features.json')))
    B = []
    for sd in FJ['seeds']:
        f = os.path.join(ds['tree'], 'models', f'delta_s{sd}.txt')
        assert sha256(f) == ds['models'][f'delta_s{sd}.txt'], (sd, '重みの sha が dataset.json と違う')
        assert sha256(f) == sha256(os.path.join(PR, 'p128/c0/models', f'delta_s{sd}.txt')), (sd, 'Dataset の木と p128-c0 の text が違う')
        B.append(lgb.Booster(model_file=f))
    return B, FJ, lgb.__version__


def b2_run(run, B, FJ):
    import numpy as np
    import pandas as pd
    import c127
    from c125 import feat as CF
    W = wk(run)
    T = pd.read_parquet(os.path.join(W, 'p128/ctab.parquet'))
    assert len(T) > 0
    X = T[FJ['feats']]
    pr = np.vstack([b.predict(X) for b in B]); rw = np.vstack([b.predict(X, raw_score=True) for b in B])
    sb, rb = pr.mean(0), rw.mean(0)
    m = LINES['pred']['ulp_mult']
    pred = dict(s=ulp_line(T.s.values, sb, m), r=ulp_line(T.r.values, rb, m), seeds={})
    for i, sd in enumerate(FJ['seeds']):
        pred['seeds'][sd] = dict(p=ulp_line(T[f'p_{sd}'].values, pr[i], m), raw=ulp_line(T[f'raw_{sd}'].values, rw[i], m),
                                 scale_local=float(np.abs(1 / (1 + np.exp(-rw[i])) - pr[i]).max()),
                                 scale_nb=float(np.abs(1 / (1 + np.exp(-T[f'raw_{sd}'].values)) - T[f'p_{sd}'].values).max()))
    pred['pass'] = bool(pred['s']['n_over'] == 0 and pred['r']['n_over'] == 0 and all(v['p']['n_over'] == 0 and v['raw']['n_over'] == 0 for v in pred['seeds'].values()))
    pred['scale_pass'] = bool(all(v['scale_local'] <= LINES['scale']['tol'] and v['scale_nb'] <= LINES['scale']['tol'] for v in pred['seeds'].values()))
    D = pd.DataFrame(dict(m=T.molecule_id.astype(str).values, s=sb, r=rb, a=T.A_a_rank.values, k=T.mkey.fillna('#' + T.key.astype(str)).values,
                          e1top=(T.e1_rank == 1).values, smiles=T.smiles.values, _row=np.arange(len(T))))
    R = c127.ranked_table(D)
    Gon, info = c127.guard(R, THETA_ON); Goff, _ = c127.guard(R, 0.0)
    lst = lambda G: {str(k): list(g.smiles.values) for k, g in c127.cut(G).groupby('m', sort=False)}  # noqa: E731
    Lon, Loff = lst(Gon), lst(Goff)
    T2 = T.copy(); T2['molecule_id'] = T2.molecule_id.astype(str)
    Lord = {str(k): v for k, v in CF.order(T2, sb).items()}
    fsa = pd.read_csv(os.path.join(W, 'p125/submission_alpha_d.csv'))
    alp = {str(k): [x for x in str(s).split(';') if x] for k, s in zip(fsa.molecule_id, fsa.smiles.fillna(''))}
    FB = {str(x) for v in json.load(open(os.path.join(W, 'p125/capped.json'))).values() for x in v}
    L125 = json.load(open(os.path.join(W, 'p125/lists.json')))['bp_allow']
    ERR = json.load(open(os.path.join(W, 'p128/e1_err.json')))
    MN = json.load(open(os.path.join(W, 'p125/mk_nb.json')))
    nmiss = [0]

    def mkn(s):
        if s not in MN:
            nmiss[0] += 1
        return MN.get(s)
    full = {}
    for nm, L in (('off', Loff), ('on', Lon)):
        out = {}
        for k in alp:
            if k in FB:
                out[k] = list(alp[k])
            elif k in ERR:
                out[k] = list(L125[k])
            elif not L.get(k):
                out[k] = list(alp[k])
            else:
                out[k] = CF.fill_short(L[k], alp[k], mkn)[0]
        full[nm] = out
    used = {k for k in alp if k not in FB and k not in ERR and Lon.get(k)}
    info.index = info.index.astype(str)
    chg = {k for k in alp if full['on'][k] != full['off'][k]}
    fire = set(info.index[info.fire.values]) & used
    tops = {str(k): s for k, s in Gon[Gon.pos == 1].set_index('m').smiles.items()}
    NBL = json.load(open(os.path.join(W, 'p128/lists.json')))
    h = json.load(open(os.path.join(W, 'p128_health.json')))
    r = dict(pred=pred, mk_missing=nmiss[0], n_used=len(used), n_fire=len(fire), n_err=len(ERR), n_capped=len(FB & set(alp)))
    for nm in ('off', 'on'):
        a, b = NBL[nm], full[nm]
        r[f'list_{nm}'] = dict(n_mol=len(a), mols_eq=set(a) == set(b), mismatch=sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k)),
                               ex=[k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)][:5])
    r['g0'] = dict(guard0_eq_order=Loff == Lord, n_diff=sum(1 for k in set(Lord) | set(Loff) if Lord.get(k) != Loff.get(k)), nb=h['g0'])
    r['g3'] = dict(changed_eq_fired=chg == fire, top_is_e=all(full['on'][k][0] == tops[k] for k in fire),
                   set_eq=sorted(zip(Gon.m.astype(str), Gon.k)) == sorted(zip(R.m.astype(str), R.k)) and len(Gon) == len(R), nb=h['g3'])
    r['B2_pass'] = bool(pred['pass'] and pred['scale_pass'] and all(r[f'list_{nm}']['mismatch'] == 0 and r[f'list_{nm}']['mols_eq'] for nm in ('off', 'on')))
    r['G0_pass'] = bool(r['g0']['guard0_eq_order'] and h['g0']['order_eq'])
    r['G3_pass'] = bool(all(v for k, v in r['g3'].items() if k != 'nb') and all(h['g3'].values()))
    e = h['e1']
    r['E1'] = dict(mols=e['mols'], ok_mols=e['ok_mols'], err=e['err'], err_kind=e['err_kind'], keyne=e['keyne'], keyne_frac=e['keyne_frac'],
                   secs_e1=h.get('secs_e1'), secs_c128=h.get('secs_c128'), cache=e.get('cache', {}).get('n'))
    r['E1_pass'] = bool(e['err_kind']['exception'] == 0 and e['err_kind']['mismatch'] == 0)
    r['health'] = {k: h.get(k) for k in ('sub', 'used', 'why', 'fire', 'no_e', 'e_top1', 'boundary', 'bad', 'e1_rows', 'health_in')}
    if run in WEB_RUNS:   # R4: Web には run.json が無い → kernel の印と秒を健全性から
        h125 = json.load(open(os.path.join(W, 'p125_health.json')))
        st = os.path.join(WEB, WEB_RUNS[run], 'status.txt')
        r['run'] = dict(kernel_eq=h.get('kernel') == WEB_RUNS[run], hidden=h.get('hidden'), man_sha=h.get('man_sha'),
                        status=open(st).read().strip()[:200] if os.path.exists(st) else None,
                        secs_total_p125=h125.get('secs_total'), secs_e1=h.get('secs_e1'), secs_c128=h.get('secs_c128'))
        return r
    rj = json.load(open(os.path.join(SM, run, 'run.json')))
    r['run'] = dict(ok=rj.get('ok'), error=(rj.get('error') or '')[:300], secs=rj.get('secs'), soft_fail=[x.get('i') for x in rj.get('soft_fail', [])])
    return r


# ======================================================================== m5 (.venv_fwd)
def sub_check(runs):
    import re
    import pandas as pd
    from rdkit import Chem
    st = re.compile(r'[@/\\]')

    def destereo(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None if st.search(s) else s
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    out = {}
    for run in runs:
        W = wk(run)
        if not os.path.exists(os.path.join(W, 'submission.csv')):
            out[run] = dict(missing=True, pass_=False); continue
        L = json.load(open(os.path.join(W, 'p128/lists.json'))); h = json.load(open(os.path.join(W, 'p128_health.json')))
        sub = sub_of(run)
        fs = pd.read_csv(os.path.join(W, 'submission.csv'))
        bad = []
        for mid, s in zip(fs.molecule_id, fs.smiles.fillna('')):
            seen, lst = set(), []
            for x in L[sub][str(mid)]:
                y = destereo(x)
                if y is None or y in seen:
                    continue
                seen.add(y); lst.append(y)
            if ';'.join(lst[:25]) != s:
                bad.append(str(mid))
        out[run] = dict(sub=sub, health_sub=h.get('sub'), n_mol=int(len(fs)), mols_eq=sorted(map(str, fs.molecule_id)) == sorted(L[sub]),
                        mismatch=len(bad), ex=bad[:5], rdkit=Chem.rdBase.rdkitVersion)
        out[run]['pass_'] = bool(out[run]['mismatch'] == 0 and out[run]['mols_eq'] and h.get('sub') == sub)
    web = all(r in WEB_RUNS for r in runs)
    assert web or not any(r in WEB_RUNS for r in runs), 'smoke と Web の run を混ぜない (出力先が違う)'
    if web:
        os.makedirs(EVW, exist_ok=True)
    json.dump(out, open(os.path.join(EVW if web else EV, 'sub.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p128 id sub]', json.dumps({r: v.get('pass_') for r, v in out.items()}), flush=True)


MAN_SHA16 = 'c3b44164cc780eb9'   # casmi26-p128-c の MANIFEST (smoke・push と同じ)


def web_main(runs):
    """R4 (p128-web-check、未実行の器): Web の visible の出力に smoke と同じ線 (LINES の B2・G0・G3・E1・m5) を掛ける。
    H5a・H5b は手元の器を GPU で回す検査なので Web では回さない (値の検査は smoke のもの)。T は Web の秒を記録 (線 7.5 h は status と kernel の一覧で)。
    2 kernel の照合 (pair): d と g の ctab の s̄ と off の list が一致するか (同じ上流なら一致、違えばその割合を τ_pair に足して LB の前に登録し直す、band.json の note)。
    出力: experiments/evidence/p128-smoke/web/identity_web.json (分子 id の例を含む、git 外)・identity_web_summary.json・sub.json"""
    import numpy as np
    import pandas as pd
    os.makedirs(EVW, exist_ok=True)
    B, FJ, lgbv = boosters()
    rep = dict(lines={k: LINES[k] for k in ('pred', 'scale', 'lists', 'g3', 'e1', 'sub')}, lightgbm=lgbv, runs={})
    for run in runs:
        r = b2_run(run, B, FJ)
        r['kernel_pass'] = bool(r['run']['kernel_eq'] and r['run']['hidden'] is False and r['run']['man_sha'] == MAN_SHA16)
        rep['runs'][run] = r
        print('[p128 id web]', run, json.dumps({k: r[k] for k in ('B2_pass', 'G0_pass', 'G3_pass', 'E1_pass', 'kernel_pass')}), flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub', '--runs', *runs], check=True)
    rep['m5'] = json.load(open(os.path.join(EVW, 'sub.json')))
    if set(WEB_RUNS) <= set(runs):
        Td = pd.read_parquet(os.path.join(wk('web_d'), 'p128/ctab.parquet')); Tg = pd.read_parquet(os.path.join(wk('web_g'), 'p128/ctab.parquet'))
        same_rows = len(Td) == len(Tg) and bool((Td.molecule_id.astype(str).values == Tg.molecule_id.astype(str).values).all()
                                                and (Td.key.values == Tg.key.values).all())
        Ld = json.load(open(os.path.join(wk('web_d'), 'p128/lists.json'))); Lg = json.load(open(os.path.join(wk('web_g'), 'p128/lists.json')))
        ms = sorted(set(Ld['off']) | set(Lg['off']))
        rep['pair'] = dict(same_rows=same_rows, s_max_abs=float(np.abs(Td.s.values - Tg.s.values).max()) if same_rows else None,
                           off_list_eq_frac=float(np.mean([Ld['off'].get(m) == Lg['off'].get(m) for m in ms])),
                           on_list_eq_frac=float(np.mean([Ld['on'].get(m) == Lg['on'].get(m) for m in ms])), n_mol=len(ms))
    R = rep['runs']
    rep['pass_'] = dict(B2=all(v['B2_pass'] for v in R.values()), G0=all(v['G0_pass'] for v in R.values()), G3=all(v['G3_pass'] for v in R.values()),
                        E1=all(v['E1_pass'] for v in R.values()), kernel=all(v['kernel_pass'] for v in R.values()),
                        m5=all(v.get('pass_') for v in rep['m5'].values()))
    json.dump(rep, open(os.path.join(EVW, 'identity_web.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    summ = dict(note='identity_web.json (分子 id の例を含むので git 外) の要約', pass_=rep['pass_'], pair=rep.get('pair'),
                runs={k: dict(B2=v['B2_pass'], G0=v['G0_pass'], G3=v['G3_pass'], E1=v['E1_pass'], kernel=v['kernel_pass'], run=v['run'],
                              n_used=v['n_used'], n_fire=v['n_fire'], n_err=v['n_err']) for k, v in R.items()})
    json.dump(summ, open(os.path.join(EVW, 'identity_web_summary.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p128 id web] pass', json.dumps(rep['pass_']), 'pair', json.dumps(rep.get('pair')), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['all', 'cands', 'u4'])
    ap.add_argument('--run'); ap.add_argument('--comp')
    ap.add_argument('--runs', nargs='*', default=RUNS)
    ap.add_argument('--sub', action='store_true')
    ap.add_argument('--web', action='store_true', help='R4: Web の GPU 版の出力 (web_d・web_g) に B2・G0・G3・E1・m5 と 2 kernel の照合')
    a = ap.parse_args()
    if a.sub:
        return sub_check(a.runs)
    if a.stage == 'cands':
        return stage_cands(a.run, a.comp)
    if a.stage == 'u4':
        sys.exit(0 if stage_u4() else 1)
    if a.web:
        return web_main([r for r in a.runs if r in WEB_RUNS] or list(WEB_RUNS))
    B, FJ, lgbv = boosters()
    e1 = list(FJ['e1_names'])
    fr, line = floor_lines(e1)
    rep = dict(lines=LINES, lightgbm=lgbv, floor=fr, runs={})
    for run in a.runs:
        r = b2_run(run, B, FJ)
        r['H5a'] = h5a_run(run, e1, line)
        if run in H5B_LANES:
            r['H5b'] = h5b_run(run, e1, line)
        rep['runs'][run] = r
        print('[p128 id]', run, json.dumps({k: r[k] for k in ('B2_pass', 'G0_pass', 'G3_pass', 'E1_pass')}), 'H5a', r['H5a']['pass_'],
              'H5b', r.get('H5b', {}).get('pass_'), flush=True)
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub', '--runs', *a.runs], check=True)
    rep['m5'] = json.load(open(os.path.join(EV, 'sub.json')))
    try:
        fe = json.load(open(os.path.join(SM, 'fault', 'run.json'))).get('error') or ''
    except Exception as ex:   # noqa: BLE001
        fe = f'run.json が読めない {ex!r}'
    rep['S5'] = dict(error=fe[:300], fired='casmi26-p128-c のファイルが MANIFEST と違う' in fe)
    e = rep['runs'].get('e180_400', {})
    secs, se1, sc = (e.get('run') or {}).get('secs'), (e.get('E1') or {}).get('secs_e1'), (e.get('E1') or {}).get('secs_c128')
    LT = LINES['T']
    rep['T'] = dict(e180_secs=secs, secs_e1=se1, secs_c128=sc,
                    pass_=bool(secs is not None and se1 is not None and se1 <= LT['e1_max'] and secs <= LT['p125_e180_secs'] + se1 + LT['slack'] and (sc or 0) <= LT['c128_max']))
    R = rep['runs']
    rep['pass_'] = dict(B2=all(v['B2_pass'] for v in R.values()), G0=all(v['G0_pass'] for v in R.values()), G3=all(v['G3_pass'] for v in R.values()),
                        E1=all(v['E1_pass'] for v in R.values()), H5a=all(v['H5a']['pass_'] for v in R.values()),
                        H5b=all(v['H5b']['pass_'] for v in R.values() if 'H5b' in v), m5=all(v.get('pass_') for v in rep['m5'].values()),
                        S5=rep['S5']['fired'], T=rep['T']['pass_'])
    json.dump(rep, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p128 id] pass', json.dumps(rep['pass_']), flush=True)


if __name__ == '__main__':
    main()
