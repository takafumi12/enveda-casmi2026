"""PROP-147 段 1: lane hx の δ_R の 155 列の表 (.venv、CPU)。scripts/p136/delta_tab_r.py の hx 版。
O の hx の表 (data/processed/p133/feat/hx.parquet = PROP-133 の表、共通の列・層の列はそのまま) の e1__ の列を全部外し、
R_m の注入 (scripts/p136/hinj_m.py --set hx --mode set → data/processed/p147/hfeat_m/hx_up1_inj/c*of24.pkl) の 126 列 (p136-rule-s3 の columns.json) に替える。
assert (delta_tab_r と同じ物): 行と (molecule_id, key) が O の hx の表と同じ / 注入の部品の sha256 = p136-rule-s3 の R_m / mode set / analog_leak 0 / rdkit 2025.03.6 /
  155 列が全部在る / e1__ の全欠け・全ゼロの列は δ_R の H・EV1 の表 (p136-s3/table_r.json) にある列だけ / 元素 5 列の分散 > 0 / 無限 0 /
  C2 (hide == 'h') の正解の行の lib・e1__lib_* = 0 / e1_ok ≥ 98% / noe1 ≤ max(5, 2%) / 共通 23 列の sha が O の hx の表と同じ
→ data/processed/p147/feat_r/hx.parquet (git 外)、experiments/evidence/p147-s1/table_r_hx.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/tab_r_hx.py
"""
import glob, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'scripts/p134'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
HF = os.path.join(PR, 'p147/hfeat_m/hx_up1_inj')
OUT = os.path.join(PR, 'p147/feat_r/hx.parquet')
EVJ = os.path.join(ROOT, 'experiments/evidence/p147-s1/table_r_hx.json')
RS3 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/rules_s3.json')))
CJ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-rule-s3/columns.json')))
FE = CJ['features']; assert len(FE) == 155
E1 = [c[4:] for c in FE if c.startswith('e1__')]; assert len(E1) == 126
EL = ['el_c', 'el_n', 'el_o', 'el_sum', 'el_rank']
LIB0 = ['lib'] + ['e1__lib_' + c for c in ('max', 'mean', 'top3', 'nspec', 'cos', 'hit', 'same_adduct', 'x_fz')]
TR = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/table_r.json')))['sets']
OHX = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s0/table.json')))['sets']['hx']


def log(*a):
    print('[p147 tab_r_hx]', *a, flush=True)


SMOKE = os.environ.get('P147_TAB_SMOKE') == '1'   # 配線の確かめ: smoke の chunk の問いだけ・出力は scratch (assert の一部は全体でだけ)


def main():
    import p120_feat as PF
    import p128_table as T8
    COMMON = PF.A_FEATS + PF.F_HP + PF.F_GLICE
    global HF, OUT, EVJ
    if SMOKE:
        HF = HF + '_smoke'; OUT = os.path.join(os.environ['P147_SCRATCH'], 'hx_tab_smoke.parquet'); EVJ = OUT + '.json'
        for f in (OUT, EVJ):
            if os.path.exists(f):
                os.remove(f)
    assert not os.path.exists(OUT), f'{OUT} が既にある'
    os.makedirs(os.path.dirname(OUT), exist_ok=True); os.makedirs(os.path.dirname(EVJ), exist_ok=True)
    fz = RS3['e1_version']['R_m']
    fs = sorted(glob.glob(os.path.join(HF, 'c*of24.pkl')))
    assert len(fs) == (1 if SMOKE else 24), ('chunk が揃っていない', len(fs))
    R, cols, metas = {}, None, []
    for f in fs:
        d = pickle.load(open(f, 'rb')); m = d['meta']
        assert m['mode'] == 'set' and m['parts']['name'] == 'R_m' and not m['ident'], (f, m['mode'], m['parts'])
        assert all(m['parts']['sha'][r] == fz[r] for r in m['parts']['sha']), (f, '部品の sha256 が p136-rule-s3 と違う')
        assert m['cnt']['analog_leak'] == 0 and m['rdkit'] == '2025.03.6', (f, m['cnt'], m['rdkit'])
        cols = cols or m['cols']; assert m['cols'] == cols
        metas.append(dict(chunk=m['chunk'], cnt=m['cnt'], inj=m['inj_stats'], run_s=m['run_s']))
        for q, r in d['rec'].items():
            R[q] = (np.asarray(r['ok'], bool), list(r['key']), r['M'])
    O = pd.read_parquet(os.path.join(PR, 'p133/feat/hx.parquet'))
    O['molecule_id'] = O.molecule_id.astype(str)
    if SMOKE:
        O = O[O.molecule_id.isin(set(R))].reset_index(drop=True)
    T = O.drop(columns=[c for c in O.columns if c.startswith('e1__')] + ['e1_ok'], errors='ignore').reset_index(drop=True)
    ci = [cols.index(c) for c in E1]
    V = np.full((len(T), len(E1)), np.nan, np.float32); okall = np.zeros(len(T), bool)
    keyne, miss = 0, []
    for m, ii in T.groupby('molecule_id', sort=False).indices.items():
        if m not in R:
            miss.append(m); continue
        ok, ks, M = R[m]
        assert len(ok) == len(ii) and int(ok.sum()) == len(ks) == M.shape[0], (m, len(ok), len(ii), len(ks), M.shape)
        jj = ii[ok]
        keyne += int((T.key.values[jj] != np.asarray(ks)).sum())
        V[jj] = M[:, ci]; okall[jj] = True
    D = pd.concat([T, pd.DataFrame(V, columns=['e1__' + c for c in E1], index=T.index)], axis=1)
    D['e1_ok'] = okall
    assert (D.molecule_id.values == O.molecule_id.values).all() and (D.key.values == O.key.values).all()
    lack = [c for c in FE if c not in D.columns]
    assert not lack, ('δ_R の 155 列に無い列', lack)
    ec = ['e1__' + c for c in E1]
    X = D.loc[okall, ec]
    allnan = [c for c in ec if X[c].isna().all()]
    allzero = [c for c in ec if (X[c].fillna(0) == 0).all()]
    ok_nan = set().union(*[TR[l]['allnan_cols'] for l in ('h', 'ev1')]); ok_zero = set().union(*[TR[l]['allzero_cols'] for l in ('h', 'ev1')])
    assert set(allnan) <= ok_nan and set(allzero) <= ok_zero, ('全欠け・全ゼロの列が δ_R の H・EV1 と違う', allnan, allzero)
    elv = {c: float(np.nanvar(X['e1__' + c].values)) for c in EL}
    assert all(v > 0 for v in elv.values()), ('元素 5 列の分散が 0', elv)
    nonfin = int((~np.isfinite(X.values) & ~np.isnan(X.values)).sum())
    assert nonfin == 0, ('無限の値', nonfin)
    HXM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'hide'])
    c2 = D.molecule_id.isin(set(HXM.molecule_id[HXM.hide == 'h'].astype(str))).values
    y = D.y.astype(bool).values
    Yok = D[y & okall & c2]
    lib0 = {c: float(np.nanmax(np.abs(Yok[c].values))) if len(Yok) else None for c in LIB0}
    assert all(v in (0, None) for v in lib0.values()), ('C2 の正解の行に library の点', lib0)
    tr = D[y].groupby('molecule_id').e1_ok.any()
    noe1 = sorted(set(miss) | set(tr[~tr].index))
    if SMOKE:
        log('SMOKE', len(R), 'mols', okall.mean(), 'allzero', allzero, 'lib0', lib0, 'noe1', noe1); return
    assert len(noe1) <= max(5, 0.02 * D.molecule_id.nunique()), ('noe1 が多い', len(noe1))
    assert okall.mean() >= 0.98, ('e1_ok < 98%', okall.mean())
    sh = T8.sha_cols(D, COMMON)
    assert sh == OHX['common23_sha'], ('共通 23 列が O の hx の表と違う', sh, OHX['common23_sha'])
    D.to_parquet(OUT, index=False)
    res = dict(prop='PROP-147', id='p147-s1', stage='段 1 hx の δ_R の 155 列の表 (e1 = R_m の注入)', rows=int(len(D)), mols=int(D.molecule_id.nunique()),
               e1_ok=int(okall.sum()), e1_not_ok=int((~okall).sum()), e1_not_ok_O=OHX['e1_not_ok'], truth_rows=int(y.sum()),
               truth_not_ok=int((y & ~okall).sum()), no_rec_mols=len(miss), noe1_mols=noe1, lib0_rows=int(len(Yok)), score_key_ne_table_key=keyne,
               allnan_cols=allnan, allzero_cols=allzero, el_var=elv, lib0_truth_max=lib0, common23_sha=sh, chunks=metas)
    json.dump(res, open(EVJ, 'w'), indent=1, ensure_ascii=False, default=float)
    log('DONE', json.dumps({k: v for k, v in res.items() if k != 'chunks'}, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
