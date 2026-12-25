"""PROP-125 K1〜K5 の読むだけの集計 (書き込みは scratchpad だけ)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python <this> [lanes]
"""
import json, math, os, pickle, sys
ROOT = '/path/to/enveda'
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np, pandas as pd
import p114_spec as SP
from p120_glice import lane_saved

PR = SP.PR
OUT = os.path.dirname(os.path.abspath(__file__))
LANES = sys.argv[1].split(',') if len(sys.argv) > 1 else ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']

MK = {}
for f in ('p120/mkey.pkl', 'p122/mkey.pkl', 'p123/mkey.pkl'):
    p = os.path.join(PR, f)
    if os.path.exists(p):
        MK.update(pickle.load(open(p, 'rb')))
MKC = os.path.join(OUT, 'mkey_extra.pkl')
if os.path.exists(MKC):
    MK.update(pickle.load(open(MKC, 'rb')))


def _mk1(s):
    from casmi.metric import metric_key
    try:
        return s, metric_key(s)
    except Exception:
        return s, None


def mkeys(smis):
    need = sorted({s for s in smis if isinstance(s, str) and s and s not in MK})
    if need:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(4) as P:
            for s, k in P.imap_unordered(_mk1, need, chunksize=256):
                MK[s] = k
        ex = pickle.load(open(MKC, 'rb')) if os.path.exists(MKC) else {}
        ex.update({s: MK[s] for s in need}); pickle.dump(ex, open(MKC, 'wb'))
        print('mkey computed', len(need), flush=True)
    return [MK.get(s) if isinstance(s, str) else None for s in smis]


def fin(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def long(D, nm):
    rows = [(str(m), s, float(v)) for m, d in D.items() for s, v in (d or {}).items() if fin(v)]
    T = pd.DataFrame(rows, columns=['molecule_id', 'smiles', nm])
    T['mkey'] = mkeys(T.smiles.tolist())
    return T.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'], keep='first')


rep = {}
for L in LANES:
    W = os.path.join(PR, 'p121/smoke', L, 'kroot/kaggle/working')
    r = {}
    te = pd.read_parquet(os.path.join(json.load(open(os.path.join(PR, 'p121/smoke', L, 'run.json')))['comp'], 'test.parquet'),
                         columns=['molecule_id', 'adduct', 'ionization_mode'])
    te['molecule_id'] = te.molecule_id.astype(str)
    mols = set(te.molecule_id)
    # ---- K2 (b): 適用分子
    gl = json.load(open(os.path.join(W, 'gl_work/gl_out.json')))
    ice = json.load(open(os.path.join(W, 'ice_work/ice_out.json')))
    nb_gl = {str(m) for m, d in gl.items() if any(fin(v) for v in (d or {}).values())}
    nb_ice = {str(m) for m, d in ice.items() if any(fin(v) for v in (d or {}).values())}
    nb_ice_nn = {str(m) for m, d in ice.items() if any(v is not None for v in (d or {}).values())}
    nb_gl_nn = {str(m) for m, d in gl.items() if any(v is not None for v in (d or {}).values())}
    n1 = json.load(open(os.path.join(W, 'n1_work/n1_gl_raw.json')))
    n1_raw = {str(m) for m in n1['raw']}
    n1_kept = {m for m in n1_raw if m in nb_ice_nn and any(fin(v) for v in (ice.get(m) or {}).values())}
    sp, GLs, ICEs, app_gl, app_ice = lane_saved(L)
    app_gl = {str(m) for m in app_gl}; app_ice = {str(m) for m in app_ice}
    r['n_mol'] = len(mols)
    r['gl_mols'] = dict(judge=len(app_gl), nb=len(nb_gl), both=len(app_gl & nb_gl), judge_only=sorted(app_gl - nb_gl), nb_only=sorted(nb_gl - app_gl))
    r['ice_mols'] = dict(judge=len(app_ice), nb=len(nb_ice), both=len(app_ice & nb_ice), judge_only=sorted(app_ice - nb_ice), nb_only=sorted(nb_ice - app_ice))
    r['nb_nonfinite_but_notnone'] = dict(gl=len(nb_gl_nn - nb_gl), ice=len(nb_ice_nn - nb_ice))
    r['n1'] = dict(raw=len(n1_raw), kept_ice_scope=len(n1_kept), raw_in_judge_app_gl=len(n1_raw & app_gl))
    # 適用分子の根: [M+H]+ の spectrum の有無 (GL)、positive の [M+H]+/[M+Na]+ (ICE)
    hasH = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
    hasHNa = set(te[(te.adduct.isin(['[M+H]+', '[M+Na]+'])) & (te.ionization_mode == 'positive')].molecule_id)
    r['spec_root'] = dict(hasH=len(hasH), hasHNa=len(hasHNa), judge_gl_wo_H=len(app_gl - hasH), nb_gl_wo_H=len(nb_gl - hasH),
                          judge_ice_wo_HNa=len(app_ice - hasHNa), nb_ice_wo_HNa=len(nb_ice - hasHNa))
    # frag の対象 (GL も ICE も無い分子) の比較: 判定 = app_gl|app_ice の外、NB = gl_of (H1 + N1 'ice' 範囲) も ICE の not-None も無い
    judge_cov = app_gl | app_ice
    nb_cov = nb_gl_nn | n1_kept | nb_ice_nn
    fr = json.load(open(SP.rp(f'p120/frag/{L}.json')))
    r['frag_mols'] = dict(judge_uncov=len(mols - judge_cov), nb_uncov=len(mols - nb_cov), both_uncov=len((mols - judge_cov) & (mols - nb_cov)),
                          judge_frag_scored=len(fr), nb_cov_minus_judge_cov=len(nb_cov - judge_cov), judge_cov_minus_nb_cov=len(judge_cov - nb_cov))
    # ---- K2 (c): A の集合 (判定の p120/feat) に NB の点を mkey で
    F = pd.read_parquet(SP.rp(f'p120/feat/{L}.parquet'), columns=['molecule_id', 'key', 'mkey', 'smiles', 'formula', 'gl', 'ice', 'frag', 'e1_raw', 'pc_z', 'A_a'])
    F['molecule_id'] = F.molecule_id.astype(str)
    Tg, Ti = long(gl, 'nb_gl'), long(ice, 'nb_ice')
    G = F.merge(Tg[['molecule_id', 'mkey', 'nb_gl']], on=['molecule_id', 'mkey'], how='left').merge(Ti[['molecule_id', 'mkey', 'nb_ice']], on=['molecule_id', 'mkey'], how='left')
    assert len(G) == len(F)
    cj_g, cn_g = G.molecule_id.isin(app_gl), G.molecule_id.isin(nb_gl)
    cj_i, cn_i = G.molecule_id.isin(app_ice), G.molecule_id.isin(nb_ice)
    r['setF'] = dict(rows=len(F), mols=int(F.molecule_id.nunique()),
                     gl=dict(nb_app_rows=int(cn_g.sum()), nb_app_rows_no_nbpt=int((cn_g & G.nb_gl.isna()).sum()),
                             judge_app_rows=int(cj_g.sum()), judge_app_rows_no_nbpt=int((cj_g & G.nb_gl.isna()).sum()),
                             judge_feat_has=int(G.gl.notna().sum()), judge_feat_has_outside_app=int((G.gl.notna() & ~cj_g).sum()),
                             judge_app_feat_missing=int((cj_g & G.gl.isna()).sum()),
                             pattern_bitmatch_if_nb_add=bool(((G.gl.notna()) == cn_g).all()),
                             rows_pattern_diff=int(((G.gl.notna()) != cn_g).sum())),
                     ice=dict(nb_app_rows=int(cn_i.sum()), nb_app_rows_no_nbpt=int((cn_i & G.nb_ice.isna()).sum()),
                              judge_app_rows=int(cj_i.sum()), judge_app_rows_no_nbpt=int((cj_i & G.nb_ice.isna()).sum()),
                              judge_feat_has=int(G.ice.notna().sum()), judge_feat_has_outside_app=int((G.ice.notna() & ~cj_i).sum()),
                              judge_app_feat_missing=int((cj_i & G.ice.isna()).sum()),
                              rows_pattern_diff=int(((G.ice.notna()) != cn_i).sum())))
    # 判定の点と NB の点の値の差 (両方ある行)
    both = G.gl.notna() & G.nb_gl.notna()
    r['setF']['gl_val'] = dict(n=int(both.sum()), med_abs=float((G.gl - G.nb_gl)[both].abs().median()) if both.any() else None,
                               p95_abs=float((G.gl - G.nb_gl)[both].abs().quantile(.95)) if both.any() else None)
    both = G.ice.notna() & G.nb_ice.notna()
    r['setF']['ice_val'] = dict(n=int(both.sum()), med_abs=float((G.ice - G.nb_ice)[both].abs().median()) if both.any() else None,
                                p95_abs=float((G.ice - G.nb_ice)[both].abs().quantile(.95)) if both.any() else None)
    # ---- NB の A′ の集合 (A_a_inB) にも
    A = pd.read_parquet(os.path.join(W, 'p121/A.parquet'))
    A['molecule_id'] = A.molecule_id.astype(str)
    Ab = A[A.A_a_inB].copy()
    Ab['mkey'] = mkeys(Ab.smiles.tolist())
    Ag = Ab.merge(Tg[['molecule_id', 'mkey', 'nb_gl']], on=['molecule_id', 'mkey'], how='left').merge(Ti[['molecule_id', 'mkey', 'nb_ice']], on=['molecule_id', 'mkey'], how='left')
    cn_g, cn_i = Ag.molecule_id.isin(nb_gl), Ag.molecule_id.isin(nb_ice)
    r['setA_nb'] = dict(rows=len(Ab), mols=int(Ab.molecule_id.nunique()), no_mkey=int(Ab.mkey.isna().sum()),
                        gl_app_rows=int(cn_g.sum()), gl_add_rows=int((cn_g & Ag.nb_gl.isna()).sum()),
                        ice_app_rows=int(cn_i.sum()), ice_add_rows=int((cn_i & Ag.nb_ice.isna()).sum()),
                        mkey_dup_rows=int(Ab.duplicated(['molecule_id', 'mkey'], keep=False).sum()),
                        frag_target_mols=int(Ab[~Ab.molecule_id.isin(nb_cov)].molecule_id.nunique()),
                        frag_target_rows=int((~Ab.molecule_id.isin(nb_cov)).sum()))
    # ---- K5: A′ と判定の集合の (分子, key) と smiles・formula
    J = F.merge(Ab[['molecule_id', 'key', 'smiles', 'mkey']].rename(columns={'smiles': 'a_smi', 'mkey': 'a_mkey'}), on=['molecule_id', 'key'], how='outer', indicator=True)
    r['K5_set'] = dict(both=int((J._merge == 'both').sum()), judge_only=int((J._merge == 'left_only').sum()), nb_only=int((J._merge == 'right_only').sum()))
    bj = J[J._merge == 'both']
    r['K5_set'].update(smiles_eq=int((bj.smiles == bj.a_smi).sum()), mkey_eq=int((bj.mkey == bj.a_mkey).sum()))
    if (bj.smiles != bj.a_smi).any():
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from rdkit import Chem
        def fo(s):
            try:
                return CalcMolFormula(Chem.MolFromSmiles(s))
            except Exception:
                return None
        d = bj[bj.smiles != bj.a_smi]
        r['K5_set']['formula_eq_on_smiles_diff'] = int(sum(fo(s) == f for s, f in zip(d.a_smi, d.formula)))
        r['K5_set']['n_smiles_diff'] = int(len(d))
    r['K5_feat_mkey_dup_rows'] = int(F.duplicated(['molecule_id', 'mkey'], keep=False).sum())
    # ---- K1: NB の v5 の窓 (base_keys.pkl = A のセルの前の BASE の key) と判定の窓 (p114/base_v5) の一致
    bk = pickle.load(open(os.path.join(W, 'p121/base_keys.pkl'), 'rb'))
    B5 = pickle.load(open(os.path.join(PR, 'p114/base_v5', f'{L}.pkl'), 'rb'))
    B5 = B5[0] if isinstance(B5, tuple) else B5
    eqk = sum(1 for m, v in B5.items() if list(bk.get(str(m), [])) == list(v[1]))
    r['K1_window_keys_eq'] = dict(n=len(B5), eq=eqk)
    # ---- K4: pc_lists_v5.json と p119/pc_deep の v5
    P5 = json.load(open(os.path.join(W, 'pc_lists_v5.json')))
    D = json.load(open(os.path.join(PR, 'p119/pc_deep', f'{L}.json')))['mol']
    n = eqs = eqf = 0; dmax = 0.0; keys5 = set()
    for m, v in D.items():
        v = v.get('v5') or {}
        p = P5.get(str(m)) or {}
        keys5 |= set(p.keys())
        if not v.get('pc') and not p.get('pc'):
            continue
        n += 1
        eqs += int(list(v.get('pc') or []) == list(p.get('pc') or [])[:25])
        a, b = np.asarray(v.get('pc_fz') or [], float), np.asarray((p.get('pc_fz') or [])[:25], float)
        if len(a) == len(b) and len(a):
            dmax = max(dmax, float(np.abs(a - b).max())); eqf += int(np.allclose(a, b, atol=1e-6))
    r['K4_pc'] = dict(n=n, smiles_eq=eqs, fz_eq=eqf, fz_maxabs=dmax, nb_keys=sorted(keys5),
                      top_pop_eq=sum(1 for m, v in D.items() if (v.get('v5') or {}).get('pc_pop') and abs((P5.get(str(m)) or {}).get('top_pop', -9) - v['v5']['pc_pop'][0]) < 1e-6))
    rep[L] = r
    print(L, json.dumps({k: (v if not isinstance(v, dict) else {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()}) for k, v in r.items()}, default=str), flush=True)
json.dump(rep, open(os.path.join(OUT, 'k125_check.json'), 'w'), indent=1, default=str)
