"""PROP-125 段 1 の残り (司令 11-03 要判断 1): 判定側の formula を NB と同じ A′ の SMILES から作り直して、まとめた C を再生する (.venv、CPU)。
9 lane: p120/feat の表を A′ 差し替え (p123_fit.aprime_swap) → formula を A′ の smiles (p121/a0/A) から CalcMolFormula で作り直す →
        gl_z・gl_rank・ice_z・ice_rank・frag_z を p120_feat.grp_z で作り直す → p123_fit.rel → 保存の重み 16 本の点の平均 → p120_fit.ranks。
J-c1np・J-c1x: A′ が無い (NB の対象外) ので formula は p120/smi のまま = 差は定義で 0 (同じ計算を回して確かめる)。
線 (司令): D3 の |差| ≤ 0.002 かつ J の |差| ≤ 0.005 なら NB は A′ の SMILES の formula で作り、作り直した判定側を以後の基準にする。
出力: experiments/evidence/p125-c0/formula/formula.json、data/processed/p125/c0/formula/{feat_<lane>.parquet, per_mol.parquet} (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p125_formula.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p120_feat as PF  # noqa: E402
import p123_fit as D  # noqa: E402
import p125_c0 as C0  # noqa: E402

PR = FT.PR
OUT = os.path.join(PR, 'p125/c0/formula')
EV = os.path.join(ROOT, 'experiments/evidence/p125-c0/formula')
ZC = ['gl_z', 'gl_rank', 'ice_z', 'ice_rank', 'frag_z']
_FC = {}


def formula(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    if not isinstance(s, str) or not s:
        return None
    if s not in _FC:
        m = Chem.MolFromSmiles(s)
        _FC[s] = CalcMolFormula(m) if m is not None else None
    return _FC[s]


def reformula(F, lane):
    """F (A′ 差し替え済みの 9 lane の表) の formula を A′ の smiles から作り直し、群の z を作り直す。戻り (表, 数え)"""
    A = pd.read_parquet(os.path.join(D.APRIME, f'{lane}.parquet'), columns=['molecule_id', 'key', 'smiles'])
    A['molecule_id'] = A.molecule_id.astype(str)
    A = A.rename(columns={'smiles': 'smiles_ap'}).drop_duplicates(['molecule_id', 'key'])
    M = F[['molecule_id', 'key']].merge(A, on=['molecule_id', 'key'], how='left', validate='many_to_one')
    assert len(M) == len(F)
    G = F.copy().reset_index(drop=True)
    G['smiles_ap'] = M.smiles_ap.values
    G['formula_ap'] = [formula(s) for s in G.smiles_ap.values]
    st = dict(rows=int(len(G)), smiles_ap_missing=int(G.smiles_ap.isna().sum()),
              smiles_diff=int((G.smiles_ap.fillna('') != G.smiles.fillna('')).sum()),
              formula_diff=int((G.formula_ap.fillna('') != G.formula.fillna('')).sum()))
    st['formula_diff_mols'] = int(G.molecule_id[G.formula_ap.fillna('') != G.formula.fillna('')].nunique())
    old = {c: G[c].astype(float).values.copy() for c in ZC}
    G['formula'] = G.formula_ap
    G['gl_z'], G['gl_rank'] = PF.grp_z(G, 'gl')
    G['ice_z'], G['ice_rank'] = PF.grp_z(G, 'ice')
    G['frag_z'], _ = PF.grp_z(G, 'frag')
    zd = {}
    for c in ZC:
        x, y = old[c], G[c].astype(float).values
        d = ~((np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-6))
        zd[c] = dict(rows=int(d.sum()), mols=int(G.molecule_id[d].nunique()), truth_rows=int((d & G.y.values.astype(bool)).sum()))
    st['z_diff'] = zd
    return G.drop(columns=['smiles_ap', 'formula_ap']), st


def main():
    import lightgbm as lgb
    import p119_score as PS
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    L9 = D.lanes9()
    FL, FN, cnt = {}, {}, {}
    for l in L9:
        F = pd.read_parquet(os.path.join(D.FEAT120, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        F0 = F if l == 'jnp_c1' else D.aprime_swap(F, l)[0]
        F1, cnt[l] = reformula(F0.reset_index(drop=True), l)
        FL[l] = D.rel(F0.reset_index(drop=True), 'molecule_id'); FN[l] = D.rel(F1, 'molecule_id')
        print('[p125 formula]', l, json.dumps(cnt[l], ensure_ascii=False), flush=True)
    for l in C0.J2:
        F = pd.read_parquet(D.JC1NP if l == 'j_c1np' else D.JC1X); F['molecule_id'] = F.molecule_id.astype(str)
        FL[l] = FN[l] = D.rel(F, 'molecule_id')
        cnt[l] = dict(note='A′ が無い (NB の対象外)。formula は p120/smi のまま、差は定義で 0')
    models = {(arm, sd): lgb.Booster(model_file=os.path.join(C0.MOD, f'{arm}_s{sd}.txt')) for arm in ('bp_allow', 'c_rel') for sd in C0.SEEDS8}
    rk = {}
    moved = {}
    for arm in ('bp_allow', 'c_rel'):
        fs = C0.feats(arm)
        for l in L9 + list(C0.J2):
            mo = np.mean([models[(arm, sd)].predict(FL[l][fs]) for sd in C0.SEEDS8], axis=0)
            mn = np.mean([models[(arm, sd)].predict(FN[l][fs]) for sd in C0.SEEDS8], axis=0)
            rk[('old', arm, l)] = FT.ranks(FL[l], mo); rk[('new', arm, l)] = FT.ranks(FN[l], mn)
            # 25 本の順が動いた分子 (点の差で順が変わる分子)
            o = FL[l].assign(p=mo); n = FN[l].assign(p=mn)
            def top25(T):
                T = T.sort_values(['molecule_id', 'p', 'A_a_rank'], ascending=[True, False, True], kind='stable')
                return T.groupby('molecule_id').key.apply(lambda s: tuple(s.head(25)))
            to, tn = top25(o), top25(n)
            moved[(arm, l)] = dict(mols=int(len(to)), top25_changed=int((to != tn.reindex(to.index)).sum()),
                                   point_maxabs=float(np.abs(mo - mn).max()))
        if arm == 'c_rel':
            pass
    # まとめた C の D3 (agg と同じ器)
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    key = list(zip(S1.lane, S1.molecule_id))
    res = dict(prop='PROP-125', stage='p125-c0 formula (司令 11-03 要判断 1)', counts=cnt,
               moved={f'{a}|{l}': v for (a, l), v in moved.items()}, D3={}, cells={}, J={})
    for arm in ('bp_allow', 'c_rel'):
        for v in ('old', 'new'):
            r = np.array([int(rk[(v, arm, l)].get(m, 0)) for l, m in key])
            S1[f'{arm}_{v}'] = FT.rr(r)
        c_old = PS.contrast(S1, f'{arm}_old', 'base'); c_new = PS.contrast(S1, f'{arm}_new', 'base'); c_d = PS.contrast(S1, f'{arm}_new', f'{arm}_old')
        res['D3'][arm] = dict(old=c_old['D3']['d'], new=c_new['D3']['d'], new_minus_old=c_d['D3']['d'],
                              mols_rr_changed=int((S1[f'{arm}_new'] != S1[f'{arm}_old']).sum()))
        res['cells'][arm] = {k: dict(old=c_old[k]['d'], new=c_new[k]['d']) for k in c_old if isinstance(c_old[k], dict) and 'd' in c_old[k] and k != 'D3'}
    V = D.v5j_load()
    for l in C0.J2:
        mids = sorted(FL[l].molecule_id.unique()); ref = V[l].reindex(mids).values
        for arm in ('bp_allow', 'c_rel'):
            ro = FT.rr([int(rk[('old', arm, l)].get(m, 0)) for m in mids]); rn = FT.rr([int(rk[('new', arm, l)].get(m, 0)) for m in mids])
            res['J'][f'{arm}|{l}'] = dict(old=float((ro - ref).mean()), new=float((rn - ref).mean()), new_minus_old=float((rn - ro).mean()))
    agg = json.load(open(os.path.join(ROOT, 'experiments/evidence/p125-c0/agg.json')))
    res['old_matches_agg'] = {a: abs(res['D3'][a]['old'] - agg['contrasts'][a + '_agg']['D3']['d']) < 1e-12 for a in ('bp_allow', 'c_rel')}
    dmax = max(abs(res['D3'][a]['new_minus_old']) for a in res['D3']); jmax = max(abs(v['new_minus_old']) for v in res['J'].values())
    res['line'] = dict(D3_abs_max=dmax, J_abs_max=jmax, D3_line=0.002, J_line=0.005, pass_=bool(dmax <= 0.002 and jmax <= 0.005),
                       decision='NB は A′ の SMILES の formula で作り、作り直した判定側を基準にする' if (dmax <= 0.002 and jmax <= 0.005) else '線を超えた → 司令へ')
    json.dump(res, open(os.path.join(EV, 'formula.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    for l in L9:
        FN[l].to_parquet(os.path.join(OUT, f'feat_{l}.parquet'), index=False)
    S1[['lane', 'molecule_id', 'panel', 'layer', 'base'] + [f'{a}_{v}' for a in ('bp_allow', 'c_rel') for v in ('old', 'new')]].to_parquet(os.path.join(OUT, 'per_mol.parquet'), index=False)
    print('[p125 formula]', json.dumps(dict(D3=res['D3'], J=res['J'], line=res['line'], old_matches_agg=res['old_matches_agg']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
