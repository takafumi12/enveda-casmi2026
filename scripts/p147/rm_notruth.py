"""PROP-147 段 3 の落とし穴の確かめ: 天然物の側の rm の問いの ~20% に正解の行が A の集合 (feat_r/rm の候補) に無いのはなぜか。
.venv、CPU 軽、記述だけ (判定に使わない)。

問いごとの「正解の行あり」(casmi.metric の key で、rm_rows.py の y_mk と同じ規則) を問いの属性で割って率を並べる:
  kind・library・regime・極性 (正のみ/負のみ/両方)・adduct の組 ([M+H]+ か [M-H]- を含むか)・装置・spectrum の本数・ppm・target の質量
出力: experiments/evidence/p147-s3/rm_notruth.json
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/rm_notruth.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAIN = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')))
RM = os.path.join(MAIN, 'processed/p147/rm')
OUT = os.path.join(ROOT, 'experiments/evidence/p147-s3/rm_notruth.json')


def rate(df, by):
    g = df.groupby(by, dropna=False).agg(n=('notruth', 'size'), notruth=('notruth', 'mean'))
    return {str(k): dict(n=int(r.n), notruth=round(float(r.notruth), 4)) for k, r in g.iterrows()}


def main():
    import rm_rows as RR
    Mt = pd.read_parquet(os.path.join(RM, 'panel/meta.parquet')); Mt['molecule_id'] = Mt.molecule_id.astype(str)
    Tr = pd.read_parquet(os.path.join(RM, 'panel/truth.parquet')); Tr['molecule_id'] = Tr.molecule_id.astype(str)
    assert Tr.molecule_id.is_unique
    F = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'), columns=['molecule_id', 'mkey', 'y'])
    F['molecule_id'] = F.molecule_id.astype(str)
    TS = RR.mkey_sets(list(zip(Tr.molecule_id, Tr.smiles.astype(str))))
    F['y_mk'] = [isinstance(k, str) and k in TS[m] for m, k in zip(F.molecule_id.values, F.mkey.values)]
    q = F.groupby('molecule_id').agg(pos=('y_mk', 'any'), n_cand=('y_mk', 'size'))
    te = pd.read_parquet(os.path.join(RM, 'panel/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz'])
    te['molecule_id'] = te.molecule_id.astype(str)
    ta = te.groupby('molecule_id').agg(
        pol=('ionization_mode', lambda s: 'both' if s.nunique() > 1 else s.iloc[0]),
        n_spec=('adduct', 'size'),
        has_mh=('adduct', lambda s: bool(s.isin(['[M+H]+', '[M-H]-']).any())),
        has_2m=('adduct', lambda s: bool(s.astype(str).str.startswith('[2M').any())),
        only_na_like=('adduct', lambda s: bool((~s.isin(['[M+H]+', '[M-H]-'])).all())),
        tims=('instrument_type', lambda s: bool(s.astype(str).str.contains('TOF', case=False).any())),
        inst_na=('instrument_type', lambda s: bool(s.isna().all())),
        adducts=('adduct', lambda s: '|'.join(sorted(set(s.astype(str))))))
    X = Mt[['molecule_id', 'kind', 'layer', 'library', 'regime', 'ppm', 'target', 'source', 'e_side', 'n_copy', 'truth_gen']].merge(
        ta, on='molecule_id', how='left', validate='1:1').merge(q, on='molecule_id', how='left', validate='1:1')
    X['in_table'] = X.pos.notna()
    X['notruth'] = ~(X.pos.fillna(False).astype(bool))
    Xt = X[X.in_table].copy()
    side = np.where(Xt.kind.str.endswith('n'), 'np', 'e')
    Xt['side'] = side
    rep = dict(prop='PROP-147', id='p147-s3 rm の正解なしの問い (記述)', n_q=int(len(X)), n_in_table=int(X.in_table.sum()),
               note='正解の行 = 表 feat_r/rm の候補の metric key が正解の SMILES の metric key に当たる (rm_rows.py の y_mk と同じ)。表に無い問い (欠け 112) は除く')
    rep['by_kind'] = rate(Xt, 'kind')
    N = Xt[Xt.side == 'np'].copy()
    N['mass_bin'] = pd.cut(N.target, [0, 300, 500, 700, 900, 5000]).astype(str)
    N['ppm_bin'] = pd.cut(N.ppm.abs(), [-0.01, 1, 3, 5, 10, 1e9]).astype(str)
    N['nspec_bin'] = pd.cut(N.n_spec, [0, 1, 2, 4, 100]).astype(str)
    rep['np'] = {c: rate(N, c) for c in ('library', 'regime', 'pol', 'has_mh', 'has_2m', 'only_na_like', 'tims', 'inst_na', 'mass_bin', 'ppm_bin',
                                          'nspec_bin', 'truth_gen', 'n_copy', 'source')}
    rep['np_kind_x_pol'] = rate(N, ['kind', 'pol'])
    rep['np_kind_x_has_mh'] = rate(N, ['kind', 'has_mh'])
    rep['np_lib_x_has_mh'] = rate(N, ['library', 'has_mh'])
    E = Xt[Xt.side == 'e']
    rep['e'] = {c: rate(E, c) for c in ('library', 'pol', 'has_mh')}
    top = N[N.notruth].adducts.value_counts().head(15)
    rep['np_notruth_top_adducts'] = {k: int(v) for k, v in top.items()}
    rep['np_all_top_adducts'] = {k: int(v) for k, v in N.adducts.value_counts().head(15).items()}
    # ---- 表 (feat_r) と候補 (cands) に正解の engine 1 の key (IK14) が居るか・正解の SMILES の電荷・断片・質量のずれ
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    Cd = pd.read_parquet(os.path.join(RM, 'cands/rm.parquet'), columns=['molecule_id', 'key']); Cd['molecule_id'] = Cd.molecule_id.astype(str)
    Fk = pd.read_parquet(os.path.join(RM, 'feat_r/rm.parquet'), columns=['molecule_id', 'key']); Fk['molecule_id'] = Fk.molecule_id.astype(str)
    fk = Fk.groupby('molecule_id').key.apply(set); ck = Cd.groupby('molecule_id').key.apply(set)
    N = N.merge(Mt[['molecule_id', 'key']], on='molecule_id', how='left', validate='1:1').merge(Tr[['molecule_id', 'smiles']], on='molecule_id', how='left', validate='1:1')
    N['tk_in_table'] = [k in fk.get(m, set()) for m, k in zip(N.molecule_id, N.key)]
    N['tk_in_cands'] = [k in ck.get(m, set()) for m, k in zip(N.molecule_id, N.key)]

    def info(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return (np.nan, 0, 0)
        return (CalcExactMolWt(m), Chem.GetFormalCharge(m), len(Chem.GetMolFrags(m)))
    I = np.array([info(s) for s in N.smiles.astype(str)], dtype=float)
    N['mw'], N['charge'], N['nfrag'] = I[:, 0], I[:, 1], I[:, 2]
    N['dmass_ppm'] = (N.mw - N.target) / N.target * 1e6
    N['charged'] = N.charge != 0; N['multi_frag'] = N.nfrag > 1; N['dmass_gt10'] = N.dmass_ppm.abs() > 10
    rep['np_truthkey'] = {nt: dict(n=int(len(g)), tk_in_table=round(float(g.tk_in_table.mean()), 4), tk_in_cands=round(float(g.tk_in_cands.mean()), 4),
                                   charged=round(float(g.charged.mean()), 4), multi_frag=round(float(g.multi_frag.mean()), 4),
                                   dmass_gt10=round(float(g.dmass_gt10.mean()), 4), dmass_ppm_q50=round(float(g.dmass_ppm.abs().median()), 3))
                          for nt, g in (('notruth', N[N.notruth]), ('truth', N[~N.notruth]))}
    # 分子ごとの例 (SMILES) はコンペデータ由来なので evidence に書かない
    rep['n_cand'] = dict(np_notruth_q50=float(N[N.notruth].n_cand.median()), np_truth_q50=float(N[~N.notruth].n_cand.median()))
    json.dump(rep, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(rep, ensure_ascii=False)[:6000])


if __name__ == '__main__':
    main()
