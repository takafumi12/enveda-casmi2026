"""PROP-110 起案時の数え (記述、CPU 数分)。open_msms の MultiMS2 部分の構造・装置・adduct・train との重なり、
MDE の見積もり (P と δ の engine 1 の list の RR の paired 差の SD を p102 b12 の jnp_c1・MB116 から)。
同一性は casmi.metric の key (p034 の open_keys.parquet = metric_key の写し) と split_v2 の metric_key。
出力: experiments/evidence/p110-draft/draft.json (集計だけ、分子ごとの表は出さない)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p110_draft.py
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.path.realpath(ROOT / 'data'))
P = D / 'processed'
OUT = ROOT / 'experiments/evidence/p110-draft'; OUT.mkdir(parents=True, exist_ok=True)
POS_STD = {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M-H2O+H]+'}


def vc(s, k=12):
    return {str(a): int(b) for a, b in s.value_counts().head(k).items()}


def q(s):
    return {str(x): round(float(s.quantile(x)), 3) for x in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(s) else {}


def main():
    cols = ['source', 'library', 'licence', 'clean', 'smiles', 'adduct', 'ionization_mode', 'instrument_type',
            'collision_energy_ev', 'precursor_mz']
    d = pd.read_parquet(D / 'external/open_msms/public_spectra.parquet', columns=cols)
    d = d[d.source == 'multims2'].reset_index(drop=True)
    km = pd.read_parquet(P / 'p034/open_keys.parquet')
    d = d.merge(km, on='smiles', how='left')
    assert len(d) > 18000 and d.key.notna().mean() > 0.99, (len(d), d.key.notna().mean())
    g = pd.read_parquet(P / 'splits/split_v2/groups.parquet',
                        columns=['metric_key', 'fold', 'j_layer', 'np_score', 'np_layer', 'main_lib', 'group_id', 'mono_mass'])
    g = g.dropna(subset=['metric_key']).drop_duplicates('metric_key')
    rows = pd.read_parquet(P / 'splits/split_v2/rows.parquet', columns=['group_id', 'ingest_lib'])
    nlib = rows.groupby('group_id').ingest_lib.nunique()
    nspec = rows.groupby('group_id').size()
    tims = None
    msg = set(pd.read_parquet(P / 'p003/msg_keys.parquet').key.dropna())
    h = pd.read_parquet(P / 'p096/h_set.parquet')
    hk = set(h[[c for c in h.columns if 'key' in c][0]].dropna())
    assert len(g) > 250_000 and len(msg) > 25_000 and len(hk) > 1000

    out = dict(n_spec=len(d), n_struct=int(d.key.nunique()), licence=vc(d.licence), library=vc(d.library),
               instrument=vc(d.instrument_type), adduct=vc(d.adduct), ion_mode=vc(d.ionization_mode),
               ce=vc(d.collision_energy_ev.round(0)), clean=vc(d.clean))
    s = d.groupby('key').agg(n=('key', 'size'), n_pos_std=('adduct', lambda a: int(a.isin(POS_STD).sum())),
                             n_neg=('ionization_mode', lambda a: int((a == 'negative').sum()))).reset_index()
    s = s.merge(g, left_on='key', right_on='metric_key', how='left')
    s['in_train'] = s.metric_key.notna()
    s['in_J'] = s.fold.eq('J')
    s['in_H'] = s.key.isin(hk)
    s['in_msg'] = s.key.isin(msg)
    s['n_train_lib'] = s.group_id.map(nlib)
    s['n_train_spec'] = s.group_id.map(nspec)
    t = s[s.in_train]
    out['struct'] = dict(in_train=int(s.in_train.sum()), not_train=int((~s.in_train).sum()),
                         in_J=int(s.in_J.sum()), J_layer=vc(t.j_layer.dropna()), in_H=int(s.in_H.sum()),
                         in_msg=int(s.in_msg.sum()), fold=vc(t.fold))
    c = t[~t.in_J & ~t.in_H]
    cp = c[c.n_pos_std > 0]
    out['cand'] = dict(desc='train にあり J・H に無い構造', n=len(c), n_pos_std=len(cp),
                       n_pos_std_np048=int((cp.np_score >= 0.48).sum()), np_layer_frac=round(float(cp.np_layer.mean()), 3),
                       np_score_q=q(cp.np_score), mass_q=q(cp.mono_mass), main_lib=vc(cp.main_lib),
                       n_train_lib=vc(cp.n_train_lib), n_train_spec_q=q(cp.n_train_spec), n_spec_q=q(cp.n),
                       n_pos_spec_q=q(cp.n_pos_std), in_msg=int(cp.in_msg.sum()))
    # 参照: J-np の正解・train 全体の NP_Score
    pan = pd.read_parquet(P / 'splits/split_v2/panels.parquet', columns=['panel', 'np_score', 'mono_mass'])
    out['ref'] = {pn: dict(n=int((pan.panel == pn).sum()), np_score_q=q(pan.loc[pan.panel == pn, 'np_score']),
                           mass_q=q(pan.loc[pan.panel == pn, 'mono_mass'])) for pn in pan.panel.unique()}
    out['ref']['train_all'] = dict(np_score_q=q(g.np_score.dropna()))
    # MDE: engine 1 の list の RR の paired 差 (δ 測る版 own3d_nodv − Ahmed base) の SD
    b = pd.read_parquet(P / 'p102/b12_paths.parquet')
    mde = {}
    for pn, x in b.groupby('panel'):
        dd = (x.e1_own3d_nodv - x.e1_base).astype(float)
        sd = float(dd.std(ddof=1)); nz = float((dd.abs() > 1e-9).mean())
        mde[pn] = dict(n=len(x), mean=round(float(dd.mean()), 4), sd=round(sd, 4), frac_moved=round(nz, 3),
                       **{f'mde80_n{n}': round(2.8 * sd / np.sqrt(n), 4) for n in (200, 300, 400, 600, 800)},
                       n_for_mde002=int(np.ceil((2.8 * sd / 0.02) ** 2)))
    out['mde_from_b12'] = mde
    json.dump(out, open(OUT / 'draft.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
