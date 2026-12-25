"""PROP-096 段 0-c の準備: R (窓の順位の物差し) の J・H の panel を、E180・MB116 の panel (data/processed/p033/panels) と同じ形式で作る。

- J-np・J-e180・J-alt: split_v2 の panels.parquet の分子と panel_spectra.parquet の固定の spectrum (eval-protocol §2.2 の seed 固定の抽出)。
  正解は truth_smiles (互変異性体を ',' で並べた分子は先頭、p050 と同じ)
- H: scripts/p096_prep.py の h_set.parquet の構造。spectrum は train の行から、その構造の行が最も多いライブラリを選び、
  分子ごとの本数 k を J-alt の k_target の分布から seed 0 で引いて (≤ 16)、そのライブラリの行から seed 0 で k 本 (eval-protocol §2.2 の型)
- pool から除く key (設計レビュー 2 巡目 B5): J・H の正解の key のうち、v2-pool の行が train だけに由来する (src == 1) もの。
  COCONUT にもある行 (src 3) は残す (自然被覆)。→ data/processed/p096/panels/drop_keys.parquet
出力: data/processed/p096/panels/<panel>/{test,truth}.parquet (git 外)、集計 experiments/evidence/p096-r0/panels.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p096_panels.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, HERE)
from casmi import metric  # noqa: E402
import p048_np as N  # noqa: E402  (read_train_rows)

SPLIT = os.path.join(MAIN, 'processed/splits/split_v2')
OUT = os.path.join(MAIN, 'processed/p096/panels')
EV = os.path.join(ROOT, 'experiments/evidence/p096-r0')
V2META = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool/pool_meta.parquet')
COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_ev']
PANELS = {'j_np': 'J-np', 'j_e180': 'J-e180', 'j_alt': 'J-alt'}


def read_rows(rows):
    df = N.read_train_rows(np.asarray(rows))
    meta = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'),
                           columns=['row', 'ionization_mode', 'instrument_type', 'collision_energy_ev', 'precursor_mz', 'adduct'])
    meta = meta[meta.row.isin(df.index)].set_index('row')
    for c in ('ionization_mode', 'instrument_type', 'collision_energy_ev', 'precursor_mz', 'adduct'):
        df[c] = meta.loc[df.index, c].values
    return df


def save(name, test, truth, rep):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    assert len(test) and len(truth) and test.molecule_id.isin(truth.molecule_id).all()
    test.to_parquet(os.path.join(d, 'test.parquet')); truth.to_parquet(os.path.join(d, 'truth.parquet'))
    rep[name] = dict(n_mol=int(truth.molecule_id.nunique()), n_spec=int(len(test)),
                     spec_per_mol_median=float(test.groupby('molecule_id').size().median()),
                     frac_mh=float((test.adduct == '[M+H]+').mean()))
    print(name, rep[name], flush=True)


def main():
    assert metric.rdkit_version_ok()
    rep = {}
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    ps = pd.read_parquet(os.path.join(SPLIT, 'panel_spectra.parquet'))
    allkeys = {}
    for name, p in PANELS.items():
        sub = pan[pan.panel == p].copy()
        sub['tsmi'] = sub.truth_smiles.str.split(',').str[0]
        rows = ps[ps.molecule_id.isin(sub.molecule_id)]
        df = read_rows(rows.row.values)
        t = rows.merge(df[COLS], left_on='row', right_index=True, how='left')
        assert t.ms2_mzs.notna().all()
        t = t.rename(columns={'row': 'spectrum_id'})[['molecule_id', 'spectrum_id'] + COLS]
        truth = pd.DataFrame(dict(molecule_id=sub.molecule_id.values, smiles=sub.tsmi.values,
                                  key=[metric.metric_key(s) for s in sub.tsmi]))
        assert truth.key.notna().all()
        allkeys[name] = set(truth.key)
        save(name, t, truth, rep)
    # H
    H = pd.read_parquet(os.path.join(MAIN, 'processed/p096/h_set.parquet'))
    rows = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id', 'ingest_lib'])
    ex = set(pd.read_parquet(os.path.join(SPLIT, 'excluded_rows.parquet'))['row'])
    rows = rows[rows.group_id.isin(H.group_id) & ~rows.row.isin(ex)]
    meta = pd.read_parquet(os.path.join(MAIN, 'processed/train_meta.parquet'), columns=['row', 'normalized_smiles', 'num_peaks'])
    rows = rows.merge(meta, on='row')
    rows = rows[rows.num_peaks > 0]
    ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
    rng = np.random.default_rng(0)
    pick, tr = [], []
    for k, gid in zip(H.metric_key, H.group_id):
        g = rows[rows.group_id == gid]
        if not len(g):
            continue
        lib = g.ingest_lib.value_counts().index[0]
        g = g[g.ingest_lib == lib]
        kk = int(min(len(g), rng.choice(ks)))
        sel = g.row.values[np.sort(rng.choice(len(g), kk, replace=False))]
        mid = f'H_{int(gid)}'
        pick += [(mid, r) for r in sel]
        tr.append(dict(molecule_id=mid, smiles=g.normalized_smiles.iloc[0], key=k, lib=lib))
    pk = pd.DataFrame(pick, columns=['molecule_id', 'row'])
    df = read_rows(pk.row.values)
    t = pk.merge(df[COLS], left_on='row', right_index=True, how='left').rename(columns={'row': 'spectrum_id'})
    truth = pd.DataFrame(tr)
    assert (truth.key == [metric.metric_key(s) for s in truth.smiles]).mean() > 0.99
    allkeys['h'] = set(truth.key)
    save('h', t[['molecule_id', 'spectrum_id'] + COLS], truth, rep)
    rep['h']['libs'] = truth.lib.value_counts().head(8).to_dict()
    # pool から除く key (B5)
    vm = pd.read_parquet(V2META, columns=['key', 'src'])
    src = vm.groupby('key').src.apply(lambda s: set(s))
    drop = []
    for name, keys in allkeys.items():
        inpool = [k for k in keys if k in src.index]
        only_train = [k for k in inpool if src[k] == {1}]
        rep[name].update(n_key_in_v2pool=len(inpool), n_drop_train_only=len(only_train), n_keep_coconut=len(inpool) - len(only_train))
        drop += [(name, k) for k in only_train]
    pd.DataFrame(drop, columns=['panel', 'key']).to_parquet(os.path.join(OUT, 'drop_keys.parquet'))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'panels.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: {kk: v[kk] for kk in ('n_mol', 'n_key_in_v2pool', 'n_drop_train_only', 'n_keep_coconut')} for k, v in rep.items()}), flush=True)


if __name__ == '__main__':
    main()
