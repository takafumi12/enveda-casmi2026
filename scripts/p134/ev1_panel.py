"""PROP-134 段 2 (a): EV1 (開発の評価の組、版 1) の問いの panel を roles_v1 から作る (CPU、学習しない)。

規則 (値を見る前に固定、§2・論点 5):
  - 対象 = roles_v1 の structs で role == 'dev' の 1,571 構造。層は structs.layer0 (段 0 で凍結)
  - C1 (holdout = query、source np_examples・dev_np_c1): 問い = spectra.q_unit == group_id の行 (段 0 の問いの単位)。
    17 本以上なら seed(gid) (roles.py と同じ crc32 の種) で 16 本を引き、行の順に並べる。
    隠す行 = copy_grp == group_id の行 (問いと R95 の写し、excl ∈ {query, copy})。同じ構造の写しでない別の測定は library に残す
  - C2 (holdout = struct): J-alt の 560 構造は p096/panels/j_alt の分子 (molecule_id・spectrum・正解は旧の J-alt のまま、GL/ICE の点を使い回せる)。
    dev_np_c2a・dev_np_c2b は H の規則 (p096_panels の H・roles.py の unit_h): その構造の行が最も多い library から、
    k を J-alt の k_target (1〜16) から seed(gid) で引き、その library の行から seed(gid) で k 本。行は split_v2 の除外・label_conflict・
    num_peaks 0 を除いた物 (roles.py と同じ)。隠す行 = その構造の全行 (excl == 'struct')
  - molecule_id: J-alt は旧の J_xxxxxx、他は E_<group_id>。正解の SMILES は J-alt = 旧の truth、他 = structs.smiles_orig
assert: 1,571 構造が全部 1 問い以上 / C1 の問いの行は全部 excl == 'query' / C2 の構造の行は全部 excl == 'struct' / C2 は in_msg_tv (MSG の train ∪ val) が偽 (J-alt の 23 は MSG の test の fold にだけ居る、§6.0 K2) /
  C2 の key は excl_keys に居る・C1 の key は居ない / 正解の key (casmi.metric) = structs.key / 問いの spectrum の peak 数 > 0
出力: data/processed/p134/panels/ev1/{test,truth,meta}.parquet (git 外。meta = molecule_id・group_id・key・source・holdout・layer・
  hide_rows (library から隠す行))、集計 experiments/evidence/p134-feat/ev1_panel.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/ev1_panel.py
"""
import hashlib, json, os, sys, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
SPLIT = os.path.join(PR, 'splits/split_v2'); RV = os.path.join(PR, 'splits/roles_v1')
OUT = os.path.join(PR, 'p134/panels/ev1'); EV = os.path.join(ROOT, 'experiments/evidence/p134-feat')
COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz', 'collision_energy_ev']
QCAP = 16


def seed(gid):   # roles.py の seed と同じ
    return np.random.default_rng(zlib.crc32(f'{gid}#p134'.encode()) & 0xffffffff)


def read_rows(rows):   # p096_panels.read_rows と同じ
    import p048_np as N
    df = N.read_train_rows(np.asarray(rows))
    meta = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'),
                           columns=['row', 'ionization_mode', 'instrument_type', 'collision_energy_ev', 'precursor_mz', 'adduct'])
    meta = meta[meta.row.isin(df.index)].set_index('row')
    for c in ('ionization_mode', 'instrument_type', 'collision_energy_ev', 'precursor_mz', 'adduct'):
        df[c] = meta.loc[df.index, c].values
    return df


def main():
    assert metric.rdkit_version_ok()
    S = pd.read_parquet(os.path.join(RV, 'structs.parquet'))
    D = S[S.role == 'dev'].copy()
    assert len(D) == 1571 and not D.group_id.duplicated().any(), len(D)
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'group_id', 'library', 'excl', 'q_unit', 'copy_grp'])
    EK = set(pd.read_parquet(os.path.join(RV, 'excl_keys.parquet')).key)
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    ks = pan[pan.panel == 'J-alt'].k_target.dropna().astype(int).clip(1, 16).values
    # roles.py と同じ行の絞り
    r = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id', 'ingest_lib', 'label_conflict'])
    ex = set(pd.read_parquet(os.path.join(SPLIT, 'excluded_rows.parquet'))['row'])
    nP = pd.read_parquet(os.path.join(PR, 'train_meta.parquet'), columns=['row', 'num_peaks'])
    r = r[~r.label_conflict.fillna(False).astype(bool) & ~r.row.isin(ex)].merge(nP, on='row')
    r = r[r.num_peaks > 0]
    byg = {g: d for g, d in r[r.group_id.isin(set(D.group_id))].groupby('group_id')}
    q_of = {int(g): d.row.values for g, d in sp[sp.q_unit.notna()].groupby('q_unit')}
    c_of = {int(g): d.row.values for g, d in sp[sp.copy_grp.notna() & sp.group_id.isin(set(D.group_id))].groupby('copy_grp')}
    srow = {int(g): d.row.values for g, d in sp[sp.group_id.isin(set(D.group_id))].groupby('group_id')}
    ja = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'))
    jat = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/truth.parquet'))
    jmid = dict(zip(pan[pan.panel == 'J-alt'].group_id.astype(int), pan[pan.panel == 'J-alt'].molecule_id.astype(str)))
    pick, meta, tr = [], [], []
    for x in D.itertuples():
        gid = int(x.group_id)
        if x.holdout == 'query':
            assert x.source in ('np_examples', 'dev_np_c1') and x.layer0 == 'C1', (gid, x.source, x.layer0)
            q = np.sort(q_of[gid])
            assert (sp.excl.values[q] == 'query').all(), gid
            if len(q) > QCAP:
                q = np.sort(seed(gid).choice(q, QCAP, replace=False))
            hide = np.sort(c_of[gid])
            assert set(q) <= set(hide) and set(sp.excl.values[hide]) <= {'query', 'copy'}, gid
            mid = f'E_{gid}'; smi = x.smiles_orig
        else:
            assert x.holdout == 'struct' and x.layer0 in ('C2a', 'C2b') and not bool(x.in_msg_tv), (gid, x.holdout, x.layer0, x.in_msg_tv)
            assert x.key in EK, gid
            hide = np.sort(srow[gid])
            assert (sp.excl.values[hide] == 'struct').all(), gid
            if x.source == 'j_alt':
                mid = jmid[gid]
                q = None; smi = None
            else:
                assert x.source in ('dev_np_c2a', 'dev_np_c2b'), x.source
                d = byg[gid]; lib = d.ingest_lib.value_counts().index[0]; d2 = d[d.ingest_lib == lib]
                rng = seed(gid); kk = int(min(len(d2), rng.choice(ks)))
                q = d2.row.values[np.sort(rng.choice(len(d2), kk, replace=False))]
                mid = f'E_{gid}'; smi = x.smiles_orig
        if x.holdout == 'query':
            assert x.key not in EK, gid
        if q is not None:
            pick += [(mid, int(v)) for v in q]
            tr.append(dict(molecule_id=mid, smiles=smi, key=x.key))
        meta.append(dict(molecule_id=mid, group_id=gid, key=x.key, source=x.source, holdout=x.holdout, layer=x.layer0,
                         n_q=int(len(q)) if q is not None else int((ja.molecule_id == mid).sum()),
                         hide_rows=[int(v) for v in hide]))
    pk = pd.DataFrame(pick, columns=['molecule_id', 'row'])
    df = read_rows(pk.row.values)
    t = pk.merge(df[COLS], left_on='row', right_index=True, how='left').rename(columns={'row': 'spectrum_id'})
    assert t.ms2_mzs.notna().all() and (t.ms2_mzs.map(len) > 0).all()
    M = pd.DataFrame(meta)
    jm = set(M.molecule_id[M.source == 'j_alt'])
    tj = ja[ja.molecule_id.astype(str).isin(jm)].copy()
    assert tj.molecule_id.nunique() == len(jm) == 560, (tj.molecule_id.nunique(), len(jm))
    test = pd.concat([t[['molecule_id', 'spectrum_id'] + COLS], tj[['molecule_id', 'spectrum_id'] + COLS]], ignore_index=True)
    test['spectrum_id'] = test.spectrum_id.astype('uint32')
    truth = pd.concat([pd.DataFrame(tr), jat[jat.molecule_id.astype(str).isin(jm)][['molecule_id', 'smiles', 'key']]], ignore_index=True)
    truth['molecule_id'] = truth.molecule_id.astype(str)
    # 正解の key の照合 (casmi.metric の key)
    k2 = [metric.metric_key(s) for s in truth.smiles]
    kk = dict(zip(M.molecule_id, M.key))
    bad = [(m, a, kk[m]) for m, a in zip(truth.molecule_id, k2) if a != kk[m]]
    assert not bad, bad[:5]
    assert truth.molecule_id.nunique() == len(M) == 1571 and set(test.molecule_id) == set(M.molecule_id)
    # J-alt の問いの行も構造の行 (隠す行) の内
    hid = dict(zip(M.molecule_id, M.hide_rows))
    for m, d in tj.groupby('molecule_id'):
        assert set(d.spectrum_id.astype(int)) <= set(hid[m]), m
    os.makedirs(OUT, exist_ok=True)
    test.to_parquet(os.path.join(OUT, 'test.parquet'), index=False)
    truth.to_parquet(os.path.join(OUT, 'truth.parquet'), index=False)
    M.to_parquet(os.path.join(OUT, 'meta.parquet'), index=False)
    sha = {f: hashlib.sha256(open(os.path.join(OUT, f), 'rb').read()).hexdigest()[:16] for f in ('test.parquet', 'truth.parquet', 'meta.parquet')}
    nq = test.groupby('molecule_id').size()
    rep = dict(n_mol=len(M), n_spec=len(test), sha=sha,
               cells=M.groupby(['layer', 'source']).size().reset_index().values.tolist(),
               spec_per_mol=dict(median=float(nq.median()), max=int(nq.max()), by_source={s: float(nq.reindex(M.molecule_id[M.source == s]).median()) for s in M.source.unique()}),
               frac_mh=float((test.adduct == '[M+H]+').mean()),
               hide_rows=dict(total=int(M.hide_rows.map(len).sum()), by_holdout={h: int(M.hide_rows[M.holdout == h].map(len).sum()) for h in ('query', 'struct')}),
               qcap=QCAP, n_capped=int(sum(1 for g in D.group_id[D.holdout == 'query'] if len(q_of[int(g)]) > QCAP)))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'ev1_panel.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p134 ev1]', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
