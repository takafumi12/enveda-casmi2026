"""PROP-033 S1: 部品解析の外部 panel を test.parquet と同じ列の comp dir に変換する。

  MB116   : MassBank の train・MSG 外・std adduct・ライセンス ok の構造 (PROP-028) のうち pool_v1 にあるもの。
            MassBank.json に peak が無いので、peak は open_msms (sergiomalv、MassBank 2026.03 の再配布、accession で突き合わせ) から取る
  E180-400: Enveda-180 の train・MSG 外・std adduct・ライセンス ok の構造から seed 33 で 400 (--e180-n で変える)。peak は mgf から
1 分子 = 1 構造 (metric key)、spectrum は id の昇順で最大 MAX_SPEC 本 (可視 test は平均 3・最大 9)。
出力: data/processed/p033/panels/<name>/{test.parquet, sample_submission.csv, train.parquet (raw へのリンク), truth.parquet}
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p033_panels.py [--e180-n 400]
"""
import argparse, gzip, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'data/processed/p033/panels')
MAX_SPEC = 8
SEED = 33
POS = {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M-H2O+H]+'}


def ce_list(v):
    try:
        xs = [float(x) for x in str(v).replace(';', ',').split(',') if x.strip() not in ('', 'nan', 'None')]
    except ValueError:
        xs = []
    return np.array(xs, dtype=np.float64)


def write(name, rows, truth):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    te = pd.DataFrame(rows)
    assert len(te) > 0 and te.molecule_id.nunique() == len(truth), (len(te), te.molecule_id.nunique(), len(truth))
    assert te.ms2_mzs.map(len).min() > 0, 'peak の無い spectrum がある'
    te.to_parquet(os.path.join(d, 'test.parquet'), index=False)
    mids = list(dict.fromkeys(te.molecule_id))
    pd.DataFrame({'molecule_id': mids, 'smiles': ';'.join(['CCO'] * 25)}).to_csv(os.path.join(d, 'sample_submission.csv'), index=False)
    truth.to_parquet(os.path.join(d, 'truth.parquet'), index=False)
    tr = os.path.join(d, 'train.parquet')
    if not os.path.islink(tr):
        os.symlink(os.path.join(ROOT, 'data/raw/train.parquet'), tr)
    s = dict(n_mol=len(mids), n_spec=len(te), spec_per_mol=te.groupby('molecule_id').size().describe().to_dict(),
             adduct=te.adduct.value_counts().to_dict(), instrument=te.instrument_type.value_counts().to_dict())
    json.dump(s, open(os.path.join(d, 'panel_summary.json'), 'w'), indent=1, default=float)
    print(name, json.dumps(s, default=float)[:400])


def build_mb():
    r = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p028-g0/massbank_records.parquet'))
    q = r[(~r.in_train) & (~r.in_msg) & r.std_adduct & r.lic_ok]
    pool = set(pd.read_parquet(os.path.join(ROOT, 'data/processed/candidate_db/pool_v1/pool.parquet'), columns=['key']).key)
    q = q[q.key.isin(pool)]
    assert q.key.nunique() == 116, q.key.nunique()          # PROP-028 pool_overlap.json の in_pool_v1
    o = pd.read_parquet(os.path.join(ROOT, 'data/external/open_msms/public_spectra.parquet'))
    o = o[o.source == 'massbank']
    j = q.merge(o, left_on='rec_id', right_on='accession', suffixes=('', '_o'))
    assert (j.key == j.canon_ik14).all(), 'MassBank と open_msms の key が合わない'
    j = j[j.ms2_mzs.map(len) > 0].sort_values(['key', 'rec_id'])
    j = j.groupby('key').head(MAX_SPEC)
    rows = []
    for x in j.itertuples():
        mz = np.asarray(x.ms2_mzs, np.float64); it = np.asarray(x.ms2_normalized_intensities, np.float64)
        ce = x.collision_energy_ev
        rows.append(dict(molecule_id=f'mb_{x.key}', spectrum_id=x.rec_id, ms2_mzs=mz, ms2_normalized_intensities=it / it.max(),
                         base_peak_intensity=1.0, adduct=x.adduct, ionization_mode='positive' if x.adduct in POS else 'negative',
                         instrument_type=str(x.instrument_type), precursor_mz=float(x.precursor_mz),
                         collision_energy_orig='' if pd.isna(ce) else f'{ce:g}', collision_energy_ev=np.array([] if pd.isna(ce) else [float(ce)]),
                         collision_energy_orig_units='eV'))
    truth = j.drop_duplicates('key')[['key', 'smiles']].assign(molecule_id=lambda d: 'mb_' + d.key)
    print('MB: 構造 116 のうち peak がある', len(truth))
    write('mb116', rows, truth.reset_index(drop=True))


def build_e180(n, rest=False):
    r = pd.read_parquet(os.path.join(ROOT, 'data/processed/p028/enveda180_records.parquet'))
    q = r[(~r.in_train) & (~r.in_msg) & r.std_adduct & r.lic_ok & r.key.notna()]
    keys = np.array(sorted(q.key.unique()))
    print('E180: 候補の構造', len(keys))
    rng = np.random.default_rng(SEED)
    pick = set(keys[rng.permutation(len(keys))[:n]]) if n < len(keys) else set(keys)
    if rest:                     # §2.4 の E180 を広げる規則: 400 の残り全部 (400 と同じ並びで抽出済みのものを除く)
        done = set(pd.read_parquet(os.path.join(OUT, f'e180_{n}', 'truth.parquet')).key)
        pick = set(keys) - done
        assert len(pick) == len(keys) - len(done), (len(pick), len(keys), len(done))
    q = q[q.key.isin(pick)].sort_values(['key', 'TITLE'])
    q = q.groupby('key').head(MAX_SPEC)
    want = dict(zip(q.TITLE, q.key))
    rows, cur, mz, it = [], None, [], []
    with gzip.open(os.path.join(ROOT, 'data/external/enveda180/enveda-180.mgf.gz'), 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('BEGIN IONS'):
                cur, mz, it = {}, [], []
            elif line.startswith('END IONS'):
                if cur is not None and cur.get('TITLE') in want and mz:
                    a = np.asarray(it, np.float64)
                    ad = cur.get('ADDUCT', '')
                    rows.append(dict(molecule_id=f'e180_{want[cur["TITLE"]]}', spectrum_id=cur['TITLE'], ms2_mzs=np.asarray(mz, np.float64),
                                     ms2_normalized_intensities=a / a.max(), base_peak_intensity=float(a.max()), adduct=ad,
                                     ionization_mode='positive' if 'Positive' in cur.get('IONMODE', '') else 'negative',
                                     instrument_type='timsTOF', precursor_mz=float(cur['PEPMASS'].split()[0]),
                                     collision_energy_orig=cur.get('COLLISION_ENERGIES', ''), collision_energy_ev=ce_list(cur.get('COLLISION_ENERGIES', '')),
                                     collision_energy_orig_units='eV'))
                cur = None
            elif cur is not None:
                if line[0].isdigit():
                    if cur.get('TITLE') in want:
                        p = line.split()
                        mz.append(float(p[0])); it.append(float(p[1]))
                elif '=' in line:
                    k, v = line.rstrip('\n').split('=', 1)
                    cur[k.upper()] = v
    got = {x['spectrum_id'] for x in rows}
    assert len(got) == len(want), (len(got), len(want))
    sm = q.drop_duplicates('key')[['key', 'smiles']].assign(molecule_id=lambda d: 'e180_' + d.key)
    write(f'e180_rest{len(pick)}' if rest else f'e180_{n}', rows, sm.reset_index(drop=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e180-n', type=int, default=400)
    ap.add_argument('--only', choices=['mb', 'e180'])
    ap.add_argument('--e180-rest', action='store_true', help='e180_<n> 以外の残り全部')
    a = ap.parse_args()
    if a.only in (None, 'mb'):
        build_mb()
    if a.only in (None, 'e180'):
        build_e180(a.e180_n, a.e180_rest)


if __name__ == '__main__':
    main()
