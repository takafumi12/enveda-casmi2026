"""PROP-036 A: de novo (FRIGID) の手元試験の集合を作り、b431 方式の分子式推定 (train の質量→式の頻度表、上位 3) の当たり率を測る。

集合:
  jalt_nowhere : J-alt の「どこにも無い」(pool にも PubChem 索引にも無い、truth_pc_v2 の cls=nowhere) 289 分子。query は t0 抽出
  jalt_pconly  : J-alt の「PubChem にだけある」328 分子 (参考)
  e180_400     : Enveda-180 の train・MSG 外 400 分子 (PROP-033 の外部 panel、timsTOF。PubChem にはあるが pool に無い)
spectrum は b431 と同じく分子の最初の 1 本を使う (全 spectrum も持つ)。
式の頻度表は b431 cell 22 の写し (0.001 Da の bin・±10 ppm・spectrum 行の頻度順)。ただし **J の構造 group の行を除いて作る**
(J-alt は train に入っているので、除かないと自分の式を引く)。本番 (test は train に無い構造) と同じ条件。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p036_sets.py
"""
import json, os, sys
from collections import Counter
import numpy as np, pandas as pd, pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key, rdkit_version_ok
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

OUT = os.path.join(ROOT, 'data/processed/p036/sets')
EVD = os.path.join(ROOT, 'experiments/evidence/p036-sets')


def adduct_table():  # b431 cell 13 の写し
    M = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196,
         "Na": 22.9897692809, "K": 38.96370668, "Cl": 34.96885268, "Br": 78.9183371}
    E = 0.00054857990
    proton = M["H"] - E
    h2o = 2 * M["H"] + M["O"]
    nh4 = M["N"] + 4 * M["H"]
    formate = M["C"] + 2 * M["H"] + 2 * M["O"]
    acetate = 2 * M["C"] + 4 * M["H"] + 2 * M["O"]
    return {
        "[M+H]+": (1, 1, proton), "[M+NH4]+": (1, 1, nh4 - E), "[M+Na]+": (1, 1, M["Na"] - E),
        "[M+K]+": (1, 1, M["K"] - E), "[M-H2O+H]+": (1, 1, proton - h2o), "[M]+": (1, 1, -E),
        "[M-H]-": (1, 1, -proton), "[M-H2O-H]-": (1, 1, -proton - h2o),
        "[M+CH2O2-H]-": (1, 1, formate - proton), "[M+C2H4O2-H]-": (1, 1, acetate - proton),
        "[M+Cl]-": (1, 1, M["Cl"] + E), "[M+Br]-": (1, 1, M["Br"] + E), "[M]-": (1, 1, E),
        "[2M+H]+": (2, 1, proton), "[2M+Na]+": (2, 1, M["Na"] - E), "[2M-H]-": (2, 1, -proton),
        "[2M+CH2O2-H]-": (2, 1, formate - proton),
    }


ADDUCTS = adduct_table()


def build_prior(exclude_rows):
    m = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'),
                        columns=['row', 'molecular_formula', 'precursor_mz', 'adduct'])
    n0 = len(m)
    m = m[~m.row.isin(exclude_rows)]
    prior, n = {}, 0
    for f, mz, a in zip(m.molecular_formula.astype(str), m.precursor_mz.values, m.adduct.astype(str)):
        sp = ADDUCTS.get(a)
        if not f or f == 'nan' or sp is None or not np.isfinite(mz):
            continue
        n2, z2, d2 = sp
        nm = (float(mz) * z2 - d2) / n2
        if not (50.0 < nm < 2000.0):
            continue
        prior.setdefault(int(round(nm * 1000.0)), Counter())[f] += 1
        n += 1
    bins = np.array(sorted(prior), dtype=np.int64)
    print(f'[prior] train 行 {n0:,} → 除外後 {len(m):,} → 使用 {n:,} 行、bin {len(bins):,}')
    return prior, bins, dict(rows_total=n0, rows_after_exclude=len(m), rows_used=n, bins=len(bins))


def top_formulas(prior, bins, mz, add, k=3, ppm=10.0):  # b431 cell 22 の写し (k を大きくとって recall@k も見る)
    sp = ADDUCTS.get(str(add))
    if sp is None or not np.isfinite(mz):
        return []
    n2, z2, d2 = sp
    nm = (float(mz) * z2 - d2) / n2
    tol = abs(nm) * ppm * 1e-6
    i0 = np.searchsorted(bins, int((nm - tol) * 1000))
    i1 = np.searchsorted(bins, int((nm + tol) * 1000), side='right')
    c = []
    for b in bins[i0:i1]:
        for f, cnt in prior.get(int(b), {}).items():
            c.append((cnt, f))
    c.sort(reverse=True)
    return [f for _, f in c[:k]]


def formula_of(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else None


def jalt_rows(cls):
    t = pd.read_parquet(os.path.join(ROOT, 'data/processed/p010/truth_pc_v2/truth_pc.parquet'))
    t = t[(t.set == 'J-alt') & (t.cls == cls)]
    qs = pd.read_parquet(os.path.join(ROOT, 'data/processed/p002/query_spectra.parquet'))
    qs = qs[qs.qid.isin(set(t.qid))]
    rows = sorted(set(qs.row))
    sub = read_train_rows(rows)
    sp = qs.merge(sub, on='row', how='left')
    assert sp.ms2_mzs.notna().all()
    out = []
    for r in t.itertuples():
        s = sp[sp.qid == r.qid]
        assert len(s) > 0, r.qid
        out.append(dict(molecule_id=r.qid, truth_smiles=r.truth_smiles, n_spectra=len(s),
                        spectra=[dict(row=int(x.row), mzs=np.asarray(x.ms2_mzs, float).tolist(),
                                      ints=np.asarray(x.ms2_normalized_intensities, float).tolist(),
                                      adduct=x.adduct, precursor_mz=float(x.precursor_mz),
                                      instrument=x.instrument_type) for x in s.itertuples()]))
    return out


def read_train_rows(rows):
    """train.parquet の行番号 (= train_meta.row) の行だけを row group 単位で読む。"""
    pf = pq.ParquetFile(os.path.join(ROOT, 'data/raw/train.parquet'))
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'precursor_mz', 'instrument_type']
    rows = np.asarray(rows, np.int64)
    parts, start = [], 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        sel = rows[(rows >= start) & (rows < start + n)]
        if len(sel):
            t = pf.read_row_group(g, columns=cols).to_pandas().iloc[sel - start].copy()
            t['row'] = sel
            parts.append(t)
        start += n
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(rows)
    return out


def e180_rows(panel='e180_400'):
    d = os.path.join(ROOT, 'data/processed/p033/panels', panel)
    te = pd.read_parquet(os.path.join(d, 'test.parquet'))
    tr = pd.read_parquet(os.path.join(d, 'truth.parquet'))
    out = []
    for r in tr.itertuples():
        s = te[te.molecule_id == r.molecule_id]   # test.parquet の行順 (b431 の setdefault と同じく最初の 1 本)
        assert len(s) > 0, r.molecule_id
        out.append(dict(molecule_id=r.molecule_id, truth_smiles=r.smiles, n_spectra=len(s),
                        spectra=[dict(row=-1, mzs=np.asarray(x.ms2_mzs, float).tolist(),
                                      ints=np.asarray(x.ms2_normalized_intensities, float).tolist(),
                                      adduct=x.adduct, precursor_mz=float(x.precursor_mz),
                                      instrument=x.instrument_type) for x in s.itertuples()]))
    return out


def main():
    assert rdkit_version_ok()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVD, exist_ok=True)
    rows = pd.read_parquet(os.path.join(ROOT, 'data/processed/splits/split_v2/rows.parquet'), columns=['row', 'fold'])
    j_rows = set(rows.row[rows.fold == 'J'])
    prior, bins, pmeta = build_prior(j_rows)
    summ = dict(prior=pmeta, prior_rule='b431 cell 22 (0.001 Da bin, ±10 ppm, spectrum 行の頻度順)、J の group の行を除外',
                sets={})
    for name, items in [('jalt_nowhere', jalt_rows('nowhere')), ('jalt_pconly', jalt_rows('pubchem_only')),
                        ('e180_400', e180_rows())]:
        recs = []
        for it in items:
            s0 = it['spectra'][0]
            tf = formula_of(it['truth_smiles'])
            forms10 = top_formulas(prior, bins, s0['precursor_mz'], s0['adduct'], k=10)
            key = metric_key(it['truth_smiles'])
            assert key, it['molecule_id']
            recs.append(dict(molecule_id=it['molecule_id'], truth_smiles=it['truth_smiles'], truth_key=key,
                             truth_formula=tf, n_spectra=it['n_spectra'], adduct=s0['adduct'],
                             precursor_mz=s0['precursor_mz'], instrument=s0['instrument'],
                             mzs=s0['mzs'], ints=s0['ints'], forms=forms10[:3], forms10=forms10,
                             form_rank=(forms10.index(tf) + 1) if tf in forms10 else 0,
                             spectra_json=json.dumps(it['spectra'])))
        df = pd.DataFrame(recs)
        df.to_parquet(os.path.join(OUT, f'{name}.parquet'))
        fr = df.form_rank.values
        s = dict(n_mol=len(df), n_no_formula=int((df.forms.map(len) == 0).sum()),
                 formula_recall_at1=float(np.mean((fr >= 1) & (fr <= 1))),
                 formula_recall_at3=float(np.mean((fr >= 1) & (fr <= 3))),
                 formula_recall_at10=float(np.mean(fr >= 1)),
                 adduct=df.adduct.value_counts().to_dict(), instrument=df.instrument.value_counts().to_dict())
        summ['sets'][name] = s
        print(name, json.dumps(s, ensure_ascii=False))
    json.dump(summ, open(os.path.join(EVD, 'sets_summary.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
