"""PROP-123 段 0c (v5_J−、論点 5、.venv・CPU): v5 の NB (casmi26-p103s_p112_9c) を J-c1np・J-c1x で全セル走らせるための comp を作る。

comp = NB が読む入力の dir (test.parquet・train.parquet・sample_submission.csv) + truth.parquet (採点用、NB は読まない)。p093_diag の jnp_c1 と同じ型:
  test    = 問いの spectrum (raw train の行、spectrum_id = raw train の行番号の文字列)。列は p093_diag.TEST_COLS
  train   = raw train から J 系 panel の group の全構造の行 (p122/jc1/jmask.npz の jrows = p116_r0.j_keys と同じ定義) を隠し、
            戻す参照の行だけ戻す。J-c1np = p122/jc1/readd.parquet (jc1_reference の in_cap10)、J-c1x = p123/jc1x/draws.pkl の keep (keep 0 本の問いは外す)
  truth   = p096/panels/{j_np,j_alt}/truth.parquet (key は casmi.metric.metric_key で全行を検算)
pool (casmi26-v2-pool) は Kaggle Dataset の資産で NB が sha256 を assert する → comp 側からは外せない (論点 5 の要確認の答え)。
  e1_J− の行 (p100_rows --jc1) は train だけの J の行を pool から外すが、NB の run では残る (= v5_J− の候補に他の J の構造が decoy として残りうる)。
  戻す行も問いごとでなく comp 全体で共有 (e1_J− は問いごとに自分の構造の行だけ戻す)。どちらも直さず、最終 25 本の中の数を p123_v5j_score で記録する
--smoke N: J-c1x の先頭 N 問いだけの comp (train.parquet は本番の comp へのシンボリックリンク) を comp/j_c1x_smoke に
出力: data/processed/p123/v5j/comp/<lane>/ (git 外)・experiments/evidence/p123-s0/v5j_comp.json
usage: CASMI_MEM_GB=128 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p123_v5j_comp.py [--smoke 10]
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import metric_key  # noqa: E402

DATA = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(DATA, 'processed')
OUT = os.path.join(PR, 'p123/v5j/comp')
EV = os.path.join(ROOT, 'experiments/evidence/p123-s0')
TEST_COLS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]   # p093_diag と同じ


def log(*a):
    print('[p123 v5j comp]', *a, flush=True)


def lanes():
    """lane → (問いの表 molecule_id・spectrum_id, truth, 戻す行 {mid: rows})"""
    out = {}
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id', 'spectrum_id'])
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/truth.parquet'))
    rd = pd.read_parquet(os.path.join(PR, 'p122/jc1/readd.parquet'))
    Q = pd.read_parquet(os.path.join(PR, 'p122/jc1/queries.parquet'), columns=['molecule_id'])
    mids = set(Q.molecule_id.astype(str))
    assert len(mids) == 250, len(mids)
    out['j_c1np'] = (te, tr, {str(m): g.row.values.astype(np.int64) for m, g in rd.groupby('molecule_id')}, mids)
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'), columns=['molecule_id', 'spectrum_id'])
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/truth.parquet'))
    dr = pickle.load(open(os.path.join(PR, 'p123/jc1x/draws.pkl'), 'rb'))
    keep = {str(m): np.asarray(v['keep'], np.int64) for m, v in dr.items() if len(v['keep']) > 0}
    assert len(keep) == 502, len(keep)
    out['j_c1x'] = (te, tr, keep, set(keep))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', type=int, default=0)
    a = ap.parse_args()
    if a.smoke:
        src = os.path.join(OUT, 'j_c1x')
        assert os.path.exists(os.path.join(src, 'train.parquet')), '先に本番の comp を作る'
        d = os.path.join(OUT, 'j_c1x_smoke'); os.makedirs(d, exist_ok=True)
        te = pd.read_parquet(os.path.join(src, 'test.parquet'))
        mids = sorted(te.molecule_id.unique())[:a.smoke]
        te[te.molecule_id.isin(mids)].to_parquet(os.path.join(d, 'test.parquet'), index=False)
        tr = pd.read_parquet(os.path.join(src, 'truth.parquet'))
        tr[tr.molecule_id.isin(mids)].to_parquet(os.path.join(d, 'truth.parquet'), index=False)
        pd.DataFrame({'molecule_id': mids, 'smiles': ';'.join(['CCO'] * 25)}).to_csv(os.path.join(d, 'sample_submission.csv'), index=False)
        if not os.path.islink(os.path.join(d, 'train.parquet')):
            os.symlink(os.path.join(src, 'train.parquet'), os.path.join(d, 'train.parquet'))
        log('smoke', d, len(mids), '問い')
        return
    z = np.load(os.path.join(PR, 'p122/jc1/jmask.npz'))
    jrows = z['jrows']
    t = pq.read_table(os.path.join(DATA, 'raw/train.parquet'))
    n = t.num_rows
    log('raw train', n, '行、J の行', len(jrows))
    rep = {}
    for ln, (te, tr, readd, mids) in lanes().items():
        te = te.copy(); te['molecule_id'] = te.molecule_id.astype(str)
        te = te[te.molecule_id.isin(mids)].sort_values(['molecule_id', 'spectrum_id'])
        assert te.molecule_id.nunique() == len(mids), (ln, te.molecule_id.nunique(), len(mids))
        qrows = te.spectrum_id.values.astype(np.int64)
        assert np.isin(qrows, jrows).all(), (ln, '問いの spectrum が J の隠しに無い')
        rr = np.unique(np.concatenate([readd.get(m, np.zeros(0, np.int64)) for m in sorted(mids)]))
        assert not np.isin(rr, qrows).any(), (ln, '戻す行に問いの spectrum')
        keep = np.ones(n, bool); keep[jrows] = False; keep[rr] = True
        d = os.path.join(OUT, ln); os.makedirs(d, exist_ok=True)
        q = t.take(pa.array(qrows)).to_pandas()
        q.insert(0, 'molecule_id', te.molecule_id.values)
        q.insert(1, 'spectrum_id', qrows.astype(str))
        for c in TEST_COLS:
            if c not in q.columns:
                q[c] = None
        q[TEST_COLS].to_parquet(os.path.join(d, 'test.parquet'), index=False)
        pd.DataFrame({'molecule_id': sorted(mids), 'smiles': ';'.join(['CCO'] * 25)}).to_csv(os.path.join(d, 'sample_submission.csv'), index=False)
        tr = tr.copy(); tr['molecule_id'] = tr.molecule_id.astype(str)
        tr = tr[tr.molecule_id.isin(mids)][['molecule_id', 'key', 'smiles']].sort_values('molecule_id').reset_index(drop=True)
        assert len(tr) == len(mids)
        mk = [metric_key(s) for s in tr.smiles]
        n_bad = int(sum(k != x for k, x in zip(mk, tr.key)))
        assert n_bad == 0, (ln, 'truth の key が casmi.metric と違う', n_bad)
        tr.to_parquet(os.path.join(d, 'truth.parquet'), index=False)
        pq.write_table(t.filter(pa.array(keep)), os.path.join(d, 'train.parquet'))
        lib = np.array(t.column('ingest_lib').take(pa.array(qrows)).to_pylist(), dtype=object)
        rep[ln] = dict(n_q=len(mids), n_spec=int(len(qrows)), n_train=int(keep.sum()), n_hidden=int(len(jrows)), n_readd=int(len(rr)),
                       query_lib=pd.Series(lib).value_counts().to_dict(),
                       instrument=pd.Series(q.instrument_type.astype(str)).value_counts().to_dict(),
                       adduct=pd.Series(q.adduct.astype(str)).value_counts().head(8).to_dict())
        log(ln, json.dumps(rep[ln], ensure_ascii=False))
    rep['pool_note'] = ('pool (casmi26-v2-pool) は資産の sha256 を NB が assert するので comp 側から外せない。e1_J− の行は train だけの J の行を pool から'
                        '外すが、NB の run では残る。戻す行は comp 全体で共有 (e1_J− は問いごと)。最終 25 本の中の数を p123_v5j_score で記録')
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'v5j_comp.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    log('DONE')


if __name__ == '__main__':
    main()
