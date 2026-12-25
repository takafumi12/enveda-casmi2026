"""End-to-end inference on a test parquet -> submission.csv (used locally and on Kaggle).

python scripts/09_predict.py --test data/test.parquet --models work/fpnet_a.pt --ranker work/ranker_a.pkl --out work/submission.csv
"""
import os, sys, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES
from casmi.ranker import RankerBag
from casmi import fpnet, chem, structs


def build_train_fp_packed(workdir):
    if os.path.exists(f'{workdir}/train_fp_sel.npy'):
        return np.load(f'{workdir}/train_fp_sel.npy')
    bits = np.load(f'{workdir}/fp_bits.npy'); raw = np.load(f'{workdir}/train_fp_raw.npy')
    tfp = np.zeros((len(raw), (len(bits) + 7) // 8), np.uint8)
    for s in range(0, len(raw), 50000):
        tfp[s:s + 50000] = np.packbits(structs.unpack_bits(raw[s:s + 50000], bits), axis=1)
    np.save(f'{workdir}/train_fp_sel.npy', tfp)
    return tfp


def predict(test_path, out_path, workdir='work', models=(), ranker_path=None, labels=None, topn=25,
            max_mols=0, log_every=25, generate=False, xenc_path=None):
    t0 = time.time()
    L = Library(workdir); P = Pool(workdir)
    tfp = build_train_fp_packed(workdir)
    bank = fpnet.ModelBank(list(models)) if models else None
    xs = None
    if xenc_path:
        from casmi import xenc
        xs = xenc.XScorer(list(models)[0], xenc_path)
    E = Engine(L, P, tfp, EngineCfg(generate=generate), bank, xscorer=xs)
    rb = RankerBag.load(ranker_path) if ranker_path else None
    te = pd.read_parquet(test_path)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    mols = list(te.groupby('molecule_id', sort=False))
    if max_mols:
        mols = mols[:max_mols]
    rows = []; diag = []
    for gi, (mid, sub) in enumerate(mols):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        smis = []
        if len(nms):
            target = float(np.median(nms))
            spectra = []
            for r in sub.itertuples():
                ce = r.collision_energy_ev
                ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                    mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                    prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                    ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
            C, X, info = E.run(spectra, target)
            if len(C.pid):
                score = rb.predict(X, FEATURES) if rb is not None else X[:, 0]
                order = np.argsort(-score, kind='stable')
                seen = set()
                for i in order:
                    k = C.key[i]
                    if k in seen:
                        continue
                    seen.add(k); smis.append(C.smiles[i])
                    if len(smis) >= topn:
                        break
                diag.append(dict(molecule_id=mid, n_cand=len(C.pid), lib_max=info['lib_max'], top_sim=info['top_sim'],
                                 top_score=float(score[order[0]]), n_gen=info.get('n_gen', 0)))
        if not smis:
            smis = ['CCO']
        rows.append((mid, ';'.join(smis[:topn])))
        if (gi + 1) % log_every == 0 or gi == len(mols) - 1:
            print(f'  {gi+1}/{len(mols)} molecules {time.time()-t0:.0f}s', flush=True)
    sub = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    sub.to_csv(out_path, index=False)
    print('wrote', out_path, len(sub), f'{time.time()-t0:.0f}s')
    if labels is not None:
        lab = pd.read_csv(labels) if isinstance(labels, str) else labels
        k2 = dict(zip(lab.molecule_id, lab.key))
        rr = []
        for mid, s in rows:
            kk = [chem.score_key(x) for x in s.split(';')]
            t = k2.get(mid)
            r = 0.0
            for i, k in enumerate(kk):
                if k == t:
                    r = 1.0 / (i + 1); break
            rr.append(r)
        print(f'local MRR@25: {np.mean(rr):.4f} over {len(rr)} molecules')
    return sub, pd.DataFrame(diag)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='data/test.parquet'); ap.add_argument('--out', default='work/submission.csv')
    ap.add_argument('--models', nargs='*', default=[]); ap.add_argument('--ranker', default=None)
    ap.add_argument('--workdir', default='work'); ap.add_argument('--labels', default=None)
    ap.add_argument('--max_mols', type=int, default=0); ap.add_argument('--generate', action='store_true')
    ap.add_argument('--xenc', default=None)
    a = ap.parse_args()
    predict(a.test, a.out, a.workdir, a.models, a.ranker, a.labels, max_mols=a.max_mols, generate=a.generate, xenc_path=a.xenc)
