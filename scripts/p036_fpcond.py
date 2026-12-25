"""PROP-036 B3: MIST の代わりに自前 FPNet (F100、fold 0-4 で学習・J 外) の予測で FRIGID DLM を条件づけたら当たるか。

自前 FPNet の 6,930 bit のうち 1,460 bit は ECFP4-4096 (FRIGID の条件と同じ定義) → その bit だけ確率を置き、残りは 0。
分子の確率 = その分子の query spectrum ごとの sigmoid(logit) の平均 (F100 の J 用 logits = 2 seed 平均、p020)。
条件 (式はすべて正解の式、長さは --len fit):
  oracle      : 正解の ECFP4 全 bit (上限)
  oracle_mask : 正解の ECFP4 のうち FPNet が出す 1,460 bit だけ (bit が欠ける損)
  fpnet@t     : FPNet の確率 ≥ t の bit (t = --thr、複数可)
usage: CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HUB_CACHE=$PWD/data/external/frigid/hf_cache \
         scripts/run_limited.sh --cores 4 .venv_frigid/bin/python scripts/p036_fpcond.py --set <jalt set> --n 40 --thr 0.2,0.4 --out <json>
"""
import argparse, json, os, random, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p036_denovo import FR, set_len  # noqa: E402

F100 = os.path.join(ROOT, 'data/processed/p020/f100')
BITS = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p017/fp_bits.npy')


def fpnet_probs(qids):
    qs = pd.read_parquet(os.path.join(F100, 'query_spectra.parquet'))
    lg = np.load(os.path.join(F100, 'logits_all_avg.npy'), mmap_mode='r')
    assert len(qs) == lg.shape[0]
    bits = np.load(BITS)
    sel = np.where(bits < 4096)[0]
    out = {}
    for q in qids:
        idx = np.where(qs.qid.values == q)[0]
        assert len(idx), q
        p = 1 / (1 + np.exp(-np.asarray(lg[idx][:, sel], np.float32)))
        p = p.mean(0)
        assert np.isfinite(p).all() and p.max() > 0, q   # 全ゼロ・NaN は配線切れ
        v = np.zeros(4096, np.float32); v[bits[sel]] = p
        out[q] = v
    return out, bits[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--thr', default='0.2,0.4')
    ap.add_argument('--out', required=True)
    ap.add_argument('--attempts', type=int, default=16)
    ap.add_argument('--noise', default='', help='正解 FP の on-bit を割合 k だけ残し、同数の偽 bit を足す (k のリスト、例 0.9,0.8)。DLM が要る FP の精度を測る')
    ap.add_argument('--skip-fpnet', action='store_true')
    a = ap.parse_args()
    import torch
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    from dlm.sampler import Sampler
    from dlm.utils.benchmark_utils import generate_with_formula_filter
    df = pd.read_parquet(a.set).head(a.n)
    df = df[df.truth_formula.notna()]
    probs, cov = fpnet_probs(df.molecule_id.tolist())
    covm = np.zeros(4096, np.float32); covm[cov] = 1
    thrs = [float(x) for x in a.thr.split(',')]
    sampler = Sampler(os.path.join(FR, 'ckpt/DLM.ckpt')); sampler.model.eval()

    def tc(x, y):
        i = float((x * y).sum()); return i / max(1.0, float(x.sum() + y.sum() - i))
    rows = []
    for i, r in enumerate(df.itertuples()):
        tm = Chem.MolFromSmiles(r.truth_smiles)
        tarr = np.zeros(4096, np.float32); DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=4096), tarr)
        tik = Chem.MolToInchiKey(tm).split('-')[0]
        conds = {'oracle': tarr, 'oracle_mask': tarr * covm}
        rng = np.random.default_rng(1000 + i)
        for k in [float(x) for x in a.noise.split(',') if x]:
            on = np.where(tarr > 0)[0]; off = np.where(tarr == 0)[0]
            keep = rng.choice(on, int(round(k * len(on))), replace=False); add = rng.choice(off, len(on) - len(keep), replace=False)
            c = np.zeros(4096, np.float32); c[keep] = 1; c[add] = 1
            conds[f'noise{k}'] = c
        for t in ([] if a.skip_fpnet else thrs):
            conds[f'fpnet@{t}'] = (probs[r.molecule_id] >= t).astype(np.float32)
        row = dict(molecule_id=r.molecule_id, formula=r.truth_formula, true_on=int(tarr.sum()), frac_true_on_covered=float((tarr * covm).sum() / max(1, tarr.sum())))
        for name, c in conds.items():
            torch.manual_seed(i); np.random.seed(i); random.seed(i)
            set_len(sampler, r.truth_formula, 'fit')
            o = generate_with_formula_filter(sampler=sampler, fingerprint_array=c, target_formula=r.truth_formula, target_smiles=None,
                                             n_required=10, max_attempts=a.attempts, batch_size=16, softmax_temp=1.0, randomness=0.5)
            iks = []
            for s in o[0]:
                m = Chem.MolFromSmiles(s)
                iks.append(Chem.MolToInchiKey(m).split('-')[0] if m else None)
            row[f'{name}_rank'] = (iks.index(tik) + 1) if tik in iks else 0
            row[f'{name}_tc'] = tc(c, tarr)
            row[f'{name}_on'] = int(c.sum())
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    d = pd.DataFrame(rows)
    d.to_parquet(a.out.replace('.json', '.parquet'))
    names = [c[:-5] for c in d.columns if c.endswith('_rank')]
    out = dict(set=a.set, n=len(d), attempts=a.attempts, len='fit', frac_true_on_covered=float(d.frac_true_on_covered.mean()),
               **{f'{n}_hit1': float((d[f'{n}_rank'] == 1).mean()) for n in names},
               **{f'{n}_hit10': float((d[f'{n}_rank'] > 0).mean()) for n in names},
               **{f'{n}_tc': float(d[f'{n}_tc'].mean()) for n in names})
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
