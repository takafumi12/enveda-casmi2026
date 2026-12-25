"""PROP-099 (Kaggle の主プロセス): test の分子ごとの query の埋め込み (DreaMS ssl の precursor token → 自前 spec head、正イオンかつ
precursor <= 1000 の spectrum の平均、正規化) を npz に書く。手元の scripts/p099_g0.py --stage qz と同じ式 (bf16 の autocast)。
DreaMS の推論は p099_dreams.py (自前の書き直し、原典 pluskal-lab/DreaMS MIT、重み Zenodo 10997887 CC BY 4.0 / HF MIT、Bushuiev et al.)。"""
import os, sys
import numpy as np

ADDS = ['[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+K]+', '[2M+H]+', '[2M+Na]+', '[M]+', '[M-2H2O+H]+', '[M-H2O]+', '[M+2H]2+']


def meta_vec(adduct, ce):
    v = np.zeros(len(ADDS) + 2, np.float32)
    if adduct in ADDS:
        v[ADDS.index(adduct)] = 1.0
    c = np.asarray(ce, np.float64).ravel() if ce is not None else np.zeros(0)
    c = c[np.isfinite(c)] if len(c) else c
    if len(c):
        v[-2] = float(np.mean(c)) / 100.0
    else:
        v[-1] = 1.0
    return v


def compute_qz(test_parquet, ssl_sd, heads_pt, out_npz):
    """heads_pt: 1 つの path か path の list (平均の head、PROP-099 p099-ens-rule)。z は (分子, head, 512)"""
    heads_pt = [heads_pt] if isinstance(heads_pt, str) else list(heads_pt)
    import pandas as pd, torch, torch.nn as nn
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import p099_dreams as dm
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    class Head(nn.Module):
        def __init__(self, din, dh=1536, dout=512):
            super().__init__()
            self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, dh), nn.GELU(), nn.Dropout(0.1), nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, dout))

        def forward(self, x):
            return nn.functional.normalize(self.net(x), dim=-1)
    model = dm.DreaMS()
    sd = torch.load(ssl_sd, map_location='cpu')
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()
    HS = []
    for hp in heads_pt:
        ck = torch.load(hp, map_location=dev)
        hs = Head(1024 + len(ADDS) + 2).to(dev).eval(); hs.load_state_dict(ck['spec']); HS.append(hs)
    te = pd.read_parquet(test_parquet)
    arrs, mv, own, mids = [], [], [], []
    for m, g in te.groupby('molecule_id', sort=True):
        k0 = len(arrs)
        for r in g.itertuples():
            if r.ionization_mode != 'positive' or not (r.precursor_mz <= 1000):
                continue
            x = dm.preprocess(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if x is None:
                continue
            arrs.append(x); mv.append(meta_vec(r.adduct, r.collision_energy_ev)); own.append(len(mids))
        if len(arrs) > k0:
            mids.append(str(m))
    if not arrs:
        np.savez(out_npz, molecule_id=np.array([], dtype=str), z=np.zeros((0, len(HS), 512), np.float32))
        return 0, te.molecule_id.nunique()
    own = np.asarray(own)
    emb = dm.embed(model, np.stack(arrs), bs=256, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32, dev=dev)
    x = torch.cat([torch.from_numpy(emb).to(dev).float(), torch.from_numpy(np.stack(mv)).to(dev)], -1)
    Z = np.zeros((len(mids), len(HS), 512), np.float32)
    for k, hs in enumerate(HS):
        with torch.no_grad():
            zs = hs(x).cpu().numpy()
        for i in range(len(mids)):
            v = zs[own == i].mean(0); Z[i, k] = v / (np.linalg.norm(v) + 1e-12)
    assert np.isfinite(Z).all()
    np.savez(out_npz, molecule_id=np.array(mids), z=Z)
    del model, HS
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return len(mids), te.molecule_id.nunique()
