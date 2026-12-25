"""PROP-145 §8 の材料: 今の本番の土台 δ_R (C = NP_full@R) の上の off の腕 (p145-pop-arms の off、4 seed、θ は腕ごとに選び直し) の
EV1 の分子ごとの差を表に書き出す (知名度の重み直し ZPOPW は main の器 scripts/zpopw.py で読む)。arms.json の off の主と全桁で照合する。
出力: data/processed/p145/zpopw/ev1_pair_r.parquet (git 外)。列 = molecule_id・layer・off_g・base_g・off_n・base_n
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p145/zpopw_pair_r.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import pop as P  # noqa: E402  (P136XR_VAR=R)
import numpy as np  # noqa: E402

G0, FX, S2, G = P.G0, P.FX, P.S2, P.G
OUTD = os.path.join(G0.XR.MAIN, 'processed/p145/zpopw')


def main():
    S2.set_partner(G.E1W_R)
    TH = {a: {nm: FX.theta_of(P.oof_path(a, nm))['theta_value'] for nm in G0.arms()} for a in ('base4', 'off')}
    S2.set_partner(G.E1W_R)
    out = {}
    for a, src in (('base', 'base4'), ('off', 'off')):
        G0.TH.clear(); G0.TH.update(TH[src])
        out[a], _, _ = G0.ev1_arrays(P.pred_dir(a))
    E, ke, mk = FX.frame()
    X = E[['molecule_id', 'layer']].reset_index(drop=True).copy()
    assert len(X) == 1571 and X.molecule_id.is_unique
    X['molecule_id'] = X.molecule_id.astype(str)
    X['off_g'], X['base_g'], X['off_n'], X['base_n'] = out['off']['on'], out['base']['on'], out['off']['off'], out['base']['off']
    d = X.off_g - X.base_g
    assert np.isfinite(d).all() and (d.abs() > 1e-12).any()
    W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
    D = sum(W[c] * d[X.layer == c].mean() for c in W)
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p145-pop/arms.json')))['arms']['off']['read']['D_EV1x'][0]
    assert abs(D - ref) < 6e-6, (D, ref)                                    # arms.json の丸め 5 桁
    os.makedirs(OUTD, exist_ok=True)
    p = os.path.join(OUTD, 'ev1_pair_r.parquet')
    X.to_parquet(p, index=False)
    print(json.dumps(dict(out=p, D3=D, ref=ref, moved=float((d.abs() > 1e-9).mean())), ensure_ascii=False))


if __name__ == '__main__':
    main()
