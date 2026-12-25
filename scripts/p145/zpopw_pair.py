"""PROP-145 §6.4 の材料: LB の対の手元の差 (off+守り − R-fz+守り、交差 10 本の平均、θ は腕ごとに 8 seed の OOF で選び直し = p145-s1 の主・lb_band.json と同じ)
を EV1 の分子ごとの表に書き出す。知名度の重み直し (ZPOPW、評価プロトコル §4.0.4) は main の器 scripts/zpopw.py にこの表を渡して読む。
出力: data/processed/p145/zpopw/ev1_pair.parquet (git 外、分子ごとの表)。列 = molecule_id・layer・off_g・fz_g (守りつき)・off_n・fz_n (守りなし)
usage: PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p145/zpopw_pair.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s1  # noqa: E402  (P136XR_VAR=R-fz で fit_xr を先に読む)
import numpy as np  # noqa: E402

FX, S2 = s1.FX, s1.S2
OFF = os.path.join(s1.OUT, 'off')
OUTD = os.path.join(s1.MAIN, 'processed/p145/zpopw')


def main():
    S2.set_partner(s1.G.E1W_R)
    thb, tho = s1.thetas(s1.ARMS['fz']), s1.thetas(OFF)
    S2.set_partner(s1.G.E1W_R)
    b, _, _ = s1.ev1_arr(s1.ARMS['fz'], {k: v['theta_value'] for k, v in thb.items()})
    o, _, _ = s1.ev1_arr(OFF, {k: v['theta_value'] for k, v in tho.items()})
    E, ke, mk = FX.frame()
    X = E[['molecule_id', 'layer']].reset_index(drop=True).copy()
    assert len(X) == 1571 and X.molecule_id.is_unique
    X['molecule_id'] = X.molecule_id.astype(str)
    X['off_g'], X['fz_g'], X['off_n'], X['fz_n'] = o['on'], b['on'], o['off'], b['off']
    d = X.off_g - X.fz_g
    assert np.isfinite(d).all() and (d.abs() > 1e-12).any(), '差が全部 0 か NaN'
    W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}
    D = sum(W[c] * d[X.layer == c].mean() for c in W)
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p145-smoke/lb_band.json')))['bands']['on']['main']['D3_tt_raw']
    assert abs(D - ref) < 1e-12, (D, ref)                                   # lb_band.json の材料と全桁一致
    os.makedirs(OUTD, exist_ok=True)
    p = os.path.join(OUTD, 'ev1_pair.parquet')
    X.to_parquet(p, index=False)
    print(json.dumps(dict(out=p, D3=D, ref=ref, moved=float((d.abs() > 1e-9).mean())), ensure_ascii=False))


if __name__ == '__main__':
    main()
