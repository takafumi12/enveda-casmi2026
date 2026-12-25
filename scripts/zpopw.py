"""知名度の重み直しの併記 (ZPOPW、評価プロトコル §4.0.4) の単体 CLI。EV1 の分子ごとの表から 腕 a − 腕 b の D_EV1 と D_EV1^w・層を並べる。

  .venv/bin/python scripts/zpopw.py <per_mol.parquet> <腕 a の列> <腕 b の列> [--extra-from evidence.json:鍵] [--json out.json]

per_mol.parquet: molecule_id (EV1 の 1,571 分子)・layer・腕の列 (RR)。cl が無ければ遠い帯の表の cl (判定の器と同じ roles_v1 の塊)
--extra-from: 重みなしの読み (pair_read の形 {C1: {se, s}, …, D_EV1x: {…}}) の evidence と鍵。s² − se² を τ として借りる。無ければ D の τ は 0.0011
重みは固定の表 (casmi.zpopw.SHA_W を確かめる)。判定・tie の線・LB へ進める門は替えない (併記)
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd  # noqa: E402
from casmi import zpopw as ZP  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('per_mol'); ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--extra-from'); ap.add_argument('--json')
    g = ap.parse_args(argv)
    X = pd.read_parquet(g.per_mol)
    X['molecule_id'] = X.molecule_id.astype(str)
    assert X.molecule_id.is_unique and len(X) == ZP.N_EV1, f'分子が {len(X)} (EV1 の 1,571 を渡す)'
    ex = None
    if g.extra_from:
        p, k = g.extra_from.rsplit(':', 1)
        ex = json.load(open(p))[k]
    R = ZP.contrast(X, g.a, g.b, extra_from=ex)
    print(ZP.summary_line(R))
    for c in ZP.LAY:
        x = R['cells'][c]
        print(f"  {c}: {x['raw']['pt']:+.4f} → {x['w']['pt']:+.4f} [{x['w']['lo_s']:+.4f}, {x['w']['hi_s']:+.4f}] (n {x['n']}・有効 {x['ess']:.0f})"
              f" / 水準 a {x['raw']['lvl_a']:.3f} → {x['w']['lvl_a']:.3f}・b {x['raw']['lvl_b']:.3f} → {x['w']['lvl_b']:.3f}")
    if g.json:
        json.dump(R, open(g.json, 'w'), ensure_ascii=False, indent=1, default=float)
    return R


if __name__ == '__main__':
    main()
