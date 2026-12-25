"""遠い帯の併記の単体 CLI (PROP-138、評価プロトコル §4.0.3)。EV1 の分子ごとの表から 腕 a − 腕 b の D_far・C2 の層ごとの帯・5 帯を出す。

  .venv/bin/python scripts/farband.py <per_mol.parquet> <腕 a の列> <腕 b の列> [--verdict tie|positive|rejected] [--json out.json] [--right]

per_mol.parquet: molecule_id (EV1 の E_… / J_…)・layer・腕の列 (seed 平均の RR)。cl が無ければ近さの表の cl (判定の器と同じ roles_v1 の塊)
--seeds-a / --seeds-b: seed ごとの列 (カンマ区切り) を渡すと τ を seed から取る。無ければ τ は既定 (D_EV1 0.0011・D_far は遠い帯の床)
--verdict: 主の量の verdict (判定の器の値) を渡す。無ければ D_EV1 をここで tie の線 0.0022 で読む
主の量・tie の線・LB へ進める門は替えない (記述と第 2 段の材料)
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi import farband as FB  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('per_mol'); ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--verdict', choices=['tie', 'positive', 'rejected'])
    ap.add_argument('--seeds-a'); ap.add_argument('--seeds-b')
    ap.add_argument('--cut', type=float, default=FB.CUT)
    ap.add_argument('--right', action='store_true', help='5 帯を右閉じで (next-moves §1.3 の数え直しと同じ)')
    ap.add_argument('--json')
    g = ap.parse_args(argv)
    X = pd.read_parquet(g.per_mol)
    X['molecule_id'] = X.molecule_id.astype(str)
    assert X.molecule_id.is_unique, '分子が重複'
    assert len(X) == FB.N_EV1, f'分子が {len(X)} (EV1 の 1,571 を渡す)'
    seeds = None
    if g.seeds_a or g.seeds_b:
        assert g.seeds_a and g.seeds_b, '--seeds-a と --seeds-b は両方'
        sa, sb = g.seeds_a.split(','), g.seeds_b.split(',')
        seeds = (X[sa].values.T, X[sb].values.T)
        for s, col in ((sa, g.a), (sb, g.b)):
            assert np.allclose(X[s].mean(1).values, X[col].values, atol=1e-12), f'{col} が seed の列の平均と違う'
    R = FB.band_contrast(X, g.a, g.b, cut=g.cut, d_ev1_verdict=g.verdict, seeds=seeds, bands_right=g.right)
    print(FB.summary_line(R))
    for c in ('C2a', 'C2b'):
        x = R['cells'][c]
        print(f"  {c}: 全 {x['all']['pt']:+.4f} (n {x['all']['n']}) / 遠い {x['far']['pt']:+.4f} [{x['far']['lo']:+.4f}, {x['far']['hi']:+.4f}] (n {x['far']['n']})"
              f" / 近い {x['near']['pt']:+.4f} (n {x['near']['n']})")
    print('  5 帯 (層|帯: n・腕 a・腕 b・差):')
    for k, v in R['bands5']['table'].items():
        print(f"    {k}: {v['n']}・{v['lvl_a']:.3f}・{v['lvl_b']:.3f}・{v['diff']:+.4f}")
    if g.json:
        json.dump(R, open(g.json, 'w'), ensure_ascii=False, indent=1, default=float)
    return R


if __name__ == '__main__':
    main()
