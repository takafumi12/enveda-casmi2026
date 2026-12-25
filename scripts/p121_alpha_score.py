"""PROP-121 段 1 (d) α_d′ の集計 (.venv、CPU)。p121_alpha_chain の再生 (A′ の集合と深い PC、data/processed/p121/replay) を p119_score の
式 (D3 中心 = 0.2·G_C1 + 0.3·G_C2a + 0.3·G_C2b、塊の paired bootstrap) で読み、p119 の α_d (a_out の集合、`p119-s1`) と分子ごとに並べる。
判定には使わない (N1 の参照と LB の帯の登録し直しの材料、rules.json の band.reregister)。
出力: experiments/evidence/p121-a0/alpha_prime.json (集計だけ)・data/processed/p121/a0/alpha_prime_per_mol.parquet (分子ごと、git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p121_alpha_score.py --tag final
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p114_spec as SP  # noqa: E402
import p114_map as MP  # noqa: E402
import p119_score as SC  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p121-a0')
SC.OUT = os.path.join(SP.PR, 'p121')
P119 = os.path.join(SP.PR, 'p119')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='final')
    a = ap.parse_args()
    M = MP.load_mol()
    R, metas = SC.load(a.tag)
    assert {'base', 'alpha_id', 'alpha_d'} <= set(R.arm), set(R.arm)
    piv = {}
    for col in ('rr', 'r_post', 'top1', 'kseq', 'n_pc', 'pc_top_changed', 'miss_c19', 'miss_gl2', 'miss_c12', 'n_v4'):
        P = R.pivot_table(index=['lane', 'molecule_id'], columns='arm', values=col, aggfunc='first')
        P.columns = [f'{col}_{c}' if col != 'rr' else c for c in P.columns]
        piv[col] = P
    X = pd.concat(piv.values(), axis=1).reset_index().merge(M, on=['lane', 'molecule_id'], how='left')
    assert X.layer.notna().all() and X.cl.notna().all(), 'member に無い分子'
    assert len(X) == 3034 or SC.LANES != SP.SPECS, len(X)
    # p119 の α_d (a_out の集合) を同じ分子に
    Q = pd.read_parquet(os.path.join(P119, f's1_per_mol_{a.tag}.parquet'), columns=['lane', 'molecule_id', 'base', 'alpha_d', 'top1_alpha_d', 'r_post_alpha_d'])
    Q = Q.rename(columns={'base': 'base_p119', 'alpha_d': 'alpha_d_p119', 'top1_alpha_d': 'top1_alpha_d_p119', 'r_post_alpha_d': 'r_post_alpha_d_p119'})
    X = X.merge(Q, on=['lane', 'molecule_id'], how='left')
    assert X.alpha_d_p119.notna().all(), 'p119 の α_d が欠ける分子'
    res = dict(tag=a.tag, n=int(len(X)), lanes=SC.LANES)
    res['base_vs_p119_base'] = dict(n_diff=int((X.base != X.base_p119).sum()))   # 両方とも v5 の submission と恒等の筈
    res['H1'] = {s: dict(identity=metas[s].get('identity'), check=metas[s].get('check'), add={k: v for k, v in metas[s]['info'].items() if k.startswith('add')})
                 for s in SC.LANES}
    res['contrast_alpha_d_prime'] = SC.contrast(X, 'alpha_d')          # α_d′ − v5
    res['contrast_vs_p119'] = SC.contrast(X, 'alpha_d', 'alpha_d_p119')  # α_d′ − α_d (A′ の集合の効き)
    res['moved_vs_p119'] = {c: dict(n=int(SC.cell_mask(X, c).sum()),
                                    rr_diff=int(((X.alpha_d != X.alpha_d_p119) & SC.cell_mask(X, c)).sum()),
                                    top1_diff=int(((X.top1_alpha_d != X.top1_alpha_d_p119) & SC.cell_mask(X, c)).sum())) for c in SC.CELLS}
    res['H6'] = dict(pc_empty={x: int((X[f'n_pc_{x}'] == 0).sum()) for x in ('base', 'alpha_d')},
                     v4_lt25={x: int((X[f'n_v4_{x}'] < 25).sum()) for x in ('base', 'alpha_d')},
                     miss={x: dict(c12=int(X[f'miss_c12_{x}'].sum()), c19=int(X[f'miss_c19_{x}'].sum()), gl2=int(X[f'miss_gl2_{x}'].sum())) for x in ('base', 'alpha_d')})
    keep = ['lane', 'molecule_id', 'panel', 'layer', 'cl', 'base', 'alpha_id', 'alpha_d', 'alpha_d_p119', 'r_post_base', 'r_post_alpha_d',
            'r_post_alpha_d_p119', 'top1_base', 'top1_alpha_d', 'top1_alpha_d_p119']
    os.makedirs(os.path.join(SC.OUT, 'a0'), exist_ok=True)
    X[keep].to_parquet(os.path.join(SC.OUT, 'a0', 'alpha_prime_per_mol.parquet'), index=False)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'alpha_prime.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    for nm in ('contrast_alpha_d_prime', 'contrast_vs_p119'):
        c = res[nm]
        print(f'[p121 alpha] {nm:24s} D3 {c["D3"]["d"]:+.4f} [{c["D3"]["lo"]:+.4f}, {c["D3"]["hi"]:+.4f}] | ' +
              ' '.join(f'{k} {c[k]["d"]:+.4f}±{c[k]["se"]:.4f}' for k in ('C1', 'C2a', 'C2b', 'C3', 'jnp_c1')), flush=True)
    print('[p121 alpha] moved vs p119', json.dumps(res['moved_vs_p119']), '| base vs p119 base', res['base_vs_p119_base'], flush=True)


if __name__ == '__main__':
    main()
