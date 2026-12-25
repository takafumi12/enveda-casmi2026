"""PROP-134 考察レビュー M3 の確かめ (記述、.venv、CPU、読むだけ): EV1.C1 の守りの得 (δ+守り − δ) を
写しでない参照の本数 (nref = roles_v1 の spectra で同じ group の excl = '' の行) で分け、源 (np-examples / 未使用の天然物) の差が
参照の本数の台が重なる帯で残るかを見る。OLS に log nref を足す。§1.2 (c) の比べ (δ@up1 の EV1.C1 の np-examples vs 旧 δ の jnp_c1・J-c1np) も並べる
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p134/close_nref.py → experiments/evidence/p134-close/c1_nref.json"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed') + '/'
OUTJ = os.path.join(ROOT, 'experiments/evidence/p134-close/c1_nref.json')
BANDS = [0, 10, 30, 100, 10 ** 6]
LAB = ['<=10', '11-30', '31-100', '>100']


def boot_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def main():
    p = pd.read_parquet(R + 'p134/fit/pred/ev1_guard_per_mol.parquet')
    m = pd.read_parquet(R + 'p134/panels/ev1/meta.parquet')
    s = pd.read_parquet(R + 'splits/roles_v1/structs.parquet', columns=['key', 'group_id', 'nlib'])
    sp = pd.read_parquet(R + 'splits/roles_v1/spectra.parquet', columns=['group_id', 'excl'])
    nref = sp[sp.excl == ''].groupby('group_id').size()
    c1 = p[p.layer == 'C1'].merge(m[['molecule_id', 'key', 'n_q']], on='molecule_id').merge(s, on='key', how='left')
    assert len(c1) == 491 and c1.group_id.notna().all()
    c1['nref'] = c1.group_id.map(nref).fillna(0).astype(int)
    assert (c1.nref >= 1).all(), '問いだけ外した C1 に写しでない参照が無い分子'
    c1['gain'] = c1.g8 - c1.d8
    c1['band'] = pd.cut(c1.nref, BANDS, labels=LAB).astype(str)
    out = dict(prop='PROP-134', what='M3: EV1.C1 の守りの得を参照の本数で分ける', nref_def="roles_v1 spectra の同じ group_id で excl == '' の行の数",
               by_source={}, by_source_band={}, ols={})
    for src, g in c1.groupby('source'):
        out['by_source'][src] = dict(n=int(len(g)), nref_median=float(g.nref.median()), nref_q10=float(g.nref.quantile(.1)),
                                     nref_q90=float(g.nref.quantile(.9)), share_nref_gt10=float((g.nref > 10).mean()),
                                     d8=float(g.d8.mean()), gain=float(g.gain.mean()))
    for (src, b), g in c1.groupby(['source', 'band']):
        out['by_source_band'][f'{src}|{b}'] = dict(n=int(len(g)), gain=float(g.gain.mean()), d8=float(g.d8.mean()))
    # 台が重なる帯 (nref <= 30) に絞った源の差
    ov = c1[c1.nref <= 30]
    a, b = ov.gain[ov.source == 'np_examples'].values, ov.gain[ov.source != 'np_examples'].values
    out['overlap_nref_le30'] = dict(n_np=int(len(a)), n_other=int(len(b)), gain_np=float(a.mean()) if len(a) else None,
                                    gain_other=float(b.mean()), diff=float(a.mean() - b.mean()) if len(a) else None,
                                    ci95=boot_diff(a, b) if len(a) >= 5 else None)
    X0 = np.c_[np.ones(len(c1)), (c1.source == 'np_examples').astype(float)]
    for name, X in [('src', X0), ('src+log nlib+log n_q', np.c_[X0, np.log(c1.nlib.clip(1)), np.log(c1.n_q)]),
                    ('src+log nlib+log n_q+log nref', np.c_[X0, np.log(c1.nlib.clip(1)), np.log(c1.n_q), np.log(c1.nref)])]:
        beta, *_ = np.linalg.lstsq(X, c1.gain.values, rcond=None)
        r = c1.gain.values - X @ beta
        cov = np.linalg.inv(X.T @ X) * (r @ r) / (len(r) - X.shape[1])
        out['ols'][name] = dict(coef=[float(x) for x in beta], se=[float(x) for x in np.sqrt(np.diag(cov))])
    # §1.2 (c): 旧 δ の jnp_c1 0.572・J-c1np 0.678 (p130-s1) と δ@up1 の EV1.C1 の np-examples
    out['sec12c'] = dict(ev1_c1_npex_delta_up1=out['by_source']['np_examples']['d8'], old_delta_jnp_c1=0.572, old_delta_j_c1np=0.678,
                         note='旧の 2 つは p130-s1 の値 (参照を 10 本に切る作り)、EV1.C1 は参照を切らない')
    json.dump(out, open(OUTJ, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
