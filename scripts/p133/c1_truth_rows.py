"""PROP-133 考察レビュー 1 巡目 M3 (.venv、CPU 数分): 学習の C1 の正解の行の特徴 (nref・lib・fz・候補の数) を kind × ctx で、EV1 の正解の行と並べる。
h_c1 の配線の照らし: HOLDX の C1 の問いで、正解の行の nref (候補の library の参照の数、上限 10) = min(10, 戻す参照の本数 n_readd) か。
入力 (git 外): data/processed/p133/fit/{train.parquet,lanes_ymk.pkl}・p133/hx/panel/meta.parquet・p134/feat/ev1.parquet・p134/panels/ev1/meta.parquet
出力: experiments/evidence/p133-s2/c1_truth_rows.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p133/c1_truth_rows.py
"""
import json, os, pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EV = os.path.join(ROOT, 'experiments/evidence/p133-s2')
Q = [0.25, 0.5, 0.75]


def qs(s):
    return [round(float(x), 3) for x in s.quantile(Q)]


def desc(t, rows_all):
    """t = 問いごとの正解の行 (1 問い 1 行)、rows_all = その問いの全部の候補の行"""
    nc = rows_all.groupby('qid').size()
    return dict(n_q=int(len(t)), nref_q=qs(t.nref), nref_ge7=round(float((t.nref >= 7).mean()), 3), nref_eq10=round(float((t.nref >= 10).mean()), 3),
                lib_q=qs(t.lib), lib_le0=round(float((t.lib <= 0).mean()), 3), fz_q=qs(t.fz),
                fz_rank1=round(float((t.rank_fz <= 1).mean()), 3), n_cand_q50=float(nc.reindex(t.qid).median()))


def main():
    T = pd.read_parquet(os.path.join(PR, 'p133/fit/train.parquet'),
                        columns=['qid', 'molecule_id', 'kind', 'layer', 'ctx_q', 'y_mk', 'nref', 'lib', 'fz', 'rank_fz'])
    c1 = T[T.layer == 'C1']
    tr = c1[c1.y_mk].sort_values(['qid', 'lib'], ascending=[True, False])
    n_multi = int((tr.groupby('qid').size() > 1).sum())
    t = tr.drop_duplicates('qid')
    out = dict(prop='PROP-133', stage='考察レビュー 1 巡目 M3: 学習の C1 の正解の行の特徴と h_c1 の配線の照らし',
               note=('正解の行が 2 本ある問いは lib の大きい行を代表に (n_q_multi_truth)。rank_fz = 問いの中の fz の順位 (1 = 最上位)。'
                     'ctx_q: 0 = 正イオンだけ・1 = 負イオンだけ・2 = 両方 (H は -1 = 未定義)'),
               n_q_multi_truth=n_multi, by_kind={}, by_kind_ctx={})
    for k, g in t.groupby('kind'):
        out['by_kind'][k] = desc(g, c1[c1.kind == k])
        for c, h in g.groupby('ctx_q'):
            out['by_kind_ctx'][f'{k}|ctx{c}'] = desc(h, c1[(c1.kind == k) & (c1.ctx_q == c)])
    # h_c1 の配線: nref = min(10, n_readd)
    M = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet'), columns=['molecule_id', 'kind', 'readd_rows'])
    M['molecule_id'] = M.molecule_id.astype(str)
    M['n_readd'] = M.readd_rows.map(len)
    nr = t.assign(molecule_id=t.molecule_id.astype(str)).groupby('molecule_id').nref.max()
    out['nref_vs_readd'] = {}
    for k in ('c1q', 'c1s', 'e180c1'):
        m = M[M.kind == k].set_index('molecule_id')
        x = nr.reindex(m.index)
        ok = x.notna()
        exp = np.minimum(10, m.n_readd)
        ne = int(((x != exp) & ok).sum())
        out['nref_vs_readd'][k] = dict(n_mol=int(len(m)), n_with_truth_row=int(ok.sum()), n_readd_q=qs(m.n_readd),
                                       n_readd_ge10=round(float((m.n_readd >= 10).mean()), 3), n_ne_min10_readd=ne)
        assert ne == 0, (k, 'nref が min(10, n_readd) と違う問い', ne)
    out['wiring'] = '外れなし: HOLDX の C1 の全問い (c1q・c1s・e180c1) で正解の行の nref = min(10, 戻す参照の本数)'
    # EV1 の正解の行
    LY = pickle.load(open(os.path.join(PR, 'p133/fit/lanes_ymk.pkl'), 'rb'))
    F = pd.read_parquet(os.path.join(PR, 'p134/feat/ev1.parquet'), columns=['molecule_id', 'nref', 'lib', 'fz', 'rank_fz'])
    F['molecule_id'] = F.molecule_id.astype(str); F['y'] = LY['ev1']; F['qid'] = F.molecule_id
    E = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'), columns=['molecule_id', 'layer', 'source'])
    E['molecule_id'] = E.molecule_id.astype(str)
    F = F.merge(E, on='molecule_id', validate='m:1')
    ft = F[F.y].sort_values(['qid', 'lib'], ascending=[True, False]).drop_duplicates('qid')
    out['ev1'] = {f'{ly}|{s}': desc(g, F[(F.layer == ly) & (F.source == s)]) for (ly, s), g in ft.groupby(['layer', 'source'])}
    json.dump(out, open(os.path.join(EV, 'c1_truth_rows.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in {**out['by_kind'], **out['by_kind_ctx']}.items():
        print(k, v)
    print(out['nref_vs_readd'])
    for k, v in out['ev1'].items():
        print('EV1', k, v)


if __name__ == '__main__':
    main()
