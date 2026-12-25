"""PROP-103 段 2 腕 P1: p103_s2_p1cls.py の類 other (窓の key 集合・代表 SMILES が同じなのに ranker の点が違う分子) で、
同じ key の行の M のどの列が違うかを数える (.venv、CPU、診断)。

出力: experiments/evidence/p103-s2/p1cls_cols.json (panel ごとに列ごとの「違う key の行の数」と「その列が違う分子の数」、最大差)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_p1cls_cols.py
"""
import json, os, sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p102_s3 as S3  # noqa: E402
import p103_s2_p1lists as PL  # noqa: E402

F = S3.F
RANKU = {'mass_ppm_rank': 'mass_ppm', 'sf_rank': 'sf_int', 'lib_max_rank': 'lib_max', 'fr_rank': 'fr_int', 'ap_rank': 'ap'}


def main():
    cls = json.load(open(os.path.join(PL.EV, 'p1cls.json')))
    out = {}
    for panel in S3.PANELS:
        recb, cols = F._eval(os.path.join(PL.BASE_SRC, panel))
        recp, _ = F._eval(os.path.join(PL.SRC, panel))
        cn = F._cols_own(cols)
        rows_c, mols_c, mx = Counter(), Counter(), Counter()
        n_other, n_rows = 0, 0
        pos = {c: i for i, c in enumerate(cn)}
        tie = {r: dict(groups=0, viol=0) for r in RANKU}
        for m in recb:
            rb, rp = recb[m], recp[m]
            ib = {k: i for i, k in enumerate(rb['key'])}
            ip = {k: i for i, k in enumerate(rp['key'])}
            if set(ib) != set(ip) or any(rb['smiles'][ib[k]] != rp['smiles'][ip[k]] for k in ib):
                continue
            ks = list(ib)
            Mb = rb['M'][[ib[k] for k in ks]]; Mp = rp['M'][[ip[k] for k in ks]]
            dif = ~np.isclose(Mb, Mp, rtol=1e-6, atol=1e-9, equal_nan=True)
            if not dif.any():
                continue
            n_other += 1; n_rows += int(dif.any(1).sum())
            # 同点の検査: rank の列は「元の量が同じ行の組の中で値を入れ替えただけ」か (_rank_norm は stable argsort = 同点を行の順で割る)
            for rc, uc in RANKU.items():
                jr, ju = pos[rc], pos[uc]
                if not dif[:, jr].any():
                    continue
                ub = np.round(Mb[:, ju].astype(np.float64), 5)
                assert np.allclose(Mb[:, ju], Mp[:, ju], rtol=1e-5, atol=1e-6), (panel, m, uc)
                for u in np.unique(ub[dif[:, jr]]):
                    g = np.where(ub == u)[0]
                    tie[rc]['groups'] += 1
                    tie[rc]['viol'] += int(len(g) < 2 or sorted(Mb[g, jr]) != sorted(Mp[g, jr]))
            for j in np.where(dif.any(0))[0]:
                rows_c[cn[j]] += int(dif[:, j].sum()); mols_c[cn[j]] += 1
                mx[cn[j]] = max(mx[cn[j]], float(np.nanmax(np.abs(Mb[:, j] - Mp[:, j]))))
        out[panel] = dict(n_mol_same_set_smiles_but_M_diff=n_other, n_rows=n_rows, tie_check=tie,
                          cols={c: dict(rows=rows_c[c], mols=mols_c[c], maxabs=round(mx[c], 6)) for c, _ in mols_c.most_common()})
        print('[cols]', panel, n_other, n_rows, tie, [(c, mols_c[c], rows_c[c]) for c, _ in mols_c.most_common(25)], flush=True)
    json.dump(out, open(os.path.join(PL.EV, 'p1cls_cols.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
