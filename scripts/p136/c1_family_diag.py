"""PROP-136 段 1 の記述: R_m の c1 で族の特徴の上乗せが 0 (evalfe m の c1 d −0.000、Ahmed +0.008) の理由を R_s と並べて見る。
(.venv_p136、cwd = tab_<arm> の根、FE_SIM・FE_CTX・FE_FEATS は呼ぶ側。記述で、止める線ではない)

正解を含む問いごとに、各列で正解が候補の何割に勝つか (中位の順位の割合、同点は半分) を出し、列の向きは全部の問いの平均で揃える
(平均 < 0.5 なら 1 − 割合)。regime (c1・c2・c3) ごとに、族ごとの列の平均と最大、正解が単独 1 位の割合を出す。
meta の lib_max・top_sim・c1_readd・c1_copy・n_cand の水準も regime ごとに並べる。
  python c1_family_diag.py <arm> <out.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "work/analysis/fe_v4"))
import ctxlib  # noqa: E402
from evalfe import load_family  # noqa: E402

FAMS = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]


def main(arm, out):
    only = set(open("work/analysis/fe_v4/v4b_only.txt").read().strip().split(","))
    meta = ctxlib.load_meta_all(); base = ctxlib.BaseRows()
    FD = {f: load_family(f) for f in FAMS}
    m = meta[meta.has_truth > 0].sort_values("ug").reset_index(drop=True)
    cols = [("base", i, n) for i, n in enumerate(base.features)]
    for f in FAMS:
        for j, n in enumerate(FD[f][1]):
            if f"{f}:{n}" in only:
                cols.append((f, j, n))
    P = np.full((len(m), len(cols)), np.nan, np.float32); T1 = np.zeros((len(m), len(cols)), bool)
    for qi, u in enumerate(m.ug.values):
        X, y = base.get(u)
        M = np.concatenate([X] + [FD[f][0][u] for f in FAMS], 1)
        off = {"base": 0}; o = X.shape[1]
        for f in FAMS:
            off[f] = o; o += FD[f][0][u].shape[1]
        idx = [off[f] + j for f, j, _ in cols]
        M = M[:, idx]
        t = int(np.flatnonzero(y > 0)[0]); n = len(y)
        if n < 2:
            continue
        v = M[t]; R = np.delete(M, t, 0)
        lt = (R < v).sum(0); eq = (R == v).sum(0)
        P[qi] = (lt + 0.5 * eq) / (n - 1)
        T1[qi] = (R < v).all(0)
    sgn = np.nanmean(P, 0) >= 0.5
    Po = np.where(sgn, P, 1 - P)
    res = dict(arm=arm, n_q=int(len(m)), regimes={})
    for rg in ["c1", "c2", "c3"]:
        s = (m.regime == rg).values
        if not s.any():
            continue
        d = dict(n=int(s.sum()))
        for c in ["lib_max", "top_sim", "n_cand", "c1_readd", "c1_copy"]:
            if c in m:
                x = m.loc[s, c].astype(float)
                d[c] = dict(med=float(x.median()), q10=float(x.quantile(0.1)), q90=float(x.quantile(0.9)))
        d["lib_max_ge095"] = float((m.loc[s, "lib_max"] >= 0.95).mean())
        fam = {}
        for f in ["base"] + FAMS:
            ci = [k for k, c in enumerate(cols) if c[0] == f]
            a = np.nanmean(Po[s][:, ci], 0)
            # 正解が単独 1 位 (向きが「大きいほど良い」の列だけで数える)
            t1 = [float(T1[s][:, k].mean()) for k in ci if sgn[k]]
            best = int(np.nanargmax(a))
            fam[f] = dict(n_cols=len(ci), auc_mean=float(np.nanmean(a)), auc_max=float(a[best]), best_col=cols[ci[best]][2],
                          top1_max=float(max(t1)) if t1 else None)
        d["fam"] = fam
        res["regimes"][rg] = d
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
