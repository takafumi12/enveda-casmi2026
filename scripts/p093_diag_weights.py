"""PROP-093 §7 の機序の記録 (訓練分布の上): 正解と同じ構造の参照 (Tc = 1) の重みと、query ごとの重みの形を cosine と p093 (mixer + 写像 + g) で比べる。
出力 experiments/evidence/p093-diag/{tc1_weight.json, weight_shape.json}。usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_diag_weights.py (cwd = repo)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import p093_lib as X
import lightgbm as lgb
D = os.path.realpath("data") + "/processed/p093"
z = np.load(D + "/pairs_real_real.npz"); Xa, y, gid = z["X"], z["y"], z["gid"]
A = D + "/assets"
mF = lgb.Booster(model_file=A + "/mixer.txt"); qm = {k: np.asarray(v) for k, v in json.load(open(A + "/qmap.json")).items()}
gj = json.load(open(A + "/gate.json"))
sel = y >= 0.999
idx = np.flatnonzero(sel)
sc = mF.predict(Xa[idx]); w = X.qmap_apply(sc, qm); c = Xa[idx, 0]; e = Xa[idx, X.FEATS.index("e_q")]
g = X.gate(e, gj["lo"], gj["hi"]); s = (1 - g) * c + g * w
out = dict(n_pairs_tc1=int(len(idx)), n_groups=int(len(np.unique(gid[idx]))),
           c_median=float(np.median(c)), w_new_median=float(np.median(w)), s_median=float(np.median(s)),
           frac_s_lt_c=float((s < c - 1e-6).mean()), c3_median=float(np.median(c ** 3)), s3_median=float(np.median(s ** 3)),
           c_q90=float(np.quantile(c, 0.9)), w_q90=float(np.quantile(w, 0.9)), qmap_ys_top=[float(v) for v in qm["ys"][-5:]])
# 全体: 上位の cosine と写した重みの上端
out["ys_max"] = float(qm["ys"].max())
hi = c >= 0.8
out["c_ge_0.8"] = dict(n=int(hi.sum()), c_med=float(np.median(c[hi])) if hi.any() else None, s_med=float(np.median(s[hi])) if hi.any() else None,
                       frac_s_lt_c=float((s[hi] < c[hi] - 1e-6).mean()) if hi.any() else None)
json.dump(out, open("experiments/evidence/p093-diag/tc1_weight.json", "w"), indent=1); print(json.dumps(out))

# ---- 重みの形
import lightgbm as lgb
D = os.path.realpath("data") + "/processed/p093"
z = np.load(D + "/pairs_real_real.npz"); Xa, y, gid = z["X"], z["y"], z["gid"]
A = D + "/assets"
mF = lgb.Booster(model_file=A + "/mixer.txt"); qm = {k: np.asarray(v) for k, v in json.load(open(A + "/qmap.json")).items()}
gj = json.load(open(A + "/gate.json"))
rng = np.random.default_rng(0)
G = np.unique(gid); G = rng.choice(G, size=3000, replace=False)
keep = np.isin(gid, G)
Xs, ys, gs = Xa[keep], y[keep], gid[keep]
w = X.qmap_apply(mF.predict(Xs), qm); c = Xs[:, 0]; g = X.gate(Xs[:, X.FEATS.index("e_q")], gj["lo"], gj["hi"])
s = (1 - g) * c + g * w
res = {"cos": [], "mix": []}
for k in np.unique(gs):
    m = gs == k
    for nm, v in (("cos", c[m]), ("mix", s[m])):
        t = np.sort(v)[::-1][:200]
        o = np.argsort(-v, kind="mergesort")[:200]
        res[nm].append([t[0], t[min(4, len(t)-1)], (t >= 0.7).sum(), (t ** 3).sum(), ys[m][o[0]], ys[m][o].max(),
                        (ys[m][o] * v[o] ** 3).max()])
out = {}
for nm, L in res.items():
    a = np.array(L)
    out[nm] = dict(top1_w=float(np.median(a[:, 0])), top5_w=float(np.median(a[:, 1])), n_w_ge_0_7=float(np.mean(a[:, 2])),
                   sum_w3=float(np.median(a[:, 3])), tc_of_top1=float(np.mean(a[:, 4])), max_tc_top200=float(np.mean(a[:, 5])))
json.dump(out, open("experiments/evidence/p093-diag/weight_shape.json", "w"), indent=1); print(json.dumps(out))
