"""PROP-082 害の確認用: 攻めの再生の GL の候補の同じ式の対の判別器の logit を前もって作る。**.venv_fwd** (rdkit 2025.3.6 = 提出 NB の主 process)。

対象 = 再生の GL の点 (p082_gl_dump.replay_gl) が None でない候補の、分子式 (CalcMolFormula = cell 19 の _form2) が同じ全対
(cell 19 の融合 80 本の群はこの部分集合)。特徴 = scripts/p082_feat.py (p081 の特徴と一致を確認済み)、予測 = scripts/p082_gl_dump.py の保存物、
logit = data/processed/p082/assets/p082_disc.txt (PROP-081 の GBM)。候補の MSG の判定 = cell 19 の key (canonicalize_smiles_to_ik14) ∈ msg_keys.txt。
時間の記録 (提出 NB の見積もり用): 分子ごとの対の数・特徴の秒。
出力: data/processed/p082/pairs/<panel>.parquet (mid・a・b・L・pp・B0a・B0b)・cands_<panel>.parquet (mid・cand・formula・k25・in_msg)・
      experiments/evidence/p082-g0/pairs_<panel>.json
実行: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p082_pairs.py --panel e180_400
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p082_feat as FT  # noqa: E402

P82 = ROOT / "data/processed/p082"
EV = ROOT / "experiments/evidence/p082-g0"
_G = {}


def _init(store, anti, sym):
    import p081_feat as F81
    from p075_diag import R
    _G.update(K=FT.Kernels(R), cache=F81.load_pred(store), anti=anti, sym=sym)


def _work(job):
    mid, item, groups = job
    K, cache, anti, sym = _G["K"], _G["cache"], _G["anti"], _G["sym"]
    t0 = time.time()
    cov = FT.covered(K, item)
    assert cov, f"{mid}: [M+H]+ の spectrum が無い"
    mc, cs = {}, {}
    ab, rows, b0 = [], [], []
    for grp in groups:
        for c in grp:
            if c not in cs:
                cs[c] = FT.cand_spec(K, cov, cache, c, mc)
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                f = FT.pair_vec(K, cov, cs[grp[i]], cs[grp[j]])
                if f is None:
                    continue
                ab.append((grp[i], grp[j])); rows.append(f)
                b0.append((FT.b0_of(cs[grp[i]]), FT.b0_of(cs[grp[j]])))
    X = np.array([[r[c] for c in anti + sym] for r in rows], float) if rows else np.zeros((0, len(anti) + len(sym)))
    return mid, ab, X, np.array(b0, float).reshape(-1, 2), len(cs), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--model", default=None, help="判別器の text (既定 = data/processed/p082/assets/p082_disc.txt、作り直し b は data/processed/p082b/p082b_disc.txt)")
    ap.add_argument("--tag", default="", help="出力名の接尾 (作り直し b は _b)")
    a = ap.parse_args()
    p = a.panel
    import lightgbm as lgb
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import p082_assets as AS
    from p082_gl_dump import replay_gl
    man = json.load(open(P82 / "assets/manifest.json"))
    anti, sym, k_b0 = man["disc"]["anti"], man["disc"]["sym"], man["disc"]["k_b0"]
    B = lgb.Booster(model_file=a.model or str(P82 / "assets/p082_disc.txt"))
    msg = set(open(P82 / "assets/msg_keys.txt").read().split())
    GL = replay_gl(p)
    items = {it["mid"]: it for it in json.load(open(P82 / f"items/{p}.json"))}
    gl_dump = json.load(open(P82 / f"pred/{p}/gl_out.json"))
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
    allc = sorted({c for d in GL.values() for c, v in d.items() if v is not None})
    with ProcessPoolExecutor(nw) as ex:                             # MB116 のペプチドは tautomer が重い → 並列で
        K25 = dict(zip(allc, ex.map(AS._ik25, allc, chunksize=4)))
    crow, jobs = [], []
    for m, d in GL.items():
        cs = [c for c, v in d.items() if v is not None]
        if not cs:
            continue
        by = {}
        for c in cs:
            mol = Chem.MolFromSmiles(c)
            f = CalcMolFormula(mol) if mol is not None else c
            k = K25[c]
            crow.append({"mid": m, "cand": c, "formula": f, "k25": k, "in_msg": (k in msg) if k else None,
                         "gl_replay": d[c], "gl_dump": gl_dump[m].get(c)})
            by.setdefault(f, []).append(c)
        groups = [g for g in by.values() if len(g) >= 2]
        if groups:
            jobs.append((m, items[m], groups))
    C = pd.DataFrame(crow)
    print(p, "分子", len(jobs), "候補", len(C), "対", sum(len(g) * (len(g) - 1) // 2 for j in jobs for g in j[2]), flush=True)
    out, tmol = [], []
    t0 = time.time()
    with ProcessPoolExecutor(nw, initializer=_init, initargs=(str(P82 / f"pred/{p}"), anti, sym)) as ex:
        for k, (mid, ab, X, b0, ncand, sec) in enumerate(ex.map(_work, jobs, chunksize=1)):
            if len(ab):
                L = 0.5 * (B.predict(X, raw_score=True) - B.predict(np.hstack([-X[:, :len(anti)], X[:, len(anti):]]), raw_score=True))
                out.append(pd.DataFrame({"mid": mid, "a": [x for x, _ in ab], "b": [y for _, y in ab], "L": L,
                                         "pp": X[:, len(anti) + sym.index("s_pp")], "B0a": b0[:, 0], "B0b": b0[:, 1]}))
            tmol.append({"mid": mid, "n_pair": len(ab), "n_cand": ncand, "sec": sec})
            if k % 50 == 0:
                print(p, k, len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0
    P = pd.concat(out, ignore_index=True)
    assert len(P) and np.isfinite(P.L).all(), "logit が 0 本か非有限"
    T = pd.DataFrame(tmol)
    (P82 / "pairs").mkdir(parents=True, exist_ok=True)
    P.to_parquet(P82 / f"pairs/{p}{a.tag}.parquet", index=False)
    C.to_parquet(P82 / f"pairs/cands_{p}{a.tag}.parquet", index=False)
    rep = {"panel": p, "n_mol": len(jobs), "n_cand": len(C), "n_pair": len(P), "cand_in_msg": int(C.in_msg.fillna(False).sum()),
           "cand_nokey": int(C.in_msg.isna().sum()), "pairs_per_mol": {"median": float(T.n_pair.median()), "p90": float(T.n_pair.quantile(0.9)),
                                                                          "max": int(T.n_pair.max())},
           "feat_cpu_sec": float(T.sec.sum()), "wall_sec": round(wall, 1), "workers": nw,
           "pairs_per_core_sec": round(len(P) / max(T.sec.sum(), 1e-9), 1), "model": a.model or "assets/p082_disc.txt"}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"pairs_{p}{a.tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    T.to_parquet(P82 / f"pairs/timing_{p}{a.tag}.parquet", index=False)
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
