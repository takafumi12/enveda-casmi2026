#!/usr/bin/env python3
"""PROP-017: 提出 NB の PubChem の並べ替え (casmi.a_infer の R1 の段と同じ関数の呼び方) が、本判定の arm (p017/judge/s_all/t0) の
PubChem の 5 本と同じ key・同じ順になるかを、J の分子の抜き取りで照合する (配線の parity)。

NB と同じ: pubchem_list(details=True, n=100) → 特徴は 100 本で作り上位 m 本を並べる → MetFrag (fragment_masses + explained、PubChem の SMILES そのもの) →
A' の候補の A' の FPNet 上位 5 件との ECFP4 Tanimoto → casmi.pubchem_rank.rank_pubchem (ranker 5 本の score 平均) → 上位 5 本。
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p017_parity.py --n-mol 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from p017_data import a_natural  # noqa: E402

from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.fp import _fp_one  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import PubChemIndex  # noqa: E402
from casmi.pubchem_cands import pubchem_list  # noqa: E402
from casmi.pubchem_rank import a_fpnet_top, rank_pubchem, sim_features  # noqa: E402
from casmi.spectra import Store  # noqa: E402

P = ROOT / "data/processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mol", type=int, default=60)
    ap.add_argument("--m", type=int, default=50)
    a = ap.parse_args()
    import os

    # PROP-020 F100+R1: J の A' 側 logits = F100×2 の作業 dir と、その arm の表 (既定は PROP-017 のまま)
    D = Path(os.environ.get("P017_PARITY_QDIR", P / "p008/own"))
    q = pd.read_parquet(D / "queries.parquet").set_index("qid")
    rng = np.random.default_rng(1)
    ids = sorted(rng.choice(q.index[q["set"].isin(["J-alt", "J-np"])], a.n_mol, replace=False))
    q = q.loc[ids]
    anat = a_natural(q, pd.read_parquet(D / "cand.parquet", columns=["qid", "pidx"]))
    pool = pd.read_parquet(P / "candidate_db/pool_v1/pool.parquet", columns=["key", "smiles"])
    fp = np.load(P / "p010/pool_m1b/fp.npy", mmap_mode="r")
    fp69 = np.load(P / "p010/pool_m1b/fp6930.npy", mmap_mode="r")
    qs = pd.read_parquet(D / "query_spectra.parquet")
    pos = qs.reset_index(drop=True).groupby("qid").indices
    meta = pd.read_parquet(P / "train_meta.parquet", columns=["row", "precursor_mz", "adduct", "ionization_mode"])
    m_of = pd.Series(neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"]), index=meta["row"])
    isp = (meta["ionization_mode"] == "positive").to_numpy()
    lrows = np.load(D / "fpnet_logit_rows.npy")
    lpos = pd.Series(np.arange(len(lrows)), index=lrows)
    LA = [np.load(D / f"fpnet_h{h}_logits.npy", mmap_mode="r") for h in (0, 1)]
    LP = [np.load(D / f"logits_h{h}.npy", mmap_mode="r") for h in (0, 1)]
    bits = np.load(P / "p008/public/coco/fp_bits.npy")
    feats = json.load(open(ROOT / "experiments/evidence/p017-g0/features.json"))["frozen"]["pc"]
    boosters = [lgb.Booster(model_file=str(P / f"p017/ranker/r1_m{a.m}_s{s}.txt")) for s in range(5)]
    arm = pd.read_parquet(Path(os.environ.get("P017_PARITY_ARM", P / "p017/judge/s_all")) / "t0/cands_s0.parquet")
    ref = arm[arm["source"] == "pubchem"].sort_values(["qid", "pos"]).groupby("qid")["key"].apply(list).to_dict()
    ix, st = PubChemIndex(), Store()
    bad, n_ok = [], 0
    for u in ids:
        p = pos[u]
        rows = qs["row"].to_numpy()[p]
        pa = lpos.reindex(rows).to_numpy().astype(np.int64)
        la = (LA[0][pa].astype(np.float32) + LA[1][pa].astype(np.float32)) / 2
        lp = (LP[0][p].astype(np.float32) + LP[1][p].astype(np.float32)) / 2
        px = anat.get(u, np.zeros(0, np.int64))
        ak = dict(zip(pool["key"].to_numpy()[px], pool["smiles"].to_numpy()[px]))
        pcl, rec = pubchem_list(ix, m_of.reindex(rows).to_numpy(), la, lp, ak, bits, k1=2000, n=100, details=True)
        got = []
        if pcl:
            cd = pd.DataFrame(rec["cand"]).assign(qid=u, logwin=np.log1p(rec["window_n"]))
            mfv = []
            for sm, r2 in zip(cd["smiles"], cd["r2"]):
                if r2 > a.m:
                    mfv.append(0.0)
                    continue
                fr = fragment_masses(sm)
                vals = [v for v, _ in (explained(st.get(r)[0].astype(np.float64), st.get(r)[1].astype(np.float64),
                                                 st.precursor_mz[r], ion_masses(fr, isp[r])) for r in rows) if np.isfinite(v)]
                mfv.append(float(np.mean(vals)) if vals else 0.0)
            cd["mf"] = mfv
            top = a_fpnet_top(lp, np.asarray(fp69[px]), 5)
            sel = (cd["r2"] <= a.m).to_numpy()
            cd["sim5"], cd["sim1"] = 0.0, 0.0
            s5, s1_ = sim_features(np.stack([_fp_one(sm) for sm in cd.loc[sel, "smiles"]]), np.asarray(fp[px])[top])
            cd.loc[sel, "sim5"], cd.loc[sel, "sim1"] = s5, s1_
            got = rank_pubchem(cd, boosters, feats, m=a.m)["key"].tolist()[:5]
        want = ref.get(u, [])
        if got == want:
            n_ok += 1
        else:
            bad.append({"qid": u, "got": got, "ref": want})
    res = {"n_mol": len(ids), "match": n_ok, "mismatch": len(bad), "examples": bad[:5]}
    print(json.dumps(res, ensure_ascii=False))
    out = Path(os.environ.get("P017_PARITY_OUT", ROOT / "experiments/evidence/p017-nb"))
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "parity_rank.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
