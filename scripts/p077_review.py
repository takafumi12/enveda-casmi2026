"""PROP-077 考察レビューの反映 (B1 の合算・R1 の decoy の類似度の層)。.venv。記述で、規則の判定は変えない。

入力: p077_read と同じ (data/processed/p077/J、p075 の cand_spec、p067 の cand_meta)、experiments/evidence/p077-magma/per_molecule.parquet
出力: experiments/evidence/p077-magma/review_addendum.json
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p077_review.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p077_read as P7  # noqa: E402

RDLogger.DisableLog("rdApp.*")
EV = ROOT / "experiments/evidence/p077-magma"
BINS = [0.0, 0.3, 0.5, 0.7, 1.01]


def main():
    rd = json.load(open(EV / "read.json"))
    pm, wt = rd["stage1"]["S_mag"][1:].split("_")
    cfg = (int(pm), wt)
    w = rd["stage4"]["S4_w"]
    out = {"cfg": rd["stage1"]["S_mag"], "w": w}
    # ---- B1: rr の選ぶ側・読む側・合算 (per_molecule の rr_B0 / rr_mag_S4)
    per = pd.read_parquet(EV / "per_molecule.parquet")
    m = per[(per.layer == P7.MAIN) & per.rr_B0.notna()]
    out["rr_by_half"] = {h: P7.ci_delta(g.rr_B0.to_numpy(), g.rr_mag_S4.to_numpy())
                         for h, g in [("select", m[m.half == "select"]), ("read", m[m.half == "read"]), ("both", m)]}
    out["select_rr_by_w"] = rd["stage4"]["select_rr_by_w"] | {"0 (B0)": rd["stage4"]["select_rr_base"]}
    # ---- 対の正答率の選ぶ側 / 読む側 (w = S4)
    meta = pd.read_parquet(ROOT / "data/processed/p067/eval/cand_meta.parquet")
    cs = pd.read_parquet(ROOT / "data/processed/p075/diag/cand_spec.parquet")
    layer = cs.groupby("mid").layer.first()
    meta = meta[meta.mid.isin(layer.index)]
    sc = P7.P5.Scores(cs)
    mg = P7.Magma()
    mf = {(r.mid, r.cand): r.mf for r in pd.read_parquet(P7.D77 / "mf.parquet").itertuples()}
    groups = P7.build_pairs(sc, meta, layer)
    pt = P7.pair_rows(groups, mg.scores(cfg), mf, layer)
    pt = pt[pt.layer == P7.MAIN]
    col = f"comb_mag_{w}"

    def pdelta(x):
        a = x.groupby("mid")[["B0", col]].mean()
        return P7.ci_delta(a.B0.to_numpy(), a[col].to_numpy())

    out["pair_by_half"] = {h: pdelta(g) for h, g in [("select", pt[pt.half == "select"]), ("read", pt[pt.half == "read"]), ("both", pt)]}
    # ---- R1: 正解と b1 decoy の Tanimoto (Morgan r2 2048)、両側の記述
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            mol = Chem.MolFromSmiles(s)
            fpc[s] = gen.GetFingerprint(mol) if mol is not None else None
        return fpc[s]

    truth = meta[meta.role == "truth"].groupby("mid").smiles.first()
    tani = []
    for r in pt.itertuples():
        a, b = fp(truth[r.mid]), fp(r.b)
        tani.append(DataStructs.TanimotoSimilarity(a, b) if a is not None and b is not None else np.nan)
    pt = pt.assign(tani=tani)
    assert pt.tani.notna().mean() > 0.99, "Tanimoto の欠けが多い"
    out["tanimoto"] = {"n_pair": int(len(pt)), "median": P7.r4(pt.tani.median()),
                       "share_le_0.3": P7.r4((pt.tani <= 0.3).mean()),
                       "deciles": [P7.r4(q) for q in np.nanquantile(pt.tani, np.linspace(0, 1, 11))]}
    pt["bin"] = pd.cut(pt.tani, BINS, right=False, labels=["<0.3", "0.3-0.5", "0.5-0.7", ">=0.7"])
    tab = {}
    for b, g in pt.groupby("bin", observed=True):
        tab[str(b)] = {"n_pair": int(len(g)), "n_mol": int(g.mid.nunique()),
                       "B0_acc": P7.r4(g.B0.mean()), "mag_acc_strict": P7.r4((g.mag == 1).mean()),
                       "mag_acc_half": P7.r4(np.where(g.mag == 1, 1, np.where(g.mag == 0, 0.5, 0)).mean()),
                       "mf_acc_strict": P7.r4((g.mf == 1).mean()),
                       "comb_rescued": int(((g.B0 == 0) & (g[col] == 1)).sum()),
                       "comb_broken": int(((g.B0 == 1) & (g[col] == 0)).sum())}
    out["tanimoto_bins_both_halves"] = tab
    (EV / "review_addendum.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
