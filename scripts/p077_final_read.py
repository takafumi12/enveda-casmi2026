"""PROP-077 段 4 の記述: E180・MB116 の最終 list (PROP-076 の再生の post、25 本) に MAGMa を足したときの MRR の変化。.venv。

判断に使わない記述 (rules の stage4_combination.descriptive)。最終 list の同じ分子式の群の中で
z(−位置) + w · z(MAGMa) で並べ替える (gl_fuse.rerank_multi、base = −位置)。最終 list は GL・ICE・engine を既に織り込んで
いるので「本線の cell 19 に MAGMa を足した」ものとは違う (後付けの一押し)。正解の位置 = p076 の r_post − 1。
入力: data/processed/p077/<panel>/{peaks,pen}.parquet (scripts/p077_magma.py --set <panel>)、
      experiments/evidence/p076-funnel/per_molecule.parquet、p077-magma/read.json (S_mag・S4)
出力: experiments/evidence/p077-magma/final_lists.json
実行: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p077_final_read.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p075_read as P5  # noqa: E402
import gl_fuse  # noqa: E402  (p075_read が path を足す)
from casmi.metric import paired_delta_ci  # noqa: E402

RDLogger.DisableLog("rdApp.*")
EV = ROOT / "experiments/evidence/p077-magma"
PANELS = ["e180_400", "e180_rest1172", "mb116"]


def form(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else f"?{s}"


def mag_scores(panel, cfg):
    pm, wt = cfg
    d = ROOT / f"data/processed/p077/{panel}"
    pk = pd.read_parquet(d / "peaks.parquet")
    w = {(r.mid, r.j): np.asarray(r.it, float) for r in pk.itertuples()}
    acc = {}
    for r in pd.read_parquet(d / "pen.parquet").itertuples():
        ww = w[(r.mid, r.j)]
        if len(ww) == 0 or not r.ok:
            continue
        ww = np.sqrt(ww) if wt == "sqrt" else ww
        p = np.asarray(r.pen, float)
        acc.setdefault((r.mid, r.cand), []).append(-float(np.sum(ww * np.where(np.isfinite(p), p, pm)) / np.sum(ww)))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    rd = json.load(open(EV / "read.json"))
    pm, wt = rd["stage1"]["S_mag"][1:].split("_")
    cfg = (float(pm), wt)
    s4 = rd["stage4"]["S4_w"]
    per = pd.read_parquet(ROOT / "experiments/evidence/p076-funnel/per_molecule.parquet")
    out = {"cfg": rd["stage1"]["S_mag"], "S4_w": s4,
           "note": "最終 list の同式の群の中で z(−位置) + w·z(MAGMa)。後付けの一押しで、本線の cell 19 に足したものとは違う。判断に使わない"}
    for panel in PANELS:
        d = ROOT / f"data/processed/p077/{panel}"
        if not (d / "pen.parquet").exists():
            out[panel] = None
            continue
        v = pd.read_parquet(ROOT / f"data/processed/p076/replay/{panel}/p076_variants.parquet")
        post = {r.molecule_id: [c for c in r.smiles.split(";") if c] for r in v[v.variant == "post"].itertuples()}
        mag = mag_scores(panel, cfg)
        mids = sorted({m for m, _ in mag})
        pp = per[per.panel == panel].set_index("molecule_id")
        res = {}
        for w in sorted(set([s4, 0.25, 0.5, 1.0, 2.0])):
            base, new = [], []
            for m in mids:
                smis = post[m]
                rp = pp.r_post.get(m)
                t = int(rp) - 1 if rp is not None and np.isfinite(rp) and rp <= len(smis) else None
                b = 1.0 / (t + 1) if t is not None and t < 25 else 0.0
                assert abs(b - float(pp.rr[m])) < 1e-9, f"{m}: r_post の rr が p076 とずれる"
                o = gl_fuse.rerank_multi(smis, smis, [-float(i) for i in range(len(smis))], [form(s) for s in smis],
                                         [{s: mag.get((m, s)) for s in smis}], [w], top_n=len(smis))
                nb = 0.0
                if t is not None:
                    pos = o.index(t)
                    nb = 1.0 / (pos + 1) if pos < 25 else 0.0
                base.append(b); new.append(nb)
            base, new = np.array(base), np.array(new)
            dm, (lo, hi) = paired_delta_ci(base, new)
            res[str(w)] = {"n_mol": len(mids), "mrr_base": round(float(base.mean()), 4), "mrr_new": round(float(new.mean()), 4),
                           "d": round(float(dm), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
                           "n_up": int((new > base).sum()), "n_down": int((new < base).sum()),
                           "is_S4": w == s4}
        out[panel] = res
        print(panel, res[str(s4)], flush=True)
    (EV / "final_lists.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
