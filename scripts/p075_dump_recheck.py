"""PROP-075: 保存済みの予測 (data/processed/p075/pred/<set>/) から gl_runner.score_molecule で点を組み直し、
同じ dir の gl_out.json (= p067 の O と一致を assert 済み) と全候補で一致するかを確かめて dump_check.json に足す。
p075_gl_dump.py の最後の検査が npz の読み直しで止まったときの代わり (2026-10-17)。.venv_fwd 専用、CPU。
実行: scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p075_dump_recheck.py --set J
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier"))
import gl_runner as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True)
s = ap.parse_args().set
wd = ROOT / f"data/processed/p075/pred/{s}"
items = json.load(open(wd / "gl_in.json"))
new = json.load(open(wd / "gl_out.json"))
ref = json.load(open(ROOT / f"data/processed/p067/gl/O/{s}/gl_out.json"))
mx = max(abs(v - new[m][c]) for m, d in ref.items() for c, v in d.items() if v is not None)
assert mx <= 1e-6 and all((v is None) == (new[m][c] is None) for m, d in ref.items() for c, v in d.items())
idx = pd.read_parquet(wd / "pred_index.parquet")
z = np.load(wd / "pred_peaks.npz")
zmz, zit = z["mz"], z["it"]
cache = {(r.smiles, r.adduct, r.instr, r.ce): None if r.n == 0 else
         (zmz[r.off:r.off + r.n].astype(np.float64), zit[r.off:r.off + r.n].astype(np.float64)) for r in idx.itertuples()}
mx2, n = 0.0, 0
for mol in items:
    plan = R.molecule_plan(mol)
    if not plan:
        continue
    cands = [c for c in dict.fromkeys(mol["cands"]) if new[mol["mid"]].get(c) is not None]
    sc = R.score_molecule(plan, cands, cache)
    for c in cands:
        assert sc[c] is not None
        mx2 = max(mx2, abs(sc[c] - new[mol["mid"]][c])); n += 1
assert mx2 <= 1e-9, mx2
f = ROOT / "experiments/evidence/p075-diag/dump_check.json"
d = json.load(open(f))
d[s] = {"mol": len(items), "cands": sum(len(v) for v in ref.values()), "none": sum(v is None for x in ref.values() for v in x.values()),
        "max_abs_vs_p067_O": mx, "n_pred_keys": len(idx), "n_pred_empty": int((idx.n == 0).sum()), "peaks": int(idx.n.sum()),
        "rebuilt_cands": n, "max_abs_rebuilt": mx2, "note": "組み直しは p075_dump_recheck.py (dump 本体の最後の検査が npz の読み直しで止まったため kill)"}
f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
print(s, d[s])
