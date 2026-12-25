"""PROP-093: engine 2 の list (上位 25、metric key で重複除去) の正解の RR を本線 (p084 の保存物) と p093 live で比べる (記述)。
出力 experiments/evidence/p093-c3/engine2_rr.json。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p093_e2rr.py (cwd = repo)
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), "src")); sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from casmi.metric import metric_key
from p047_analyze import is_peptide
from rdkit import Chem
D = os.path.realpath("data")
out = {}
for panel in ("mb116", "e180_400"):
    new = json.load(open(f"{D}/processed/p093/e2/live/e2k25/{panel}/eng_lists.json"))
    old = json.load(open(f"{D}/processed/p084/e2/pcl/{panel}/eng_lists.json"))
    tr = pd.read_parquet(f"{D}/processed/p033/panels/{panel}/truth.parquet").set_index("molecule_id")
    rows = []
    for m in tr.index:
        k = tr.at[m, "key"]
        def rr(L):
            seen = []
            for s in L[m]["smiles"]:
                kk = metric_key(s)
                if kk in seen: continue
                seen.append(kk)
                if len(seen) > 25: break
            return 1.0 / (seen.index(k) + 1) if k in seen[:25] else 0.0
        rows.append(dict(m=m, new=rr(new), old=rr(old), pep=bool(is_peptide(Chem.MolFromSmiles(tr.at[m, "smiles"]))) if panel == "mb116" else False))
    df = pd.DataFrame(rows); df["d"] = df.new - df.old
    res = {}
    for nm, sub in (("all", df), ("nonpep", df[~df.pep]), ("pep", df[df.pep])):
        if not len(sub): continue
        b = [sub.d.sample(frac=1, replace=True, random_state=i).mean() for i in range(2000)]
        res[nm] = dict(n=len(sub), mrr_old=round(sub.old.mean(), 4), mrr_new=round(sub.new.mean(), 4), d=round(sub.d.mean(), 4),
                       ci=[round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)], up=int((sub.d > 0).sum()), down=int((sub.d < 0).sum()),
                       in_old=int((sub.old > 0).sum()))
    out[panel] = res
os.makedirs("experiments/evidence/p093-c3", exist_ok=True)
json.dump(out, open("experiments/evidence/p093-c3/engine2_rr.json", "w"), indent=1); print(json.dumps(out))
