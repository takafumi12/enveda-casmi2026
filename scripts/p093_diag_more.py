"""PROP-093 §7 の考察レビューへの数え (CPU、.venv): (1) class 1 の模擬の中身 (J-np の構造が他の library に何本・どの装置で) と
層ごとの差 (2) 1 位から落ちた分子で新しい 1 位が同じ式の異性体か・正解との Tc (ECFP4 2048) (3) MS2DS の学習済み構造の層での差
(4) t の目安: MB116 で engine 2 の list の正解の ΔRR と最終の ΔRR の回帰の傾き (分子ごと)
出力 experiments/evidence/p093-diag/more.json。usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p093_diag_more.py
"""
import json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from casmi.metric import metric_key  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402
D = os.path.realpath(os.path.join(ROOT, "data"))
DG = os.path.join(D, "processed/p093/diag")
out = {}
tr = pq.read_table(os.path.join(D, "raw/train.parquet"), columns=["ingest_lib", "normalized_smiles", "instrument_type"]).to_pandas()
g = pd.read_parquet(os.path.join(D, "processed/splits/split_v2/groups.parquet"), columns=["normalized_smiles", "metric_key"])
tr["key"] = tr.normalized_smiles.map(dict(zip(g.normalized_smiles, g.metric_key)))
isnp = tr.ingest_lib == "enveda-np-examples"
jk = set(tr.key[isnp]); oth = tr[~isnp & tr.key.isin(jk)]
out["c1_content"] = dict(jnp_keys=len(jk), in_other_libs=int(oth.key.nunique()),
                         by_lib={k: int(v) for k, v in oth.groupby("ingest_lib").key.nunique().items()},
                         other_lib_timstof_keys=int(oth[oth.instrument_type.astype(str).str.lower().str.replace("-", "").str.contains("timstof")].key.nunique()),
                         other_lib_spectra_per_key_median=float(oth.groupby("key").size().median()))
mk = set(pd.read_parquet(os.path.join(D, "processed/p093/ms2ds_train_keys.parquet")).key)
fp = lambda s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
for nm in ("jnp_c1", "jnp_c2"):
    pm = pd.read_parquet(os.path.join(DG, nm, "per_molecule.parquet"))
    pm["k"] = pm.mid.str.replace("jnp_", "", regex=False); pm["d"] = pm.live - pm.base
    pm["learned"] = pm.k.isin(mk)
    lay = {}
    for v, s in pm.groupby("learned"):
        lay["ms2ds_learned" if v else "ms2ds_not_learned"] = dict(n=len(s), d=round(float(s.d.mean()), 4), up=int((s.d > 0).sum()), down=int((s.d < 0).sum()))
    tru = pd.read_parquet(os.path.join(DG, nm, "comp", "truth.parquet")).set_index("molecule_id")
    L = {m: json.load(open(os.path.join(DG, nm, m, "eng_lists.json"))) for m in ("base", "live")}
    lost = pm[(pm.base == 1.0) & (pm.live < 1.0)]; gain = pm[(pm.base < 1.0) & (pm.live == 1.0)]
    rows = []
    for mid in lost.mid:
        ts = tru.at[mid, "smiles"]; tk = tru.at[mid, "key"]
        new1 = next(s for s in L["live"][mid]["smiles"] if metric_key(s) != tk)
        rows.append(dict(same_formula=CalcMolFormula(Chem.MolFromSmiles(new1)) == CalcMolFormula(Chem.MolFromSmiles(ts)),
                         tc=DataStructs.TanimotoSimilarity(fp(new1), fp(ts)), live_rank_rr=float(pm.set_index("mid").at[mid, "live"])))
        # 正解が何位に落ちたか (1/RR)
    r = pd.DataFrame(rows)
    out[nm] = dict(layers=lay, top1_lost=int(len(lost)), top1_gained=int(len(gain)),
                   lost_new_top1_same_formula=int(r.same_formula.sum()) if len(r) else 0,
                   lost_new_top1_tc_median=round(float(r.tc.median()), 3) if len(r) else None,
                   lost_new_top1_tc_ge_0_7=int((r.tc >= 0.7).sum()) if len(r) else 0,
                   lost_truth_new_rank_median=float((1 / r.live_rank_rr.replace(0, np.nan)).median()) if len(r) else None,
                   base_mrr=round(float(pm.base.mean()), 4))
# t の目安: MB116 の分子ごとの engine 2 の ΔRR (engine2_rr と同じ作り方) と最終の ΔRR
e2 = {}
for lab, pth in (("old", os.path.join(D, "processed/p084/e2/pcl/mb116/eng_lists.json")), ("new", os.path.join(D, "processed/p093/e2/live/e2k25/mb116/eng_lists.json"))):
    e2[lab] = json.load(open(pth))
trm = pd.read_parquet(os.path.join(D, "processed/p033/panels/mb116/truth.parquet")).set_index("molecule_id")
fin = pd.read_parquet(os.path.join(D, "processed/p093/g0/per_molecule.parquet"))
fin = fin[fin.panel == "mb116"].set_index("molecule_id")
xs, ys = [], []
for m in trm.index:
    t = trm.at[m, "key"]; rr = {}
    for lab in e2:
        ks = []
        for s in e2[lab][m]["smiles"]:
            k = metric_key(s)
            if k and k not in ks:
                ks.append(k)
        ks = ks[:25]; rr[lab] = 1 / (ks.index(t) + 1) if t in ks else 0.0
    xs.append(rr["new"] - rr["old"]); ys.append(float(fin.at[m, "d"]))
xs, ys = np.array(xs), np.array(ys)
mv = xs != 0
out["t_mb116"] = dict(n_engine2_moved=int(mv.sum()), slope=round(float((xs[mv] * ys[mv]).sum() / (xs[mv] ** 2).sum()), 3) if mv.any() else None,
                      sum_engine2_d=round(float(xs.sum()), 3), sum_final_d=round(float(ys.sum()), 3), final_moved=int((ys != 0).sum()))
os.makedirs(os.path.join(ROOT, "experiments/evidence/p093-diag"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "experiments/evidence/p093-diag/more.json"), "w"), indent=1)
print(json.dumps(out, ensure_ascii=False))
