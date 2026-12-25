"""PROP-093 B4・B4': J-np の query spectrum (ラベルを使わない) でゲートの開き方 (spectrum 単位・分子単位の ḡ と o) を数える。
出力: experiments/evidence/p093-c3/jnp_gate.json。usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_jnp_gate.py (cwd = repo)
"""
import os, sys, json, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import p093_lib as X
D = os.path.realpath("data")
X.ST.update(stub=False, ms2ds_dir=os.path.join(D, "processed/p093/ms2ds"))
gj = json.load(open(os.path.join(D, "processed/p093/assets/gate.json")))
t = pq.read_table(os.path.join(D, "raw/train.parquet"), columns=["ingest_lib", "inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode"],
                  filters=[("ingest_lib", "==", "enveda-np-examples")]).to_pandas()
specs = []
for r in t.itertuples():
    a = np.asarray(r.ms2_mzs, np.float32); b = np.asarray(r.ms2_normalized_intensities, np.float32); k = a <= r.precursor_mz + 2
    a, b = a[k], b[k]; specs.append((a, b / b.max() if len(b) and b.max() > 0 else b))
pols = np.where(t.ionization_mode.astype(str) == "positive", 1.0, -1.0)
e = X.est_err(specs, t.precursor_mz.to_numpy(), pols); g = X.gate(e, gj["lo"], gj["hi"])
t["g"] = g
mol = t.groupby("inchikey14").g.agg(["max", "mean"])
out = dict(n_spec=len(t), n_mol=len(mol), spec_p_gpos=float((g > 0).mean()), spec_mean_g=float(g.mean()),
           mol_gbar_max=float(mol["max"].mean()), mol_o_any=float((mol["max"] > 0).mean()), mol_mean_g=float(mol["mean"].mean()))
os.makedirs("experiments/evidence/p093-c3", exist_ok=True)
json.dump(out, open("experiments/evidence/p093-c3/jnp_gate.json", "w"), indent=1); print(json.dumps(out))
