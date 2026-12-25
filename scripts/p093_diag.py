"""PROP-093 §7 の切り分け (LB −0.028 の後): 手元の panel (MB116・E180 = 正解が train に無い) では見えなかった層を engine 2 の水準で測る。

  jnp_c1 : query = np-examples の spectrum (250 構造)、library = train から np-examples の行だけ除いたもの
           → 正解の構造は他の library (gnps・massbank 等) の参照として残る = class 1 の模擬 (天然物、query は timsTOF)
  jnp_c2 : library = train から J-np の 250 構造 (metric key) の行を全部除いたもの → 正解は pool (COCONUT・PCL 等) にだけ残る = class 2 の模擬
各 comp で engine 2 (p084 の engine + p093 のパッチ、runner は本線と同じ設定) を base (P093_DIR なし) と live で回し、
engine 2 の list (上位 25、metric key) の正解の RR の差を数える。注意: engine 2 の 2 つの ranker は np-examples の模擬の行で学習済み
(両腕で同じ漏れ)。PubChem の注入 (085) と後段は通さない = engine 2 の水準の記述。
usage:
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p093_diag.py --stage comp
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p093_diag.py --stage e2 --name jnp_c1 --mode base
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p093_diag.py --stage score
出力: data/processed/p093/diag/・experiments/evidence/p093-diag/
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, "data"))
OUT = os.path.join(DATA, "processed/p093/diag")
EV = os.path.join(ROOT, "experiments/evidence/p093-diag")
TEST_COLS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]
NAMES = ("jnp_c1", "jnp_c2")


def stage_comp():
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    tr = pq.read_table(os.path.join(DATA, "raw/train.parquet"))
    lib = np.array(tr.column("ingest_lib").to_pylist(), dtype=object)
    g = pd.read_parquet(os.path.join(DATA, "processed/splits/split_v2/groups.parquet"), columns=["normalized_smiles", "metric_key"])
    km = dict(zip(g.normalized_smiles, g.metric_key))
    key = np.array([km.get(s) for s in tr.column("normalized_smiles").to_pylist()], dtype=object)
    isnp = lib == "enveda-np-examples"
    jkeys = set(key[isnp])
    assert len(jkeys) == 250, len(jkeys)
    q = tr.filter(pa.array(isnp)).to_pandas()
    q["molecule_id"] = "jnp_" + key[isnp].astype(str)
    q["spectrum_id"] = q.index.astype(str) if "spectrum_id" not in q.columns else q["spectrum_id"]
    for c in TEST_COLS:
        if c not in q.columns:
            q[c] = None
    truth = pd.DataFrame({"molecule_id": "jnp_" + pd.Series(sorted(jkeys)), "key": sorted(jkeys)})
    smi = dict(zip(key[isnp], tr.filter(pa.array(isnp)).column("normalized_smiles").to_pylist()))
    truth["smiles"] = truth.key.map(smi)
    for name, drop in (("jnp_c1", isnp), ("jnp_c2", np.isin(key, list(jkeys)))):
        d = os.path.join(OUT, name, "comp")
        os.makedirs(d, exist_ok=True)
        q[TEST_COLS].to_parquet(os.path.join(d, "test.parquet"), index=False)
        pd.DataFrame({"molecule_id": sorted(set(q.molecule_id)), "smiles": ";".join(["CCO"] * 25)}).to_csv(os.path.join(d, "sample_submission.csv"), index=False)
        truth.to_parquet(os.path.join(d, "truth.parquet"), index=False)
        pq.write_table(tr.filter(pa.array(~drop)), os.path.join(d, "train.parquet"))
        rest_keys = set(key[~drop])
        print(name, "train rows", int((~drop).sum()), "J-np の構造が library に残る", len(jkeys & rest_keys), flush=True)


def stage_e2(name: str, mode: str):
    import importlib
    import p035_e2 as E2
    import p071_e2 as E71
    import p093_e2 as P93E
    import p086_e2 as P6
    if P6.P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P6.P84_SCRIPTS)
    Q = importlib.import_module("p084_parts")
    comp = os.path.join(OUT, name, "comp")
    work = os.path.join(OUT, name, mode)
    out = os.path.join(work, "eng_lists.json")
    assert not os.path.exists(out), out
    inp, eng = os.path.join(work, "kroot", "input"), os.path.join(work, "eng")
    os.makedirs(inp, exist_ok=True); os.makedirs(eng, exist_ok=True)
    bname, bdir = E71.BIO["new"]
    pairs = [(d, os.path.join(E2.P026_ASSETS, d)) for d in E2.E2_DIRS if d != "chebi-lipidmaps-casmi26"] + [(bname, bdir), (Q.PCL_DS_NAME, Q.PCL_LOCAL)]
    for nm, src in pairs:
        dst = os.path.join(inp, nm)
        if not os.path.islink(dst):
            os.symlink(str(Path(src).resolve()), dst)
    src = P93E.patch_sources(Q.engine_sources())
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace("/kaggle/input", inp)
        if k == "eng_runner.py":
            v = v.replace("workers=os.cpu_count()", f"workers={ncpu}")
        open(os.path.join(eng, k), "w").write(v)
    env = {k: v for k, v in os.environ.items() if not k.startswith("P093_")}
    if mode == "live":   # 資産は本番と同じ。ref_emb.npz だけこの comp の library の代表で作り直したもの (train の行番号が変わるため)
        adir = os.path.join(OUT, name, "assets")
        src_a = os.path.join(DATA, "processed/p093/assets")
        os.makedirs(adir, exist_ok=True)
        for f in os.listdir(src_a):
            if f != "ref_emb.npz" and not os.path.lexists(os.path.join(adir, f)):
                os.symlink(os.path.join(src_a, f), os.path.join(adir, f))
        assert os.path.exists(os.path.join(adir, "ref_emb.npz")), "先に p093_embed_refs.py --train <comp>/train.parquet --out <assets>/ref_emb.npz"
        env["P093_DIR"] = adir
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(eng, "eng_runner.py"), os.path.join(comp, "test.parquet"), os.path.join(comp, "train.parquet"),
                        os.path.join(comp, "sample_submission.csv"), out], cwd=eng, env=env, capture_output=True, text=True)
    open(os.path.join(work, "eng_runner.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    loaded = "[p093] LOADED ok" in r.stdout
    assert loaded == (mode == "live"), ("p093 の読み込み", mode, loaded)
    summ = [l for l in r.stdout.splitlines() if l.startswith("[p093] SUMMARY ")]
    json.dump(dict(name=name, mode=mode, secs=round(time.time() - t0), summary=summ[-1] if summ else None),
              open(os.path.join(work, "meta.json"), "w"), indent=1)
    print("[p093 diag]", name, mode, round(time.time() - t0), summ[-1] if summ else "", flush=True)


def stage_score():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def keys(L):
        out = []
        for s in L:
            if s not in kc:
                kc[s] = metric_key(s)
            k = kc[s]
            if k and k not in out:
                out.append(k)
        return out[:25]
    res = {}
    rng = np.random.default_rng(93)
    for name in NAMES:
        tr = pd.read_parquet(os.path.join(OUT, name, "comp", "truth.parquet")).set_index("molecule_id")
        L = {m: json.load(open(os.path.join(OUT, name, m, "eng_lists.json"))) for m in ("base", "live")}
        rows = []
        for mid in tr.index:
            t = tr.at[mid, "key"]
            rr = {}
            for m in L:
                ks = keys(L[m].get(mid, {}).get("smiles", []))
                rr[m] = 1.0 / (ks.index(t) + 1) if t in ks else 0.0
            rows.append(dict(mid=mid, base=rr["base"], live=rr["live"]))
        df = pd.DataFrame(rows); d = (df.live - df.base).to_numpy()
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[name] = dict(n=len(df), mrr_base=round(df.base.mean(), 4), mrr_live=round(df.live.mean(), 4), d=round(float(d.mean()), 4),
                         ci=[round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)],
                         up=int((d > 0).sum()), down=int((d < 0).sum()), top1_base=int((df.base == 1).sum()), top1_live=int((df.live == 1).sum()),
                         lost_from_25=int(((df.base > 0) & (df.live == 0)).sum()))
        df.to_parquet(os.path.join(OUT, name, "per_molecule.parquet"), index=False)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "engine2_jnp.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["comp", "e2", "score"], required=True)
    ap.add_argument("--name", choices=NAMES)
    ap.add_argument("--mode", choices=["base", "live"])
    a = ap.parse_args()
    if a.stage == "comp":
        stage_comp()
    elif a.stage == "e2":
        stage_e2(a.name, a.mode)
    else:
        stage_score()
