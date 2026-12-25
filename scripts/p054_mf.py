#!/usr/bin/env python3
"""PROP-054 段 1: 攻めの PubChem 25 本 (p042 の作業 dir の pc_lists.json) に MetFrag-lite の mf_mean と候補の pop を付ける。

自前の casmi (src/) だけを import する (Ahmed の casmi を sys.path に入れない = 提出 NB の subprocess と同じ分け方)。
rdkit は攻めの主プロセスと同じ 2025.03.6 (.venv_fwd) で計算する (PROP-054 論点 8)。
  mf  = 分子の全 spectrum (pp_v1 の前処理 `casmi.spectra.preprocess`) で `explained` の説明率の平均 (a_infer・R1 と同じ定義)
  pop = Ahmed の tier の窓 (runner と同じ ±10 ppm、target は pc_lists の値) で SMILES が一致する行の log1p SID + log1p PMID の最大
        (同じ SMILES = 同じ FP = 同じ f·z なので、runner が選ぶのは pop が最大の行)。zf = pc_fz − 0.25·pop
出力: data/processed/p054/mf/<panel>.parquet (molecule_id / i / smiles / key / pc_fz / pop / zf / mf / n_spec_ok) と <panel>_meta.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p054_mf.py [panel ...]
段 2: `jsim` を panel 名に渡すと data/processed/p054/jsim/pc_lists.json (p054_jsim.py) の 25 本に付ける。
R0-b (mf の parity): `--parity` で J の 60 分子 (jt0_pc、r2 ≤ 50) の mf を R1 の表 (rdkit 2026.3.3 で作成) と照合 → experiments/evidence/p054-g0/parity_mf.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from casmi.channels.metfrag import explained, fragment_masses, ion_masses  # noqa: E402
from casmi.spectra import preprocess  # noqa: E402

WK = "kroot/kaggle/working"
PANELS = {"mb116": "data/processed/p042/local/mb116",
          "e180_400": "data/processed/p042/local/e180_400_ref",
          "e180_rest1172": "data/processed/p042/local/e180_rest1172_ref"}
PAN = os.path.join(ROOT, "data/processed/p033/panels")
TIER = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p026-pctier")
POPD = os.path.join(ROOT, "data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior")
OUT = os.path.join(ROOT, "data/processed/p054/mf")
EV = os.path.join(ROOT, "experiments/evidence/p054-g0")
PPM, POP_LAM = 10.0, 0.25
G = {}


def mf_one(smiles: str, specs) -> tuple[float, int]:
    """specs = [(mz, it, precursor_mz, positive)]。全 spectrum の説明率の平均と、値の出た spectrum 数。"""
    fr = fragment_masses(smiles).astype(np.float64)
    vals = []
    for mz, it, pm, pos in specs:
        v, _ = explained(mz, it, pm, ion_masses(fr, pos))
        if np.isfinite(v):
            vals.append(v)
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def _init():
    G["mass"] = np.load(os.path.join(TIER, "pc_mass.npy"), mmap_mode="r")
    G["off"] = np.load(os.path.join(TIER, "pc_off.npy"), mmap_mode="r")
    G["buf"] = np.load(os.path.join(TIER, "pc_smiles.npy"), mmap_mode="r")
    G["ls"] = np.load(os.path.join(POPD, "pc_lsid.npy"), mmap_mode="r")
    G["lp"] = np.load(os.path.join(POPD, "pc_lpmid.npy"), mmap_mode="r")


def _window_pop(target: float) -> dict:
    """runner の _window と同じ窓。SMILES → pop の最大 (float32 で runner と同じ和)。"""
    tol = target * PPM * 1e-6
    a = int(np.searchsorted(G["mass"], target - tol, "left"))
    b = int(np.searchsorted(G["mass"], target + tol, "right"))
    if b <= a:
        return {}
    off = np.asarray(G["off"][a:b + 1]).astype(np.int64)
    raw = bytes(G["buf"][off[0]:off[-1]])
    base = off[0]
    pop = np.asarray(G["ls"][a:b], np.float32) + np.asarray(G["lp"][a:b], np.float32)
    out = {}
    for i in range(b - a):
        s = raw[off[i] - base:off[i + 1] - base].decode("ascii")
        v = float(pop[i])
        if v > out.get(s, -1.0):
            out[s] = v
    return out


def _work(task):
    mid, p, specs = task
    t0 = time.time()
    rows = []
    for i, (s, k, f) in enumerate(zip(p["pc"], p["pc_keys"], p["pc_fz"])):
        m, n = mf_one(s, specs)
        rows.append(dict(molecule_id=mid, i=i, smiles=s, key=k, pc_fz=float(f), mf=m, n_spec_ok=n))
    t_mf = time.time() - t0
    wp = _window_pop(float(p["target"]))
    for r in rows:
        r["pop"] = wp.get(r["smiles"], np.nan)
    return rows, dict(molecule_id=mid, secs_mf=t_mf, n=len(rows), top_pop=float(p.get("top_pop") or 0.0))


def specs_of(g: pd.DataFrame):
    out = []
    for mz, it, pm, mode in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.ionization_mode):
        a, w = preprocess(np.asarray(mz), np.asarray(it), float(pm))
        out.append((a.astype(np.float64), w.astype(np.float64), float(pm), mode == "positive"))
    return out


def jsim_spectra():
    """段 2 (R-jsim): J-np の t0 抽出の spectrum (p049 の sel_t0 の並び) を panel の test.parquet と同じ列で。"""
    import pyarrow.parquet as pq
    sel = pd.read_parquet(os.path.join(ROOT, "data/processed/p049/sel_t0.parquet"))
    sel = sel[sel["set"] == "J-np"].sort_values("qs_pos")
    cols = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "ionization_mode"]
    urows = np.unique(sel["row"].to_numpy())
    tr = pq.read_table(os.path.join(ROOT, "data/raw/train.parquet"), columns=cols).take(urows).to_pandas()
    tr.index = urows
    te = tr.loc[sel["row"].to_numpy()].reset_index(drop=True)
    te["molecule_id"] = sel["qid"].str.split(":").str[1].to_numpy()
    return te


def run_panel(panel: str, workers: int):
    t0 = time.time()
    if panel == "jsim":
        PC = json.load(open(os.path.join(ROOT, "data/processed/p054/jsim/pc_lists.json")))
        te = jsim_spectra()
    else:
        PC = json.load(open(os.path.join(ROOT, PANELS[panel], WK, "pc_lists.json")))
        te = pd.read_parquet(os.path.join(PAN, panel, "test.parquet"))
    tg = {m: g for m, g in te.groupby("molecule_id")}
    tasks = [(m, p, specs_of(tg[m])) for m, p in PC.items() if p.get("pc")]
    with Pool(workers, initializer=_init) as P:
        res = P.map(_work, tasks, chunksize=1)
    rows = [r for rr, _ in res for r in rr]
    tm = pd.DataFrame([d for _, d in res])
    df = pd.DataFrame(rows)
    df["zf"] = df["pc_fz"] - POP_LAM * df["pop"]
    # 検査: mf が付いた候補 > 99%、pop が引けた候補 > 99%、先頭候補の pop = runner の top_pop
    # mf が NaN になるのは分子の全 spectrum に precursor ±0.5 Da の外の peak が無いときだけ (分子単位で全部 NaN)。
    # その分子は z25 の項が 0 = 基準の順のまま (NB でも同じ)。部分的な NaN は配線の誤りとみなす
    nan_mol = df.groupby("molecule_id")["mf"].apply(lambda x: bool(x.isna().all()))
    n_nan_mol = int(nan_mol.sum())
    part = df[~df.molecule_id.isin(nan_mol[nan_mol].index)]
    mf_ok = float(part["mf"].notna().mean())
    pop_ok = float(df["pop"].notna().mean())
    top = df[df.i == 0].set_index("molecule_id")["pop"]
    tp = tm.set_index("molecule_id")["top_pop"].reindex(top.index)
    top_ok = float((np.abs(top - tp) < 1e-3).mean())
    allzero = int(df.groupby("molecule_id")["mf"].apply(lambda x: bool((x.fillna(0) == 0).all())).sum())
    meta = dict(panel=panel, n_mol=int(df.molecule_id.nunique()), n_cand=len(df), n_mol_mf_all_nan=n_nan_mol, mf_notna_other=mf_ok, pop_found=pop_ok,
                top_pop_match=top_ok, n_mol_mf_all_zero=allzero,
                secs_mf_per_mol=dict(median=float(tm.secs_mf.median()), p99=float(tm.secs_mf.quantile(0.99)),
                                     max=float(tm.secs_mf.max())),
                secs=round(time.time() - t0, 1))
    print(f"[p054 mf] {panel}", json.dumps(meta), flush=True)
    assert mf_ok > 0.99, f"{panel}: mf の付いた候補 {mf_ok}"
    assert pop_ok > 0.99 and top_ok > 0.99, f"{panel}: pop の引き当て {pop_ok} / top_pop 一致 {top_ok}"
    assert n_nan_mol <= 0.02 * meta["n_mol"], f"{panel}: mf が全部 NaN の分子 {n_nan_mol}"
    assert allzero <= n_nan_mol + 0.01 * meta["n_mol"], f"{panel}: mf が全ゼロの分子 {allzero}"
    os.makedirs(OUT, exist_ok=True)
    df.to_parquet(os.path.join(OUT, f"{panel}.parquet"), index=False)
    json.dump(meta, open(os.path.join(OUT, f"{panel}_meta.json"), "w"), indent=1)
    return meta


def parity(n_mol: int = 60):
    """R0-b: J の n_mol 分子 (jt0_pc、r2 ≤ 50) の mf を R1 の表と照合。spectrum は pp_v1 の Store (表を作ったときと同じ)。"""
    from casmi.spectra import Store

    pc = pd.read_parquet(os.path.join(ROOT, "data/processed/p017/data/jt0_pc.parquet"))
    pc = pc[pc.r2 <= 50]
    qs = pd.read_parquet(os.path.join(ROOT, "data/processed/p008/own/query_spectra.parquet"))
    meta = pd.read_parquet(os.path.join(ROOT, "data/processed/train_meta.parquet"), columns=["row", "ionization_mode"])
    isp = pd.Series((meta.ionization_mode == "positive").to_numpy(), index=meta.row)
    rng = np.random.default_rng(1)
    qids = sorted(rng.choice(sorted(pc.qid.unique()), n_mol, replace=False))
    st = Store()
    rows_of = qs.groupby("qid")["row"].apply(list).to_dict()
    diffs, n = [], 0
    for q in qids:
        specs = [(st.get(r)[0].astype(np.float64), st.get(r)[1].astype(np.float64), float(st.precursor_mz[r]), bool(isp[r]))
                 for r in rows_of[q]]
        for s, want in zip(pc[pc.qid == q].smiles, pc[pc.qid == q].mf):
            got, _ = mf_one(s, specs)
            got = 0.0 if not np.isfinite(got) else got
            diffs.append(abs(got - float(want)))
            n += 1
    d = np.asarray(diffs)
    res = dict(n_mol=n_mol, n_cand=n, frac_match_1e4=float((d <= 1e-4).mean()), max_abs_diff=float(d.max()),
               n_mismatch=int((d > 1e-4).sum()))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "parity_mf.json"), "w"), indent=1)
    print("[p054 mf] parity", json.dumps(res), flush=True)
    return res


def main():
    import rdkit
    assert rdkit.__version__ == "2025.03.6", rdkit.__version__   # 攻めの主プロセスと同じ版
    if "--parity" in sys.argv:
        parity()
        return
    workers = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    for p in (sys.argv[1:] or list(PANELS)):
        run_panel(p, workers)


if __name__ == "__main__":
    main()
