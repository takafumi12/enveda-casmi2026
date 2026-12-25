#!/usr/bin/env python3
"""info 調査 (PROP なし、ledger info-preproc-window): E180 の「PubChem 窓内 94%」の窓外 6% の原因を分子ごとに切り分ける。

前提 (確かめた定義): `experiments/evidence/p028-g0/pc_reach.json` の enveda180 in_window 1525 / n 1616 は
  - 分母 = E180 の train・MSG 外・test の 10 adduct を 1 本以上持つ構造 (metric key で一意) 1616 (PubChem だけの層ではなく E180 の残り全体。
    ただし残りは pool / COCONUT / BIO に 0 件なので、実質全部が「PubChem だけ or どこにも無い」層)
  - 窓 = **正解自身の中性換算質量** ±10 ppm の自前 PubChem 索引 (data/processed/pubchem_idx、91.2M 行)。precursor 由来ではない
このスクリプトは、それに加えて本線と同じ「precursor − adduct shift の median」の窓 (自前索引と本線の pctier の両方) を測る。

分子ごとに:
  (a) ppm = (target − 正解の中性質量) / 正解 × 1e6、target = panel の spectrum の中性質量の median (本線 b421 の pc_runner と同じ)
  (b) adduct の構成、正解の電荷 (4 級アンモニウム等)
  (c) 自前索引で正解の hform (重原子組成) を**質量に関係なく**全行から探し、骨格一致 → metric key 一致を調べる
      (別の質量で入っている / 骨格は同じだが key が違う / 無い)。MGF の PUBCHEM_CID が索引にあるかも見る
  (d) spectrum 本数・CE と窓外の関係
出力: data/processed/info-preproc/e180_window_per_mol.parquet (分子ごと、git 外) と
      experiments/evidence/info-preproc/window_summary.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_preproc_window.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import p006_truth_pc as T  # noqa: E402
from casmi.metric import metric_key  # noqa: E402
from casmi.pool import neutral_mass  # noqa: E402
from casmi.pubchem import IDX_DIR, PubChemIndex, heavy_formula, hform_hash, skeleton  # noqa: E402

DATA = Path("/path/to/enveda/data")   # main の実体 (worktree の data はこのリンク)
PANELS = DATA / "processed/p033/panels"
PCT = DATA / "external/pubchem-tier"                          # 本線 (b421 の PubChem channel) の索引
OUT_D = DATA / "processed/info-preproc"
EV = ROOT / "experiments/evidence/info-preproc"
W = int(os.environ.get("CASMI_MAX_WORKERS", 8))
PPM = 10.0
G = {}


def init():
    G["ix"] = T.G["ix"] = PubChemIndex(IDX_DIR)   # T.member は p006 側の G を読む
    G["pm"] = np.load(PCT / "pc_mass.npy", mmap_mode="r")
    G["po"] = np.load(PCT / "pc_off.npy", mmap_mode="r")
    G["pb"] = np.load(PCT / "pc_smiles.npy", mmap_mode="r")


def pct_rows(masses):
    m = np.asarray(masses, float)
    lo = np.searchsorted(G["pm"], m * (1 - PPM * 1e-6), "left")
    hi = np.searchsorted(G["pm"], m * (1 + PPM * 1e-6), "right")
    return np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])).astype(np.int64)


def pct_member(rows, keys, hf, sk):
    """pctier の行の中に正解 key があるか (hform → 骨格 → key の順に絞る)。戻り値 (hit 行, その行の質量)。"""
    from rdkit import Chem
    off, buf = G["po"], G["pb"]
    for r in rows:
        s = bytes(buf[off[r]:off[r + 1]]).decode()
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        if hform_hash(heavy_formula(mol)) not in hf:
            continue
        if skeleton(s) not in sk:
            continue
        if metric_key(s) in keys:
            return int(r), float(G["pm"][r])
    return -1, np.nan


def work(task):
    mid, smi, targets = task
    keys, hf, ms, reason = T.truth_info(smi)
    sk = {skeleton(x) for x in smi.split(",") if x} - {None}
    out = dict(molecule_id=mid, r7=reason)
    if targets is None:          # panel 外 (std adduct 以外だけの構造)
        return out
    tgt = float(np.median(targets))
    out["target"] = tgt
    # 自前索引: target 窓 (本線と同じ median) と spectrum ごとの窓の和集合
    w_t = G["ix"].window(np.array([tgt]))
    h, _ = T.member(w_t, keys, hf, sk)
    out["own_in_target_win"] = h >= 0
    w_u = G["ix"].window(np.asarray(targets))
    h, _ = T.member(w_u, keys, hf, sk)
    out["own_in_union_win"] = h >= 0
    # 本線の pctier: target 窓 / 正解質量の窓
    r_t = pct_rows([tgt])
    out["pct_window_n"] = int(len(r_t))
    h, _ = pct_member(r_t, keys, hf, sk)
    out["pct_in_target_win"] = h >= 0
    if h < 0 and ms:
        h2, m2 = pct_member(pct_rows(sorted(ms)), keys, hf, sk)
        out["pct_in_truth_win"] = h2 >= 0
    else:
        out["pct_in_truth_win"] = h >= 0
    return out


def wide_search(ix, sub: pd.DataFrame) -> pd.DataFrame:
    """自前索引の全行から正解の hform を探す (質量を問わない)。骨格一致・key 一致・その行の質量。"""
    hf_of = {}
    for r in sub.itertuples():
        keys, hf, ms, _ = T.truth_info(r.smiles)
        hf_of[r.key] = (keys, hf, {skeleton(x) for x in r.smiles.split(",") if x} - {None})
    allhf = sorted({h for v in hf_of.values() for h in v[1]})
    hform = np.asarray(ix.hform)
    rows = np.where(np.isin(hform, allhf))[0]
    print(f"[wide] hform 一致 {len(rows):,} 行 (全 {len(hform):,})", flush=True)
    rh = hform[rows]
    res = []
    for k, (keys, hf, sk) in hf_of.items():
        cand = rows[np.isin(rh, list(hf))]
        n_sk, hit_m, sk_keys = 0, [], set()
        for rr, s in zip(cand, ix.smiles(cand)):
            if skeleton(s) not in sk:
                continue
            n_sk += 1
            mk = metric_key(s)
            if mk in keys:
                hit_m.append(float(ix.mass[rr]))
            else:
                sk_keys.add(mk)
        res.append(dict(key=k, wide_n_hform=int(len(cand)), wide_n_skel=n_sk, wide_key_hit=len(hit_m) > 0,
                        wide_hit_mass=min(hit_m) if hit_m else np.nan, wide_skel_other_keys=len(sk_keys)))
    return pd.DataFrame(res)


def read_mgf_meta(titles: set) -> pd.DataFrame:
    keep = ("TITLE", "PEPMASS", "ADDUCT", "COLLISION_ENERGIES", "PRECURSOR_PPM", "PUBCHEM_CID", "RTINSECONDS", "FORMULA")
    rows, cur = [], None
    with gzip.open(DATA / "external/enveda180/enveda-180.mgf.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("BEGIN IONS"):
                cur = {}
            elif line.startswith("END IONS"):
                if cur is not None and cur.get("TITLE") in titles:
                    rows.append(cur)
                cur = None
            elif cur is not None and "=" in line and not line[0].isdigit():
                k, v = line.rstrip("\n").split("=", 1)
                if k in keep:
                    cur[k] = v
    df = pd.DataFrame(rows)
    assert len(df) > 0, "mgf のメタが空"
    return df


def main():
    t0 = time.time()
    OUT_D.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    reach = pd.read_parquet(ROOT / "experiments/evidence/p028-g0/enveda180_pc_reach.parquet")
    assert len(reach) == 1616 and int(reach.in_window.sum()) == 1525, "pc_reach.json の既知値 (1525/1616) と合わない"
    rec = pd.read_parquet(DATA / "processed/p028/enveda180_records.parquet")
    tm_add = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-",
              "[M+CH2O2-H]-", "[M+Cl]-"}
    rest = rec[~rec.in_train & ~rec.in_msg & rec.key.notna() & rec.lic_ok & rec.adduct.isin(tm_add)]
    assert rest.key.nunique() == 1616
    smi = rest.drop_duplicates("key").set_index("key").smiles
    lib_n = rest.groupby("key").size().rename("lib_n_spec")
    lib_add = rest.groupby("key").adduct.apply(lambda s: ",".join(sorted(set(s)))).rename("lib_adducts")
    # panel (本線が見る spectrum)
    te = pd.concat([pd.read_parquet(PANELS / p / "test.parquet",
                                    columns=["molecule_id", "spectrum_id", "adduct", "precursor_mz", "collision_energy_ev"])
                    for p in ("e180_400", "e180_rest1172")])
    te["nm"] = neutral_mass(te.precursor_mz.to_numpy(), te.adduct)
    assert te.nm.notna().all()
    te["ce"] = [float(np.mean(x)) if x is not None and len(x) else np.nan for x in te.collision_energy_ev]
    mol = reach.copy()
    mol["molecule_id"] = "e180_" + mol.key
    mol["smiles"] = mol.key.map(smi)
    mol = mol.join(lib_n, on="key").join(lib_add, on="key")
    tg = te.groupby("molecule_id")
    panel = pd.DataFrame(dict(n_spec=tg.size(), adducts=tg.adduct.apply(lambda s: ",".join(sorted(set(s)))),
                              has_MH=tg.adduct.apply(lambda s: (s == "[M+H]+").any()),
                              ce_mean=tg.ce.mean(), ce_n=tg.ce.nunique(),
                              nm_spread_ppm=tg.nm.apply(lambda x: (x.max() - x.min()) / np.median(x) * 1e6)))
    mol = mol.join(panel, on="molecule_id")
    mol["in_panel"] = mol.n_spec.notna()
    assert int(mol.in_panel.sum()) == 1572
    nm_of = tg.nm.apply(np.asarray).to_dict()
    # 正解の中性質量 (索引と同じ規則)
    tasks = [(r.molecule_id, r.smiles, nm_of.get(r.molecule_id)) for r in mol.itertuples()]
    with ProcessPoolExecutor(W, initializer=init) as ex:
        res = pd.DataFrame(list(ex.map(work, tasks, chunksize=8)))
    print(f"[work] {len(res)} 分子 {time.time() - t0:.0f}s", flush=True)
    mol = mol.merge(res, on="molecule_id", how="left")
    from casmi.pubchem import process_smiles
    from rdkit import Chem
    tm, tq = [], []
    for s in mol.smiles:
        r = process_smiles(s)
        tm.append(r[2]); tq.append(Chem.GetFormalCharge(Chem.MolFromSmiles(s)))
    mol["truth_mass"] = tm
    mol["truth_charge_raw"] = tq
    mol["ppm"] = (mol.target - mol.truth_mass) / mol.truth_mass * 1e6
    # 自前索引の窓 (正解質量) で外れた分子: 質量を問わない探索
    ix = PubChemIndex(IDX_DIR)
    G["ix"] = T.G["ix"] = ix
    out_mask = ~mol.in_window
    ws = wide_search(ix, mol[out_mask][["key", "smiles"]])
    mol = mol.merge(ws, on="key", how="left")
    # MGF の PUBCHEM_CID・PRECURSOR_PPM
    meta = read_mgf_meta(set(rest.TITLE))
    meta = meta.merge(rest[["TITLE", "key"]], on="TITLE")
    meta["PRECURSOR_PPM"] = pd.to_numeric(meta.PRECURSOR_PPM, errors="coerce")
    meta["PUBCHEM_CID"] = pd.to_numeric(meta.PUBCHEM_CID, errors="coerce")
    cid_of = meta.groupby("key").PUBCHEM_CID.agg(lambda s: int(s.dropna().iloc[0]) if s.notna().any() else -1)
    mol["mgf_cid"] = mol.key.map(cid_of).fillna(-1).astype(int)
    std_meta = meta[meta.ADDUCT.isin(["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M+Na]+", "[M-H]-", "[M+K]+"])]
    mol["mgf_prec_ppm_med"] = mol.key.map(std_meta.groupby("key").PRECURSOR_PPM.median())
    cids = np.asarray(ix.cid)
    want = mol.loc[out_mask & (mol.mgf_cid > 0), "mgf_cid"].unique()
    present = set(cids[np.isin(cids, want)].tolist())
    mol["cid_in_own_idx"] = np.where(mol.mgf_cid > 0, mol.mgf_cid.isin(present), np.nan)
    mol.loc[~out_mask, "cid_in_own_idx"] = np.nan
    mol.to_parquet(OUT_D / "e180_window_per_mol.parquet")
    print(f"[done] {time.time() - t0:.0f}s → {OUT_D / 'e180_window_per_mol.parquet'}", flush=True)


if __name__ == "__main__":
    main()
