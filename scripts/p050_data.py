#!/usr/bin/env python3
"""PROP-050 §2.1: Enveda-180 Zenodo 版 (CC BY 4.0) から fine-tune の学習データと評価の追加 panel を組む。CPU のみ。

集合 (key = casmi.metric の metric key、p028 の enveda180_records.parquet で計算済みのもの):
  S1    train の fold 0-4 構造の posnon。NH4・Na・K は train の enveda-180 の行と (key・adduct が一致、precursor ±0.001・CE ±0.5・
        peak 数) で重複を除き、残った分だけ (H2O 型は train に 0 本なので全部)
  S2pos E180 の学習分 (e180_rest1172 − e180_400 の兄弟 [Murcko 骨格一致 or ECFP4 Tc ≥ 0.7]) の posnon / S2mh 同じ構造の [M+H]+
  JH2O  J-e180 panel の構造の [M-H2O+H]+ (train に無い spectrum、評価専用)
  IDMH / IDPOS  前処理の identity 用: train にも同じ spectrum がある MH 1,000 本と NH4・Na 各 300 本 (seed 50)
除外: J の metric key の全 spectrum (JH2O を除く)・e180_400 の構造・兄弟。posnon = [M-H2O+H]+・[M-2H2O+H]+ (mgf では [M-H4O2+H]+)・
  [M+NH4]+・[M+Na]+・[M+K]+
出力: data/processed/p050/zen_spectra.parquet (列 = test.parquet と同じ spectrum 列 + title・key・set・group_id・fold・train_row) /
      e180_learned.parquet・e180_siblings.parquet / experiments/evidence/p050-data/{data_meta.json, identity.json}
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p050_data.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from casmi.channels.pubfp import ADDUCT_IX, ce_value, instr_family, prep_peaks  # noqa: E402

MGF = ROOT / "data/external/enveda180/enveda-180.mgf.gz"
REC = ROOT / "data/processed/p028/enveda180_records.parquet"
SPLIT = ROOT / "data/processed/splits/split_v2"
PAN = ROOT / "data/processed/p033/panels"
OUT = ROOT / "data/processed/p050"
EV = ROOT / "experiments/evidence/p050-data"
ADD_FIX = {"[M-H4O2+H]+": "[M-2H2O+H]+", "[M+FA-H]-": "[M+CH2O2-H]-"}
POSN = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+"]
DUP_ADD = ["[M+NH4]+", "[M+Na]+", "[M+K]+", "[M+H]+"]   # train の enveda-180 に行がある型 (重複除去と identity の対)
SEED = 50


def siblings(e400: pd.DataFrame, rest: pd.DataFrame) -> pd.DataFrame:
    """rest の各構造が e180_400 の兄弟か (Murcko 骨格一致 or ECFP4 2048 Tc ≥ 0.7)。"""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def f(s):
        m = Chem.MolFromSmiles(s)
        assert m is not None, s
        return gen.GetFingerprint(m), MurckoScaffold.MurckoScaffoldSmiles(mol=m)

    A = [f(s) for s in e400.smiles]
    sa = {x[1] for x in A}
    fa = [x[0] for x in A]
    B = [f(s) for s in rest.smiles]
    tc = np.array([max(DataStructs.BulkTanimotoSimilarity(x[0], fa)) for x in B])
    sc = np.array([x[1] in sa for x in B])
    return rest.assign(tc400=tc, scaf400=sc, sib400=(tc >= 0.7) | sc)


def read_peaks(titles: set) -> dict:
    """mgf を 1 回 stream して、titles の spectrum の (header, mz, it) を返す。"""
    out, cur, mz, it = {}, None, [], []
    with gzip.open(MGF, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("BEGIN IONS"):
                cur, mz, it = {}, [], []
            elif line.startswith("END IONS"):
                if cur is not None and cur.get("TITLE") in titles:
                    out[cur["TITLE"]] = (cur, np.asarray(mz, np.float64), np.asarray(it, np.float64))
                cur = None
            elif cur is not None:
                if line[0].isdigit():
                    if cur.get("TITLE") in titles:
                        p = line.split()
                        mz.append(float(p[0]))
                        it.append(float(p[1]))
                elif "=" in line:
                    k, v = line.rstrip("\n").split("=", 1)
                    cur[k.upper()] = v
    return out


def ce_list(v) -> np.ndarray:
    """COLLISION_ENERGIES ("40" / "20,40,60" / 負イオンは "-40") → eV の配列 (train の collision_energy_ev は正の値)。"""
    xs = [abs(float(x)) for x in str(v).replace(";", ",").split(",") if x.strip() not in ("", "nan", "None")]
    return np.array(xs, np.float64)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    r = pd.read_parquet(REC, columns=["TITLE", "adduct", "smiles", "IONMODE", "key"])
    r["adduct"] = r["adduct"].replace(ADD_FIX)
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["normalized_smiles", "metric_key", "group_id", "fold"])
    gk = g.drop_duplicates("metric_key").set_index("metric_key")
    r["fold"] = gk["fold"].reindex(r["key"]).to_numpy()
    r["group_id"] = gk["group_id"].reindex(r["key"]).to_numpy()
    jkeys = set(g.loc[g.fold == "J", "metric_key"])
    assert len(jkeys) > 0
    pan = pd.read_parquet(SPLIT / "panels.parquet", columns=["molecule_id", "panel", "group_id", "truth_smiles"])
    je180 = pan[pan.panel == "J-e180"]

    # E180 の学習分 (論点 3)
    e400 = pd.read_parquet(PAN / "e180_400/truth.parquet")
    rest = pd.read_parquet(PAN / "e180_rest1172/truth.parquet")
    sib = siblings(e400, rest)
    learned = sib[~sib.sib400][["key", "smiles", "molecule_id", "tc400"]].reset_index(drop=True)
    assert not set(learned.key) & set(e400.key) and not set(learned.key) & jkeys
    sib.to_parquet(OUT / "e180_siblings.parquet", index=False)
    learned.to_parquet(OUT / "e180_learned.parquet", index=False)
    print(f"[p050 data] E180 学習分 {len(learned)} / 兄弟 {int(sib.sib400.sum())} {time.time()-t0:.0f}s", flush=True)

    is_tr = r["fold"].isin(list("01234"))
    sets = {}
    sets["S1"] = r[is_tr & r.adduct.isin(POSN)]
    sets["S2pos"] = r[r.key.isin(learned.key) & r.adduct.isin(POSN)]
    sets["S2mh"] = r[r.key.isin(learned.key) & (r.adduct == "[M+H]+")]
    jh = r[r.key.isin(jkeys) & (r.adduct == "[M-H2O+H]+")]
    sets["JH2O"] = jh[jh.group_id.isin(je180.group_id)]
    mh_tr = r[is_tr & (r.adduct == "[M+H]+")]
    sets["IDMH"] = mh_tr.iloc[np.sort(rng.choice(len(mh_tr), 1000, replace=False))]
    for k, v in sets.items():
        assert len(v) > 0, f"{k} が 0 件"
    want = set().union(*[set(v.TITLE) for v in sets.values()])
    print(f"[p050 data] 候補 { {k: len(v) for k, v in sets.items()} } → mgf を読む {time.time()-t0:.0f}s", flush=True)
    P = read_peaks(want)
    assert len(P) == len(want), (len(P), len(want))
    print(f"[p050 data] peak 読み込み {len(P)} {time.time()-t0:.0f}s", flush=True)

    def row(title, set_name, key, fold, gid):
        h, mz, it = P[title]
        ad = ADD_FIX.get(h.get("ADDUCT", ""), h.get("ADDUCT", ""))
        assert len(mz) > 0 and it.max() > 0, title
        return dict(title=title, set=set_name, key=key, fold=fold, group_id=gid, ms2_mzs=mz, ms2_normalized_intensities=it / it.max(),
                    precursor_mz=float(h["PEPMASS"].split()[0]), adduct=ad, instrument_type="timsTOF",
                    collision_energy_ev=ce_list(h.get("COLLISION_ENERGIES", "")),
                    ionization_mode="positive" if "Positive" in h.get("IONMODE", "") else "negative", num_peaks=len(mz))

    rows = [row(x.TITLE, k, x.key, x.fold, x.group_id) for k, v in sets.items() for x in v.itertuples()]
    Z = pd.DataFrame(rows)

    # train の enveda-180 の行との突き合わせ (重複除去と identity の対)
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "ingest_lib", "normalized_smiles", "adduct", "precursor_mz", "num_peaks", "collision_energy_ev"])
    tm = meta[(meta.ingest_lib == "enveda-180") & meta.adduct.isin(DUP_ADD)].copy()
    tm["key"] = g.drop_duplicates("normalized_smiles").set_index("normalized_smiles")["metric_key"].reindex(tm.normalized_smiles).to_numpy()
    tm["ce"] = [ce_value(v) for v in tm.collision_energy_ev]
    tg = {k: v for k, v in tm.groupby(["key", "adduct"])}
    Z["ce"] = [ce_value(v) for v in Z.collision_energy_ev]
    tr_row = []
    for x in Z.itertuples():
        c = tg.get((x.key, x.adduct))
        hit = -1
        if c is not None:
            m = c[(np.abs(c.precursor_mz.to_numpy() - x.precursor_mz) <= 1e-3) & (np.abs(c.ce.to_numpy() - x.ce) <= 0.5)
                  & (c.num_peaks.to_numpy() == x.num_peaks)]
            if len(m):
                hit = int(m.row.iloc[0])
        tr_row.append(hit)
    Z["train_row"] = tr_row
    dup = (Z.set == "S1") & (Z.train_row >= 0)
    dup_stats = Z[Z.set == "S1"].assign(dup=dup[Z.set == "S1"]).groupby("adduct").dup.agg(["sum", "size"]).rename(
        columns={"sum": "removed", "size": "n"}).assign(kept=lambda d: d.n - d.removed)
    print("[p050 data] S1 の重複除去\n", dup_stats, flush=True)
    assert (dup_stats.loc[dup_stats.index.isin(["[M-H2O+H]+", "[M-2H2O+H]+"]), "removed"] == 0).all(), "H2O 型は train に無いはず"
    # identity の対: S1 で重複と分かった NH4・Na 各 300 本 + IDMH (train にある MH)
    idpos = []
    for ad in ("[M+NH4]+", "[M+Na]+"):
        cand = np.nonzero((dup & (Z.adduct == ad)).to_numpy())[0]
        idpos += sorted(rng.choice(cand, min(300, len(cand)), replace=False).tolist())
    Z.loc[Z.index[idpos], "id_pos"] = True
    Z["id_pos"] = Z["id_pos"].fillna(False).astype(bool)
    Z = Z[~dup | Z.id_pos].copy()
    Z.loc[Z.id_pos, "set"] = "IDPOS"
    assert not Z[Z.set.isin(["S1", "S2pos", "S2mh"])].key.isin(jkeys).any(), "学習に J の key が入っている"
    assert not Z[Z.set.isin(["S1", "S2pos", "S2mh"])].key.isin(set(e400.key)).any(), "学習に e180_400 が入っている"
    Z.drop(columns=["ce", "id_pos"]).to_parquet(OUT / "zen_spectra.parquet", index=False)

    # 前処理の identity (自前の prep vs pp_pub の行)
    z = np.load(ROOT / "data/processed/p008/pp_pub.npz")
    pp = {k: z[k] for k in ("mz", "it", "off", "prec", "ad", "ins", "ce", "mode")}   # npz は添字ごとに読み直すので先に展開
    off = pp["off"]
    res = {}
    for name in ("IDMH", "IDPOS"):
        q = Z[Z.set == name]
        ok, n_match = [], 0
        for x in q.itertuples():
            if x.train_row < 0:
                continue
            n_match += 1
            a, b = prep_peaks(x.ms2_mzs, x.ms2_normalized_intensities, float(x.precursor_mz))
            tr = x.train_row
            ta, tb = pp["mz"][off[tr]:off[tr + 1]], pp["it"][off[tr]:off[tr + 1]]
            same = (len(a) == len(ta) and np.allclose(a, ta, atol=1e-4) and np.allclose(b, tb, rtol=1e-3, atol=1e-5)
                    and abs(float(pp["prec"][tr]) - x.precursor_mz) <= 1e-3 and int(pp["ad"][tr]) == ADDUCT_IX.get(x.adduct, -9)
                    and int(pp["ins"][tr]) == instr_family(x.instrument_type)
                    and abs(float(pp["ce"][tr]) - ce_value(x.collision_energy_ev)) <= 0.5
                    and float(pp["mode"][tr]) == (1.0 if x.ionization_mode == "positive" else -1.0))
            ok.append(same)
        res[name] = dict(n=len(q), n_matched=n_match, frac_identical=float(np.mean(ok)) if ok else float("nan"))
    # H2O 型 20 本: adduct の index・prec・CE の目視用の値
    h2o = Z[(Z.set == "S1") & (Z.adduct == "[M-H2O+H]+")].iloc[:20]
    res["H2O_check"] = [dict(title=x.title, adduct=x.adduct, ad_ix=ADDUCT_IX.get(x.adduct, -1), prec=x.precursor_mz,
                             ce=ce_value(x.collision_energy_ev), n_peaks=x.num_peaks) for x in h2o.itertuples()]
    assert all(c["ad_ix"] == ADDUCT_IX["[M-H2O+H]+"] for c in res["H2O_check"])
    json.dump(res, open(EV / "identity.json", "w"), indent=1)
    print("[p050 data] identity", {k: v for k, v in res.items() if k != "H2O_check"}, flush=True)
    for name in ("IDMH", "IDPOS"):
        assert res[name]["n_matched"] >= 0.9 * res[name]["n"], f"{name}: train の行と突き合わない ({res[name]})"
        assert res[name]["frac_identical"] >= 0.99, f"{name}: 前処理の identity < 0.99 ({res[name]})"

    cnt = Z.groupby(["set", "adduct"]).agg(n=("title", "size"), n_struct=("key", "nunique")).reset_index()
    meta_out = dict(counts=cnt.to_dict("records"), s1_dedup=dup_stats.reset_index().to_dict("records"),
                    n_learned=len(learned), n_siblings=int(sib.sib400.sum()), n_jh2o_struct=int(Z[Z.set == "JH2O"].key.nunique()),
                    secs=round(time.time() - t0))
    json.dump(meta_out, open(EV / "data_meta.json", "w"), indent=1, default=str)
    print(cnt.to_string(), flush=True)
    print(f"[p050 data] DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
