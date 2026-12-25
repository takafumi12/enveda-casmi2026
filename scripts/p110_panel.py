"""PROP-110 段 0c: MM2 の class 1 型 panel を固定する (split id `mm2_split_v1`) + G0-4 (分子数と MDE)。
候補構造 = train にあり・J と H に無く・train 重複でない spectrum (p110_g0 の dup_rule が偽) が 1 本以上 (adduct は全部 test の 10 種)。
兄弟の塊 = ECFP4 2048 の Tc ≥ 0.85 の union-find ∪ split_v2 の group_id。塊ごとに seed 20261028 で A/B に分け、
大きい塊から順に分子数の少ない側へ割る (同じ大きさの中の順は seed で混ぜる)。
1 分子 = 1 構造。spectrum の本数は J-np の 1 分子あたりの本数 (panels.parquet n_spectra) から seed 固定で引き、
持っている本数で頭打ち (上限 8 を超える引きは無い: J-np の最大を記録)。本数の中の選びも seed 固定。
装置は `QTOF` に写す (論点 3)。tims300 = A から seed 固定の 300 分子、装置を `timsTOF` に。
MM2-jnp = J-np と同じ構造 (J 層 np) の MM2 の非重複 spectrum、同じ本数の引き。
出力 (git 外): data/processed/p110/mm2_split_v1.parquet、data/processed/p110/panels/{mm2a,mm2a_tims300,mm2jnp,idt30}/{test,truth}.parquet
集計: experiments/evidence/p110-g0/g0_panel.json (sha256・塊・G0-4)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p110_panel.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.path.realpath(ROOT / "data"))
P = D / "processed"
OUTD = P / "p110"
EV = ROOT / "experiments/evidence/p110-g0"
SEED = 20261028
SPLIT_ID = "mm2_split_v1"
sys.path.insert(0, str(ROOT / "src"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fps(smiles):
    from rdkit import Chem, DataStructs  # noqa: F401
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        assert m is not None, s
        out.append(gen.GetFingerprint(m))
    return out


def clusters(keys, smiles, group_ids):
    from rdkit import DataStructs
    n = len(keys)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def u(a, b):
        a, b = f(a), f(b)
        if a != b:
            par[max(a, b)] = min(a, b)

    fp = fps(smiles)
    n_edge = 0
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fp[i], fp[i + 1:])
        for j, s in enumerate(sims):
            if s >= 0.85:
                u(i, i + 1 + j); n_edge += 1
    first = {}
    for i, gid in enumerate(group_ids):
        if gid in first:
            u(i, first[gid])
        else:
            first[gid] = i
    return np.array([f(i) for i in range(n)]), n_edge


REF_COMP = P / "p093/diag/jnp_c1/comp"
TRAIN_FULL = D / "raw/train.parquet"


def write_comp(name, mol, spec, instr, library, extra=None):
    """mol: molecule_id, key, smiles / spec: molecule_id と spectrum の列。test.parquet は jnp_c1 の comp と同じ 12 列・同じ型。
    instr=None なら spec の instrument_type をそのまま。library = engine の照合先 (comp の train.parquet に symlink)"""
    od = OUTD / "panels" / name
    od.mkdir(parents=True, exist_ok=True)
    ces = [np.atleast_1d(np.asarray(c, float)) for c in spec.collision_energy_ev]
    t = pd.DataFrame(dict(
        molecule_id=spec.molecule_id.astype(str).values,
        spectrum_id=spec.spectrum_id.astype(str).values,
        ms2_mzs=[np.asarray(x, float) for x in spec.ms2_mzs],
        ms2_normalized_intensities=[np.asarray(x, float) for x in spec.ms2_normalized_intensities],
        base_peak_intensity=(spec.base_peak_intensity.astype(float).values if "base_peak_intensity" in spec else 1.0e4),
        adduct=spec.adduct.astype(str).values,
        ionization_mode=spec.ionization_mode.astype(str).values,
        instrument_type=(spec.instrument_type.astype(str).values if instr is None else instr),
        precursor_mz=spec.precursor_mz.astype(float).values,
        collision_energy_ev=ces,
        collision_energy_orig=(spec.collision_energy_orig.astype(str).values if "collision_energy_orig" in spec
                               else [";".join(f"{v:g}" for v in c) for c in ces]),
        collision_energy_orig_units=(spec.collision_energy_orig_units.astype(str).values if "collision_energy_orig_units" in spec else "eV"),
    ))
    ref = pd.read_parquet(REF_COMP / "test.parquet")
    assert list(t.columns) == list(ref.columns), (t.columns, ref.columns)
    assert all(str(t[c].dtype) == str(ref[c].dtype) for c in t.columns), [(c, t[c].dtype, ref[c].dtype) for c in t.columns]
    tr = mol[["molecule_id", "smiles", "key"]].reset_index(drop=True)
    assert set(t.molecule_id) == set(tr.molecule_id) and t.molecule_id.notna().all()
    assert all(len(x) > 0 for x in t.ms2_mzs) and t.spectrum_id.is_unique
    t.to_parquet(od / "test.parquet", index=False)
    tr.to_parquet(od / "truth.parquet", index=False)
    pd.DataFrame(dict(molecule_id=tr.molecule_id, smiles=";".join(["CCO"] * 25))).to_csv(od / "sample_submission.csv", index=False)
    lp = od / "train.parquet"
    if lp.is_symlink() or lp.exists():
        lp.unlink()
    os.symlink(Path(library).resolve(), lp)
    r = dict(n_mol=len(tr), n_spec=len(t), instr=vc(t.instrument_type), n_neg_spec=int((t.ionization_mode == "negative").sum()),
             library=str(Path(library).resolve()), test_sha256=sha(od / "test.parquet"), truth_sha256=sha(od / "truth.parquet"))
    if extra:
        r.update(extra)
    return r


def vc(s, k=12):
    return {str(a): int(b) for a, b in pd.Series(s).value_counts().head(k).items()}


def draw_spectra(mol, keep, nd, rng, prefix):
    """各分子に J-np の本数の分布から本数を引き、その構造の非重複 spectrum から選ぶ。"""
    rows, k_draw, k_used = [], [], []
    by = {k: x for k, x in keep.groupby("key")}
    for i, k in enumerate(mol.key):
        x = by[k]
        kk = int(rng.choice(nd))
        use = min(kk, len(x))
        pick = x.iloc[np.sort(rng.choice(len(x), use, replace=False))].copy()
        pick["molecule_id"] = mol.molecule_id.iat[i]
        rows.append(pick); k_draw.append(kk); k_used.append(use)
    s = pd.concat(rows, ignore_index=True)
    return s, np.array(k_draw), np.array(k_used)


def main():
    rng = np.random.default_rng(SEED)
    sp = pd.read_parquet(OUTD / "mm2_spec.parquet")
    pk = pd.read_parquet(D / "external/open_msms/public_spectra.parquet",
                         columns=["ms2_mzs", "ms2_normalized_intensities"]).iloc[sp.ri.values]
    sp["ms2_mzs"] = pk.ms2_mzs.values; sp["ms2_normalized_intensities"] = pk.ms2_normalized_intensities.values
    sp["spectrum_id"] = 90_000_000 + sp.ri.astype("int64")  # train の row (≤ 2.54M) と重ならない
    keep_all = sp[sp.in_train & ~sp.dup_rule].copy()
    g = pd.read_parquet(P / "splits/split_v2/groups.parquet", columns=["metric_key", "normalized_smiles", "group_id", "fold", "j_layer"])
    g = g.dropna(subset=["metric_key"]).drop_duplicates("metric_key").set_index("metric_key")
    keep = keep_all[~keep_all.in_J & ~keep_all.in_H]
    st = pd.read_parquet(OUTD / "mm2_struct.parquet")
    keys = sorted(keep.key.unique())
    assert len(keys) == len(st) and len(keys) >= 1200, (len(keys), len(st))
    smi = [g.at[k, "normalized_smiles"] for k in keys]
    gid = [g.at[k, "group_id"] for k in keys]
    root, n_edge = clusters(keys, smi, gid)
    cl = pd.DataFrame(dict(key=keys, smiles=smi, group_id=gid, cluster=root))
    sz = cl.cluster.value_counts()
    order = list(sz.index)
    # 同じ大きさの中は seed で混ぜる
    tie = {c: rng.random() for c in order}
    order.sort(key=lambda c: (-sz[c], tie[c]))
    na = nb = 0; side = {}
    for c in order:
        if na <= nb:
            side[c] = "A"; na += sz[c]
        else:
            side[c] = "B"; nb += sz[c]
    cl["half"] = cl.cluster.map(side)
    cl["split_id"] = SPLIT_ID
    cl = cl.merge(st[["key", "elem", "np_score", "pop"]], on="key", how="left")
    cl.to_parquet(OUTD / f"{SPLIT_ID}.parquet", index=False)

    pan = pd.read_parquet(P / "splits/split_v2/panels.parquet", columns=["panel", "n_spectra"])
    nd = pan.loc[pan.panel == "J-np", "n_spectra"].astype(int).values
    assert len(nd) == 250

    # --- MM2-A ---
    A = cl[cl.half == "A"].sort_values("key").reset_index(drop=True)
    A["molecule_id"] = [f"M2A_{i:05d}" for i in range(len(A))]
    sA, kd, ku = draw_spectra(A, keep, nd, rng, "M2A")
    meta = dict(k_draw_q=dict(pd.Series(kd).describe().round(3)), k_used_mean=round(float(ku.mean()), 3),
                k_capped_frac=round(float((ku < kd).mean()), 3), jnp_nspec_max=int(nd.max()))
    res = {"mm2a": write_comp("mm2a", A, sA, "QTOF", TRAIN_FULL, meta)}
    # 分子ごとの層の表 (git 外)
    A_layers = A[["molecule_id", "key", "cluster", "elem", "np_score", "pop"]].copy()
    A_layers["n_spec_used"] = ku
    A_layers.to_parquet(OUTD / "mm2a_layers.parquet", index=False)
    # --- tims300 (A の seed 固定 300 分子、同じ spectrum) ---
    t300 = np.sort(rng.choice(len(A), 300, replace=False))
    A3 = A.iloc[t300]
    s3 = sA[sA.molecule_id.isin(set(A3.molecule_id))]
    res["mm2a_tims300"] = write_comp("mm2a_tims300", A3, s3, "timsTOF", TRAIN_FULL)
    res["mm2a_qtof300"] = write_comp("mm2a_qtof300", A3, s3, "QTOF", TRAIN_FULL)
    # --- identity 用 30 分子 (A から、負イオン・3 本以上を必ず含む) ---
    neg = set(sA.loc[sA.ionization_mode == "negative", "molecule_id"])
    many = set(A.molecule_id[ku >= 3])
    pool_ids = list(A.molecule_id)
    pick = list(rng.choice(sorted(neg - many), 5, replace=False)) + list(rng.choice(sorted(many - neg), 5, replace=False)) \
        + list(rng.choice(sorted(neg & many), 5, replace=False))
    rest = [m for m in pool_ids if m not in set(pick)]
    pick += list(rng.choice(rest, 15, replace=False))
    Ai = A[A.molecule_id.isin(set(pick))]
    res["idt30"] = write_comp("idt30", Ai, sA[sA.molecule_id.isin(set(pick))], "QTOF", TRAIN_FULL)
    # --- identity (b) 用: mb116 の 30 分子 (負イオン・3 本以上を含む) を書き出し関数で書き直す (保存物 = P・repro・δ の mb116 の list)
    mt = pd.read_parquet(P / "p033/panels/mb116/test.parquet"); mtr = pd.read_parquet(P / "p033/panels/mb116/truth.parquet")
    nm = mt.groupby("molecule_id").size(); negm = set(mt.loc[mt.ionization_mode == "negative", "molecule_id"])
    ids = sorted(nm.index); r2 = np.random.default_rng(SEED + 1)
    pk2 = list(r2.choice(sorted(negm & set(nm.index[nm >= 3])), 10, replace=False))
    pk2 += list(r2.choice(sorted(set(ids) - set(pk2)), 20, replace=False))
    mtr = mtr[mtr.molecule_id.isin(set(pk2))].copy()
    if "key" not in mtr:
        from casmi.metric import metric_key
        mtr["key"] = [metric_key(x) for x in mtr.smiles]
    res["idt_mb30"] = write_comp("idt_mb30", mtr, mt[mt.molecule_id.isin(set(pk2))], None, P / "p033/panels/mb116/train.parquet",
                                 dict(n_neg_mol=len(set(pk2) & negm)))
    # --- MM2-jnp (J-np と同じ構造) ---
    jn = keep_all[keep_all.in_J].copy()
    jn = jn[jn.key.map(lambda k: g.at[k, "j_layer"] if k in g.index else None) == "np"]
    jk = sorted(jn.key.unique())
    J = pd.DataFrame(dict(key=jk, smiles=[g.at[k, "normalized_smiles"] for k in jk]))
    J["molecule_id"] = [f"M2J_{i:03d}" for i in range(len(J))]
    sJ, kdj, kuj = draw_spectra(J, jn, nd, rng, "M2J")
    res["mm2jnp"] = write_comp("mm2jnp", J, sJ, "QTOF", REF_COMP / "train.parquet", dict(k_used_mean=round(float(kuj.mean()), 3)))
    # 同じ構造の jnp_c1 の分子 (提出版 δ の相手を走らせる、P は p096/c1/none の保存物)
    jt = pd.read_parquet(REF_COMP / "test.parquet"); jtr = pd.read_parquet(REF_COMP / "truth.parquet")
    jtr = jtr[jtr.key.isin(set(J.key))]
    res["jnpc1_68"] = write_comp("jnpc1_68", jtr, jt[jt.molecule_id.isin(set(jtr.molecule_id))], None, REF_COMP / "train.parquet",
                                 dict(n_struct_match=int(len(jtr))))

    # --- G0-4: n と MDE80 (塊単位の設計効果) ---
    def deff(ids_cluster):
        m = pd.Series(ids_cluster).value_counts()
        return float((m ** 2).sum() / m.sum())  # 相関 1 の上限の設計効果 (塊の中で差が全く同じとき)
    tA = A[A.elem == "CHNO"]
    g04 = {}
    for nm, x in [("A_all", A), ("A_testtype_CHNO", tA), ("A_testtype_CHNO_np0", tA[tA.np_score >= 0])]:
        n = len(x); de = deff(x.cluster)
        g04[nm] = dict(n=n, n_cluster=int(x.cluster.nunique()), deff_upper=round(de, 3),
                       **{f"mde80_sd{sd}": round(2.8 * sd / np.sqrt(n), 4) for sd in (0.21, 0.31)},
                       **{f"mde80_sd{sd}_deffupper": round(2.8 * sd / np.sqrt(n / de), 4) for sd in (0.21, 0.31)})
    out = dict(split_id=SPLIT_ID, seed=SEED, n_struct=len(cl), n_cluster=int(cl.cluster.nunique()), n_edge_tc085=n_edge,
               max_cluster=int(sz.max()), cluster_size=vc(sz, 10), half=vc(cl.half),
               split_sha256=sha(OUTD / f"{SPLIT_ID}.parquet"), panels=res, G0_4=g04,
               G0_4_rule=dict(A_mde80_sd031=g04["A_all"]["mde80_sd0.31"],
                              A_switch_to_all=bool(len(A) < 600 or g04["A_all"]["mde80_sd0.31"] > 0.035),
                              testtype_sign_only=bool(g04["A_testtype_CHNO"]["mde80_sd0.31"] > 0.04)))
    json.dump(out, open(EV / "g0_panel.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
