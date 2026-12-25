"""PROP-067: GLACIER の fine-tune の学習データを選ぶ (規則は PROP-067 §2.1、数える前に固定)。.venv (rdkit 2026.3.3) で動かす。

層 (どれも split_v2 の J 以外・label_conflict でない・CE 1 本・J の兄弟でない構造):
  E  = enveda-180 [M+H]+ (timsTOF)、構造あたり 1 本 (seed 0)
  O  = 他ライブラリ [M+H]+、装置 family 1/2 (gl_runner.instr_family)、CE ≥ 5、MSG と同じ spectrum を除く、構造あたり 3 本 (NP 6 本)
  Na = [M+Na]+ (副 arm F25Na だけ)、enveda-180 は構造あたり 1 本・他は O と同じ規則
  M  = MassSpecGym simulation_challenge の train (replay) / val (検証) / test (ms-pred の test 枠、判定に使わない 500 本)
検証 = E・O・Na の group の 3% (group_id の md5、seed 0 と同じ扱い) + M の val。
J の兄弟 = split_v2 の J の group の構造 (全 J) のどれかと ECFP4 2048 の Tanimoto ≥ 0.7。
学習の decoy 表 = pool_v1 の J 以外のうち key の md5 の末尾 bit が 0 (偶)。評価の decoy は奇 (p067 の評価で作る)。

出力: data/processed/p067/sel.parquet (選んだ行)・decoy_train.parquet・msg.parquet / evidence experiments/evidence/p067-data/counts.json
実行: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p067_data.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

SPLIT = ROOT / "data/processed/splits/split_v2"
OUT = ROOT / "data/processed/p067"
EV = ROOT / "experiments/evidence/p067-data"
MSG_TSV = ROOT / "data/external/massspecgym/MassSpecGym.tsv"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
SIB_TAU = 0.7
NP_TAU = 0.48
DUP_COS = 0.95
VAL_FRAC = 0.03
SEED = 0


def instr_family(s):
    """= gl_runner.instr_family (0 timsTOF, 1 Orbitrap/FT, 2 TOF, 3 IT, 4 QQQ, 5 other)。攻めの推論と同じ規則の写し。"""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 5
    t = str(s).lower()
    if 'timstof' in t: return 0
    if 'orbitrap' in t or 'qft' in t or 'ftms' in t or 'hybrid ft' in t or 'itft' in t or 'exactive' in t or 'ft-icr' in t or 'fticr' in t: return 1
    if 'tof' in t: return 2
    if 'trap' in t or 'qit' in t or 'lit' in t: return 3
    if 'qq' in t or 'quattro' in t or 'triple' in t: return 4
    return 5


def h01(x) -> float:
    """文字列の md5 → [0, 1) (seed に依らない決定的な抽選)。"""
    return int(hashlib.md5(str(x).encode()).hexdigest()[:12], 16) / 16 ** 12


_GEN = None


def _fp(smi):
    global _GEN
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return None if m is None else DataStructs.BitVectToText(_GEN.GetFingerprint(m))


_LIB = {}


def _init(lib_bits):
    _LIB["lib"] = [DataStructs.CreateFromBitString(b) for b in lib_bits]


def _maxsim_w(q):
    if q is None:
        return np.nan
    return float(max(DataStructs.BulkTanimotoSimilarity(DataStructs.CreateFromBitString(q), _LIB["lib"])))


def _key_w(smi):
    try:
        return metric_key(smi)
    except Exception:
        return None


def _vec(mz, it):
    b = np.round(np.asarray(mz, float) * 100).astype(np.int64)
    v = pd.Series(np.asarray(it, float)).groupby(b).sum()
    n = np.sqrt((v.values ** 2).sum())
    return dict(zip(v.index, v.values / n)) if n > 0 else {}


def _dup_w(args):
    """(row の peak, 同じ構造の MSG の peak 群) → 最大 cosine (0.01 Da bin)。"""
    (mz, it), others = args
    a = _vec(mz, it)
    best = 0.0
    for omz, oit in others:
        b = _vec(omz, oit)
        best = max(best, sum(v * b.get(k, 0.0) for k, v in a.items()))
    return best


def read_peaks(rows):
    """train.parquet の行位置 → (mz, it)。"""
    tbl = pq.read_table(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities"])
    sub = tbl.take(np.asarray(rows, np.int64))
    mz = sub.column("ms2_mzs").to_pylist()
    it = sub.column("ms2_normalized_intensities").to_pylist()
    return {int(r): (np.asarray(a, float), np.asarray(b, float)) for r, a, b in zip(rows, mz, it)}


def cap(d, seed_tag):
    """構造 (group) ごとに上限本数 (E 1 本 / 他 3 本・NP 6 本) まで、md5 の順で決定的に選ぶ。"""
    d = d.assign(_o=[h01(f"{seed_tag}:{SEED}:{r}") for r in d.row])
    d = d.sort_values(["group_id", "_o"])
    d["_k"] = d.groupby("group_id").cumcount()
    n = np.where(d.is_e, 1, np.where(d.np_score.fillna(-9).ge(NP_TAU), 6, 3))
    return d[d._k.to_numpy() < n].drop(columns=["_o", "_k"])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    cnt = {}
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet",
                           columns=["row", "ingest_lib", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev",
                                    "normalized_smiles", "inchikey", "molecular_formula", "precursor_mz"])
    rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["row", "group_id", "fold", "label_conflict"])
    assert len(meta) == len(rows) and (meta.row.values == rows.row.values).all(), "train_meta と rows の行がずれている"
    d = pd.concat([meta, rows[["group_id", "fold", "label_conflict"]]], axis=1)
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "normalized_smiles", "np_score", "fold"])
    g1 = groups.groupby("group_id", as_index=False).agg(metric_key=("metric_key", "first"), gsmi=("normalized_smiles", "first"),
                                                        np_score=("np_score", "first"), gfold=("fold", "first"))
    d = d.merge(g1[["group_id", "metric_key", "np_score"]], on="group_id", how="left")
    d["ce1"] = d.collision_energy_ev.map(lambda x: float(x[0]) if x is not None and len(x) == 1 else np.nan)
    d["fam"] = d.instrument_type.map(instr_family)
    base = d[d.fold.ne("J") & ~d.label_conflict & d.ce1.notna() & d.adduct.isin(["[M+H]+", "[M+Na]+"])
             & d.ingest_lib.ne("enveda-np-examples")].copy()
    base["is_e"] = base.ingest_lib.eq("enveda-180")
    base = base[base.is_e | (base.fam.isin([1, 2]) & (base.ce1 >= 5))]
    cnt["base_rows"] = {f"{'E' if e else 'O'}{a}": int(n) for (e, a), n in base.groupby(["is_e", "adduct"]).size().items()}

    # J の兄弟 (全 J の group の構造に対して)
    jsmi = g1[g1.gfold.eq("J")].gsmi.dropna().tolist()
    assert len(jsmi) > 3000, f"J の構造が少なすぎる: {len(jsmi)}"
    cand_g = g1[g1.group_id.isin(set(base.group_id))][["group_id", "gsmi"]]
    print(f"[p067] J {len(jsmi)} / 学習候補の構造 {len(cand_g)} の FP", flush=True)
    with Pool(WORKERS) as p:
        jfp = [f for f in p.map(_fp, jsmi, chunksize=200) if f is not None]
        cfp = p.map(_fp, cand_g.gsmi.tolist(), chunksize=500)
    with Pool(WORKERS, initializer=_init, initargs=(jfp,)) as p:
        cand_g["maxsim_j"] = p.map(_maxsim_w, cfp, chunksize=200)
    assert cand_g.maxsim_j.notna().mean() > 0.99, "FP が作れない構造が多すぎる"
    sib = set(cand_g[cand_g.maxsim_j >= SIB_TAU].group_id)
    cnt["j_sibling_groups"] = len(sib)
    cnt["j_sibling_rows"] = int(base.group_id.isin(sib).sum())
    base = base[~base.group_id.isin(sib)]
    assert not base.fold.eq("J").any()

    # MassSpecGym
    msg = pd.read_csv(MSG_TSV, sep="\t", usecols=["identifier", "mzs", "intensities", "smiles", "inchikey", "formula", "precursor_mz",
                                                 "adduct", "instrument_type", "collision_energy", "fold", "simulation_challenge"])
    msg = msg[msg.simulation_challenge.astype(str).str.lower().isin(["true", "1"]) & pd.to_numeric(msg.collision_energy, errors="coerce").notna()]
    mk = pd.read_parquet(ROOT / "data/processed/p003/msg_keys.parquet").drop_duplicates("smiles").set_index("smiles").key
    msg["key"] = msg.smiles.map(mk)
    miss = msg.key.isna()
    if miss.any():
        with Pool(WORKERS) as p:
            msg.loc[miss, "key"] = p.map(_key_w, msg.loc[miss, "smiles"].tolist(), chunksize=200)
    assert msg.key.notna().mean() > 0.99, "MSG の key が作れない行が多い"
    cnt["msg"] = {f: int(n) for f, n in msg.fold.value_counts().items()}
    cnt["msg_adducts"] = {a: int(n) for a, n in msg.adduct.value_counts().items()}

    # O・Na の非 E で、MSG と同じ構造の行 → MSG と同じ spectrum なら落とす
    msg_peaks = {}
    for k, mz, it in zip(msg.key, msg.mzs, msg.intensities):
        msg_peaks.setdefault(k, []).append((np.array(mz.split(","), float), np.array(it.split(","), float)))
    chk = base[~base.is_e & base.metric_key.isin(msg_peaks)]
    print(f"[p067] MSG と同じ構造の O/Na 行 {len(chk)} の重複を調べる", flush=True)
    pk = read_peaks(chk.row.tolist())
    with Pool(WORKERS) as p:
        cos = p.map(_dup_w, [(pk[r], msg_peaks[k]) for r, k in zip(chk.row, chk.metric_key)], chunksize=200)
    dup = set(chk.row[np.asarray(cos) >= DUP_COS])
    cnt["msg_dup_checked"] = len(chk)
    cnt["msg_dup_dropped"] = len(dup)
    base = base[~base.row.isin(dup)]

    # 構造あたりの本数
    sel = []
    for (e, a), g in base.groupby(["is_e", "adduct"]):
        layer = ("E" if e else "O") if a == "[M+H]+" else "Na"
        s = cap(g, f"{layer}{int(e)}")
        sel.append(s.assign(layer=layer))
    sel = pd.concat(sel, ignore_index=True)
    sel["val"] = [h01(f"val:{SEED}:{g}") < VAL_FRAC for g in sel.group_id]
    sel["instr_tok"] = np.where(sel.fam.eq(1), "Orbitrap", "QTOF")
    sel["np"] = sel.np_score.ge(NP_TAU)
    cnt["selected"] = {f"{l}{'_val' if v else ''}": int(n) for (l, v), n in sel.groupby(["layer", "val"]).size().items()}
    cnt["selected_struct"] = {l: int(g.group_id.nunique()) for l, g in sel.groupby("layer")}
    cnt["np_share_rows"] = {l: round(float(g.np.mean()), 4) for l, g in sel.groupby("layer")}
    cnt["instr_tok"] = {f"{l}:{t}": int(n) for (l, t), n in sel.groupby(["layer", "instr_tok"]).size().items()}
    cnt["libs_O"] = {k: int(v) for k, v in sel[sel.layer == "O"].ingest_lib.value_counts().items()}
    assert len(set(sel.group_id) & set(g1[g1.gfold.eq("J")].group_id)) == 0, "J の group が学習に入っている"
    assert sel.row.is_unique
    sel.drop(columns=["collision_energy_ev"]).to_parquet(OUT / "sel.parquet", index=False)
    msg.drop(columns=["simulation_challenge"]).to_parquet(OUT / "msg.parquet", index=False)

    # 学習の decoy 表 (pool_v1 の J 以外、key の md5 末尾 bit = 0)
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "formula", "j_group"])
    pool = pool[pool.j_group.eq(-1)].copy()
    pool["half"] = pool.key.map(lambda k: int(hashlib.md5(str(k).encode()).hexdigest(), 16) & 1)
    tr = pool[pool.half == 0]
    assert len(set(tr.key) & set(pool[pool.half == 1].key)) == 0
    tr[["key", "smiles", "formula"]].to_parquet(OUT / "decoy_train.parquet", index=False)
    cnt["decoy_train"] = {"structs": int(len(tr)), "formulas": int(tr.formula.nunique())}
    cnt["seconds"] = round(time.time() - t0, 1)
    (EV / "counts.json").write_text(json.dumps(cnt, ensure_ascii=False, indent=1))
    print(json.dumps(cnt, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
