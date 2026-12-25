#!/usr/bin/env python3
"""PROP-028 gate 0 (c)(c')(r): 外部 panel 候補の「train にも MSG にも無い」分子数と代表性を数える。

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p028_extpanel.py --source massbank \
      --path data/external/massbank/MassBank.json
  ... --source enveda180 --path data/external/enveda180/enveda-180.mgf.gz
  ... --source jref      (J-np・J-alt の最近傍分布だけを出す — 代表性の比較相手)

出力: experiments/evidence/p028-g0/<source>_{records.parquet,summary.json}
同一性は casmi.metric.metric_key のみ (自前の InChIKey 比較はしない)。
"""
from __future__ import annotations

import argparse, gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from casmi.metric import metric_key  # noqa: E402

OUT = ROOT / "experiments/evidence/p028-g0"
SPLIT = ROOT / "data/processed/splits/split_v2"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "4"))
STD_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H]-", "[M+K]+", "[M+H-H2O]+", "[M-H2O+H]+"}
QS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def _keys(smiles: list[str]) -> list[str | None]:
    return [metric_key(s) if isinstance(s, str) and s else None for s in smiles]


def keys_parallel(smiles: list[str]) -> list[str | None]:
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with ProcessPoolExecutor(WORKERS) as ex:
        return [k for part in ex.map(_keys, chunks) for k in part]


def read_massbank(path: Path) -> pd.DataFrame:
    data = json.load(open(path))
    ds, cs = {}, {}
    for o in data:
        t = o.get("@type"); i = o.get("identifier")
        if t == "Dataset": ds[i] = o
        elif t == "ChemicalSubstance": cs[i] = o
    rows = []
    for i, d in ds.items():
        c = cs.get(i, {})
        name = d.get("name", "")
        parts = [p.strip() for p in name.split(";")]
        parts_c = c.get("hasBioChemEntityPart") or [{}]
        rows.append(dict(rec_id=i, smiles=c.get("smiles") or parts_c[0].get("smiles"), license=d.get("license", ""),
                         date=d.get("datePublished", ""), instrument=parts[1] if len(parts) > 1 else "",
                         ms_level="MS2" if "MS2" in name else "", adduct=(re.findall(r"\[M[^\]]*\]\d*[+-]", name) or [""])[0]))
    df = pd.DataFrame(rows)
    df = df[(df.ms_level == "MS2") & df.instrument.str.contains("ESI")]  # LC-ESI の MS2 だけ (GC-EI は対象外)
    assert len(df) > 0 and df.smiles.notna().any(), "MassBank の読み込みが空"
    return df


def read_mgf(path: Path) -> pd.DataFrame:
    rows, cur = [], None
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("BEGIN IONS"):
                cur = {}
            elif line.startswith("END IONS"):
                if cur is not None: rows.append(cur)
                cur = None
            elif cur is not None and "=" in line and not line[0].isdigit():
                k, v = line.rstrip("\n").split("=", 1)
                k = k.upper()
                if k in ("SMILES", "ADDUCT", "INSTRUMENT", "IONMODE", "TITLE"):
                    cur[k] = v
    df = pd.DataFrame(rows)
    assert len(df) > 0, "mgf の読み込みが空"
    df = df.rename(columns={"SMILES": "smiles", "ADDUCT": "adduct", "INSTRUMENT": "instrument"})
    df["license"] = "CC BY 4.0 (Zenodo 21346580)"
    return df


def morgan(smiles: list[str]):
    from rdkit import Chem, DataStructs  # noqa: F401
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


_REF = None


def _init_ref(ref_smiles):
    global _REF
    _REF = [f for f in morgan(ref_smiles) if f is not None]


def _nn(qs):
    from rdkit import DataStructs
    res = []
    for f in morgan(qs):
        res.append(max(DataStructs.BulkTanimotoSimilarity(f, _REF)) if f is not None else np.nan)
    return res


def nn_tanimoto(query_smiles: list[str], ref_smiles: list[str]) -> np.ndarray:
    chunks = [query_smiles[i:i + 50] for i in range(0, len(query_smiles), 50)]
    with ProcessPoolExecutor(WORKERS, initializer=_init_ref, initargs=(ref_smiles,)) as ex:
        return np.array([v for part in ex.map(_nn, chunks) for v in part], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["massbank", "enveda180", "jref"])
    ap.add_argument("--path")
    ap.add_argument("--nn-max", type=int, default=3000, help="最近傍を測る残り分子の上限 (無作為抽出)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet(SPLIT / "groups.parquet", columns=["metric_key", "normalized_smiles", "fold"])
    train_keys = set(g.metric_key.dropna())
    msg_keys = set(pd.read_parquet(ROOT / "data/processed/p003/msg_keys.parquet").key.dropna())
    print(f"照合先: train {len(train_keys):,} key・MSG {len(msg_keys):,} key", flush=True)
    assert len(train_keys) > 250_000 and len(msg_keys) > 25_000, "照合先の key 集合が小さすぎる"
    ref = g[g.fold.isin(list("01234"))].normalized_smiles.tolist()

    if a.source == "jref":
        p = pd.read_parquet(SPLIT / "panels.parquet")
        summ = {}
        for pn in ["J-np", "J-alt"]:
            sm = p[p.panel == pn].drop_duplicates("group_id").truth_smiles.tolist()
            nn = nn_tanimoto(sm, ref)
            summ[pn] = dict(n=len(sm), q={str(q): float(np.nanquantile(nn, q)) for q in QS})
            pd.DataFrame(dict(smiles=sm, nn=nn)).to_parquet(OUT / f"jref_{pn}.parquet")
        json.dump(summ, open(OUT / "jref_summary.json", "w"), ensure_ascii=False, indent=1)
        print(json.dumps(summ, ensure_ascii=False)); return

    df = read_massbank(Path(a.path)) if a.source == "massbank" else read_mgf(Path(a.path))
    usmi = df.smiles.dropna().unique().tolist()
    df["key"] = df.smiles.map(dict(zip(usmi, keys_parallel(usmi))))
    df["in_train"] = df.key.isin(train_keys)
    df["in_msg"] = df.key.isin(msg_keys)
    df["std_adduct"] = df.adduct.fillna("").str.replace(" ", "").isin(STD_ADDUCTS)
    lic = df.license.fillna("").str.lower()
    df["lic_ok"] = ~lic.str.contains("-nc|by-nc|noncommercial") & (lic != "")
    df.to_parquet(OUT / f"{a.source}_records.parquet")
    ok = df[df.key.notna()]
    rest = ok[~ok.in_train & ~ok.in_msg & ok.lic_ok]
    rest_std = rest[rest.std_adduct]
    summ = dict(
        n_records=len(df), n_key=int(df.key.notna().sum()), n_struct=int(ok.key.nunique()),
        n_struct_not_train=int(ok[~ok.in_train].key.nunique()),
        n_struct_not_train_not_msg=int(ok[~ok.in_train & ~ok.in_msg].key.nunique()),
        n_struct_rest_lic_ok=int(rest.key.nunique()), n_struct_rest_lic_ok_std_adduct=int(rest_std.key.nunique()),
        n_struct_rest_MH=int(rest[rest.adduct.fillna("").str.replace(" ", "") == "[M+H]+"].key.nunique()),
        license_counts=df.license.value_counts().head(12).to_dict(),
        adduct_rest=rest.adduct.value_counts().head(10).to_dict(),
        instrument_rest=rest.instrument.value_counts().head(10).to_dict() if "instrument" in rest else {},
    )
    u = rest_std.drop_duplicates("key")
    if len(u):
        u = u.sample(min(len(u), a.nn_max), random_state=0)
        nn = nn_tanimoto(u.smiles.tolist(), ref)
        summ["nn_rest_std"] = dict(n=len(u), q={str(q): float(np.nanquantile(nn, q)) for q in QS})
        pd.DataFrame(dict(key=u.key.values, smiles=u.smiles.values, nn=nn)).to_parquet(OUT / f"{a.source}_rest_nn.parquet")
    json.dump(summ, open(OUT / f"{a.source}_summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(summ, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
