"""PROP-067 学習前の SMILES の全数検査 (p067-chain2 が decoy の重水素化 glycine で落ちた後、2026-10-15)。**.venv_fwd 専用**。

学習の dataset と同じ処理で落ちる SMILES を外す:
  正例 (labels_all の全行 = 全 arm の train/val/test): ① FragmentEngine(smiles, mol_str_canonicalized=True) (= MolFromSmiles)
     ② generate_decoys の前段 (rm_stereo → smi_inchi_round_mol → MolToSmiles/InChIKey/uncharged_formula) が通ること
  学習の decoy 表 (decoys_train.hdf5 の全構造): generate_decoys と同じ rm_stereo → common.sanitize (InChI 往復 + tautomer 正規化)
     → MolToSmiles の結果を FragmentEngine(canonicalized=True) が読めること (落ちた例: [2H]OC(=O)C([2H])([2H])N([2H])[2H] → 価数不正)
出力: labels_{arm}.tsv を落ちた正例を除いて書き直す (元は labels_{arm}.orig.tsv に残す)・decoys_train_v2.hdf5・
      experiments/evidence/p067-data/precheck.json (層ごとの件数・内訳)。層ごとの除外率 > 0.5% なら止める (司令の指示)
実行: CASMI_MAX_WORKERS=20 scripts/run_limited.sh --cores 20 .venv_fwd/bin/python scripts/p067_precheck.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/external/ms-pred/src"))
P67 = ROOT / "data/processed/p067"
DS = P67 / "work/data/spec_datasets/p067"
EV = ROOT / "experiments/evidence/p067-data"
WORKERS = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
ISO = re.compile(r"\[\d+[A-Z][a-z]?")
MAX_DROP = 0.005


def _target_ok(smi):
    from rdkit import Chem, RDLogger
    from ms_pred import common
    from ms_pred.magma import fragmentation
    RDLogger.DisableLog("rdApp.*")
    try:
        fragmentation.FragmentEngine(mol_str=smi, mol_str_type="smiles", mol_str_canonicalized=True)
    except Exception as e:
        return "fragment_engine:" + type(e).__name__
    try:
        s = common.rm_stereo(smi)
        m = common.smi_inchi_round_mol(s)
        if m is None:
            return "inchi_round_none"
        Chem.MolToSmiles(m); Chem.MolToInchiKey(m); common.uncharged_formula(m, mol_type="mol")
    except Exception as e:
        return "decoy_prefix:" + type(e).__name__
    return None


def _decoy_ok(smi):
    from rdkit import Chem, RDLogger
    from ms_pred import common
    RDLogger.DisableLog("rdApp.*")
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return "parse_none"
        m = common.rm_stereo(m, mol_type="mol")
        ms = common.sanitize([m])
        if len(ms) == 0:
            return None                      # sanitize が捨てる = ms-pred が decoy に使わない (落ちない)
        out = Chem.MolToSmiles(ms[0])
        return None if Chem.MolFromSmiles(out) is not None else "reparse_none"
    except Exception as e:
        return "error:" + type(e).__name__


def main():
    lab = pd.read_csv(DS / "labels_all.tsv", sep="\t")
    sel = pd.read_parquet(P67 / "sel.parquet", columns=["row", "layer"])
    lay = dict(zip("tr" + sel.row.astype(str), sel.layer))
    lab["layer"] = [lay.get(s, "M") for s in lab.spec]
    with Pool(WORKERS) as p:
        lab["bad"] = p.map(_target_ok, lab.smiles.tolist(), chunksize=500)
    with h5py.File(P67 / "decoys_train.hdf5", "r") as h5:
        dec = {f: json.loads(h5[f][0].decode() if isinstance(h5[f][0], bytes) else h5[f][0]) for f in h5.keys()}
    dsmi = sorted({s for v in dec.values() for s, _ in v})
    with Pool(WORKERS) as p:
        dbad = dict(zip(dsmi, p.map(_decoy_ok, dsmi, chunksize=200)))
    info = {"targets": {}, "decoys": {}}
    for l, g in lab.groupby("layer"):
        b = g[g.bad.notna()]
        info["targets"][l] = {"n": int(len(g)), "dropped": int(len(b)), "rate": round(len(b) / len(g), 5),
                              "reasons": {k: int(v) for k, v in b.bad.value_counts().items()},
                              "isotope_labeled": int(b.smiles.str.contains(ISO).sum()), "examples": b.smiles.head(5).tolist()}
    bd = {s: r for s, r in dbad.items() if r}
    info["decoys"] = {"n": len(dsmi), "dropped": len(bd), "rate": round(len(bd) / len(dsmi), 6),
                      "reasons": pd.Series(list(bd.values())).value_counts().to_dict() if bd else {},
                      "isotope_labeled": int(sum(bool(ISO.search(s)) for s in bd)), "examples": list(bd)[:10]}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "precheck.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
    over = {l: v["rate"] for l, v in info["targets"].items() if v["rate"] > MAX_DROP}
    assert not over and info["decoys"]["rate"] <= MAX_DROP, f"除外率 > 0.5% の層がある (進めずに報告): {over} decoy {info['decoys']['rate']}"
    # 書き直し (元は .orig に残す)
    bad_specs = set(lab.spec[lab.bad.notna()])
    for arm in ("F25", "F50", "F25Na"):
        f = DS / f"labels_{arm}.tsv"
        orig = DS / f"labels_{arm}.orig.tsv"
        if not orig.exists():
            shutil.copy(f, orig)
        d = pd.read_csv(orig, sep="\t")
        keep = ~d.spec.map(lambda s: s.split("__r")[0] in bad_specs)
        d[keep].to_csv(f, sep="\t", index=False)
        info.setdefault("labels_rewritten", {})[arm] = {"before": int(len(d)), "after": int(keep.sum())}
    with h5py.File(P67 / "decoys_train_v2.hdf5", "w") as h5:
        for fml, v in dec.items():
            v2 = [x for x in v if x[0] not in bd]
            if v2:
                ds = h5.create_dataset(fml, (1,), dtype=h5py.special_dtype(vlen=str), compression="gzip")
                ds[0] = json.dumps(v2)
    (EV / "precheck.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(info["labels_rewritten"], flush=True)


if __name__ == "__main__":
    main()
