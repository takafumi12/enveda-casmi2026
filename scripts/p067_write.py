"""PROP-067: p067_data.py の選んだ行を ms-pred の dataset の形に書く。**.venv_fwd 専用** (h5py・ms-pred の common)。

段 write: data/processed/p067/work/data/spec_datasets/p067/ に
  spec_files.hdf5 (SIRIUS .ms 文字列、p065_probe と同じ形)・labels_all.tsv (MAGMa・部分式の入力、別名なし)
  labels_{F25,F50,F25Na}.tsv・splits/{F25,F50,F25Na}.tsv (arm ごと。F50 は MSG train を __r2・__r3 の別名で 3 回)
  と学習の decoy 表 decoys_train.hdf5 (式 → [[smiles, key], ...]、ms-pred の uncharged_formula と同じ式の表記かを assert)
段 alias: MAGMa → 強度の付け足しの後、magma_tree_with_inten.hdf5 に F50 の別名を hard link で足す (木の中身は同一)

実行: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p067_write.py {write,alias}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
P67 = ROOT / "data/processed/p067"
DS = P67 / "work/data/spec_datasets/p067"
EV = ROOT / "experiments/evidence/p067-data"
sys.path.insert(0, str(ROOT / "data/external/ms-pred/src"))
N_MSG_TEST = 500
REPLAY_F50 = 3


def write_str(h5, name, data):
    ds = h5.create_dataset(name, (1,), dtype=h5py.special_dtype(vlen=str), compression="gzip")
    ds[0] = data


def ms_text(name, formula, prec, adduct, instr, ce, mz, it):
    body = "\n".join(f"{a:.5f} {b:.6f}" for a, b in zip(mz, it))
    return (f">compound {name}\n>formula {formula}\n>parentmass {prec:.5f}\n>ionization {adduct}\n"
            f">instrumentation {instr}\n\n>collision {ce:g}\n{body}\n")


def ce_label(ce):
    return f"['{ce:g}']"


def write():
    from rdkit import Chem
    from ms_pred import common
    (DS / "splits").mkdir(parents=True, exist_ok=True)
    sel = pd.read_parquet(P67 / "sel.parquet")
    msg = pd.read_parquet(P67 / "msg.parquet")
    assert len(sel) > 100000 and len(msg) > 100000, f"選んだ行が少なすぎる sel {len(sel)} msg {len(msg)}"
    rows = np.sort(sel.row.to_numpy())
    tbl = pq.read_table(ROOT / "data/raw/train.parquet", columns=["ms2_mzs", "ms2_normalized_intensities"]).take(rows)
    pk = dict(zip(rows.tolist(), zip(tbl.column("ms2_mzs").to_pylist(), tbl.column("ms2_normalized_intensities").to_pylist())))
    del tbl
    msg_test = msg[msg.fold.eq("test")].sort_values("identifier").head(N_MSG_TEST)
    msg = msg[msg.fold.isin(["train", "val"])]
    lab, spl = [], []
    n_empty = 0
    with h5py.File(DS / "spec_files.hdf5", "w") as h5:
        for x in sel.itertuples():
            mz, it = pk[x.row]
            if len(mz) == 0:
                n_empty += 1
                continue
            name = f"tr{x.row}"
            write_str(h5, f"{name}.ms", ms_text(name, x.molecular_formula, x.precursor_mz, x.adduct, x.instr_tok, x.ce1, mz, it))
            lab.append({"dataset": "p067", "spec": name, "ionization": x.adduct, "formula": x.molecular_formula, "smiles": x.normalized_smiles,
                        "inchikey": x.inchikey, "instrument": x.instr_tok, "collision_energies": ce_label(x.ce1), "precursor": x.precursor_mz,
                        "layer": x.layer})
            spl.append((name, "val" if x.val else "train", x.layer))
        for part, fold in ((msg, None), (msg_test, "test")):
            for x in part.itertuples():
                mz = np.array(x.mzs.split(","), float)
                it = np.array(x.intensities.split(","), float)
                ce = float(x.collision_energy)
                write_str(h5, f"{x.identifier}.ms", ms_text(x.identifier, x.formula, x.precursor_mz, x.adduct, x.instrument_type, ce, mz, it))
                lab.append({"dataset": "p067", "spec": x.identifier, "ionization": x.adduct, "formula": x.formula, "smiles": x.smiles,
                            "inchikey": x.inchikey, "instrument": x.instrument_type, "collision_energies": ce_label(ce), "precursor": x.precursor_mz,
                            "layer": "M"})
                spl.append((x.identifier, fold or x.fold, "M"))
    assert n_empty < 0.001 * len(sel), f"0 peak の行が多い: {n_empty}"
    lab = pd.DataFrame(lab)
    spl = pd.DataFrame(spl, columns=["name", "fold", "layer"])
    assert lab.spec.is_unique
    assert set(lab.instrument) <= set(common.instrument2onehot_pos), f"未知の装置 token: {set(lab.instrument)}"
    assert set(lab.ionization) <= set(common.ion2onehot_pos), f"未知の adduct: {set(lab.ionization)}"
    cols = ["dataset", "spec", "ionization", "formula", "smiles", "inchikey", "instrument", "collision_energies", "precursor"]
    lab[cols].to_csv(DS / "labels_all.tsv", sep="\t", index=False)

    # arm ごとの labels・split
    arms = {}
    base_l = lab[lab.layer.isin(["E", "O", "M"])]
    base_s = spl[spl.layer.isin(["E", "O", "M"])]
    arms["F25"] = (base_l, base_s)
    arms["F25Na"] = (lab, spl)
    mtr = lab[(lab.layer == "M") & lab.spec.isin(spl[(spl.layer == "M") & (spl.fold == "train")].name)]
    al, sl = [base_l], [base_s]
    for r in range(2, REPLAY_F50 + 1):
        a = mtr.assign(spec=mtr.spec + f"__r{r}")
        al.append(a)
        sl.append(pd.DataFrame({"name": a.spec, "fold": "train", "layer": "M"}))
    arms["F50"] = (pd.concat(al), pd.concat(sl))
    info = {"n_empty_peaks": n_empty}
    for arm, (l, s) in arms.items():
        assert l.spec.is_unique and set(l.spec) == set(s.name)
        l[cols].to_csv(DS / f"labels_{arm}.tsv", sep="\t", index=False)
        s.rename(columns={"fold": "Fold_0"})[["name", "Fold_0"]].to_csv(DS / f"splits/{arm}.tsv", sep="\t", index=False)
        tr = s[s.fold == "train"]
        info[arm] = {"train": int(len(tr)), "val": int((s.fold == "val").sum()), "test": int((s.fold == "test").sum()),
                     "train_by_layer": {k: int(v) for k, v in tr.layer.value_counts().items()},
                     "msg_share_train": round(float((tr.layer == "M").mean()), 4)}

    # 学習の decoy 表 (式の表記を ms-pred に合わせる)
    dec = pd.read_parquet(P67 / "decoy_train.parquet")
    with h5py.File(P67 / "decoys_train.hdf5", "w") as h5:
        for f, g in dec.groupby("formula"):
            write_str(h5, f, json.dumps([[s, k] for s, k in zip(g.smiles, g.key)]))
    fset = set(dec.formula)
    samp = lab[lab.layer != "M"].sample(2000, random_state=0)
    hit = []
    for smi in samp.smiles:
        m = common.smi_inchi_round_mol(common.rm_stereo(smi))
        hit.append(common.uncharged_formula(m, mol_type="mol") in fset if m is not None else False)
    info["decoy_formula_hit_rate"] = round(float(np.mean(hit)), 4)
    assert info["decoy_formula_hit_rate"] > 0.8, f"decoy 表の式が ms-pred の式と合わない: {info['decoy_formula_hit_rate']}"
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "write_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)


def alias():
    """F50 の MSG train の別名 (__r2・__r3) を magma_tree_with_inten.hdf5 に hard link で足す。"""
    lab = pd.read_csv(DS / "labels_F50.tsv", sep="\t", usecols=["spec"])
    al = [s for s in lab.spec if "__r" in s]
    orig = {s.rsplit("__r", 1)[0] for s in al}
    path = DS / "magma_outputs/magma_tree_with_inten.hdf5"
    n_link = n_miss = 0
    with h5py.File(path, "r+") as h5:
        by = {}
        for k in list(h5.keys()):
            by.setdefault(k.rsplit("_collision", 1)[0], []).append(k)
        for s in al:
            o = s.rsplit("__r", 1)[0]
            ks = by.get(o)
            if not ks:
                n_miss += 1
                continue
            for k in ks:
                new = s + k[len(o):]
                if new not in h5:
                    h5[new] = h5[k]
                    n_link += 1
    info = {"aliases": len(al), "orig": len(orig), "links": n_link, "alias_without_tree": n_miss}
    assert n_link > 0.9 * len(al), f"別名の木が少なすぎる: {info}"
    (EV / "alias_info.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)


if __name__ == "__main__":
    {"write": write, "alias": alias}[sys.argv[1]]()
