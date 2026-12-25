"""PROP-057 の受け口: panel ごとに (分子の spectrum・中性質量・並べ替え前の list・バッチ) を作る。

- 自前 engine (J-np / J-alt t0・t101・t102 / J-c1): p020/cands/F100/<抽出>/cands_bag.parquet から source = forced の行を
  除いた上位 25 (J-c1 は jc1_reference の行を残す)。key → SMILES は pool_v1 (無い key は正解の SMILES で引き、件数を記録)。
  spectrum は query_spectra の row → pp_v1 store (+ precursor − 0.5 Da 以下)、adduct・mode は train_meta
- 攻め (E180 1,572 = e180_400 + rest1172 / MB116): p046 replay の A+p4+q1q2 を提出 NB の code 15 と同じ規則で
  stereo 除去・重複除去 (≤ 25)。spectrum は p033 の panel の test.parquet (生の list → pp_v1)
- 可視 test (data/raw/test.parquet): spectrum だけ (list なし、記述用)。commit の 12 分子 = molecule_id の昇順の先頭 12

正解 (truth key・被覆) は別ファイル truth_<panel>.pkl に分ける (段 0 の describe は読まない)。
出力: data/processed/p057/inputs/{<panel>.pkl, truth_<panel>.pkl}、meta.json
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p057_panels.py
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import p057_net as net  # noqa: E402

P = os.path.join(ROOT, "data/processed")
OUT = os.path.join(P, "p057/inputs")
SEED = 57
K = 25
OWN = {"jnp_t0": ("t0", "J-np", "p002"), "jc1_t0": ("t0", "J-c1", "p002"),
       "jalt_t0": ("t0", "J-alt", "p002"), "jalt_t101": ("t101", "J-alt", "p005_rs101"),
       "jalt_t102": ("t102", "J-alt", "p005_rs102")}
ATK = {"e180": ["e180_400", "e180_rest1172"], "mb116": ["mb116"]}
REPLAY = {"e180_400": "e180_400", "e180_rest1172": "e180_rest1172", "mb116": "mb116"}
_STEREO = re.compile(r"[@/\\]")


def batches(mids, n_batch):
    mids = sorted(mids)
    perm = np.random.default_rng(SEED).permutation(len(mids))
    return [sorted(mids[i] for i in perm[b::n_batch]) for b in range(n_batch)]


def destereo(s):
    """提出 NB の code 15 と同じ。"""
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None if _STEREO.search(s) else s
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def code15(smiles_str):
    seen, out = set(), []
    for x in [x for x in (smiles_str or "CCO").split(";") if x]:
        y = destereo(x)
        if y is None or y in seen:
            continue
        seen.add(y); out.append(y)
    return out[:K]


def _keys(smis):
    from casmi.metric import metric_key
    return [metric_key(s) for s in smis]


def own_panel(name):
    from casmi.evalv2 import coverage_keys, covered_flags
    from casmi.pool import truth_keyset
    from casmi.spectra import Store
    from eval_panels import baseline_sources
    tag, pset, qdir = OWN[name]
    q = pd.read_parquet(os.path.join(P, qdir, "queries.parquet")).set_index("qid")
    q = q[q["set"] == pset]
    assert len(q) > 0, f"{name}: 分子 0"
    qs = pd.read_parquet(os.path.join(P, qdir, "query_spectra.parquet"))
    qs = qs[qs["qid"].isin(q.index)]
    meta = pd.read_parquet(os.path.join(P, "train_meta.parquet"), columns=["row", "adduct", "ionization_mode"])
    meta = meta.set_index("row").loc[qs["row"].to_numpy()]
    st = Store()
    spectra = {u: [] for u in q.index}
    for u, r, a, md in zip(qs["qid"], qs["row"], meta["adduct"], meta["ionization_mode"]):
        mz, it = st.get(int(r))
        prec = float(st.precursor_mz[int(r)])
        mz, w = net.cut_precursor(mz, it, prec)
        spectra[u].append((mz, w, prec, str(a), str(md)))
    masses = {u: net.mol_mass([s[2] for s in v], [s[3] for s in v]) for u, v in spectra.items()}
    c = pd.read_parquet(os.path.join(P, f"p020/cands/F100/{tag}/cands_bag.parquet"))
    c = c[c["qid"].isin(q.index)]
    n_forced = int((c["source"] == "forced").sum())
    keep_src = {"jc1_reference"} if pset == "J-c1" else set()
    c = c[(c["source"] != "forced") & ((c["source"] != "jc1_reference") | c["source"].isin(keep_src))]
    c = c[c["pos"] > 0].sort_values(["qid", "pos"])
    pool = pd.read_parquet(os.path.join(P, "candidate_db/pool_v1/pool.parquet"), columns=["key", "smiles"])
    k2s = dict(zip(pool["key"].astype(str), pool["smiles"]))
    tk = {u: truth_keyset(s) for u, s in zip(q.index, q["truth_smiles"])}
    lists, keys, n_miss, n_truthmap = {}, {}, 0, 0
    for u, g in c.groupby("qid", sort=False):
        ls, ks = [], []
        for k in g["key"].astype(str):
            s = k2s.get(k)
            if s is None and k in tk[u]:
                s = q.at[u, "truth_smiles"].split(",")[0]; n_truthmap += 1
            if s is None:
                n_miss += 1; continue
            ls.append(s); ks.append(k)
            if len(ls) == K:
                break
        lists[u], keys[u] = ls, ks
    for u in q.index:
        lists.setdefault(u, []); keys.setdefault(u, [])
    srcs, j_keys = baseline_sources()
    cover = coverage_keys(srcs, j_keys, pset)[0]
    cov = covered_flags(pd.read_parquet(os.path.join(P, qdir, "queries.parquet")).set_index("qid"), pset, cover)
    nb = 4 if pset == "J-alt" else 1
    inp = {"panel": name, "kind": "own", "set": pset, "tag": tag, "batches": batches(list(q.index), nb),
           "spectra": spectra, "masses": masses, "lists": lists, "keys": keys}
    truth = {"truth": tk, "covered": cov.to_dict(), "truth_smiles": q["truth_smiles"].to_dict()}
    info = {"n_mol": len(q), "n_forced_rows_removed": n_forced, "n_key_missing_smiles": n_miss,
            "n_key_mapped_from_truth": n_truthmap, "n_empty_list": int(sum(1 for v in lists.values() if not v))}
    return inp, truth, info


def atk_panel(name):
    from casmi.pool import truth_keyset
    spectra, masses, lists, truth_s, mids_all, ident = {}, {}, {}, {}, [], {}
    for sub in ATK[name]:
        t = pd.read_parquet(os.path.join(P, "p033/panels", sub, "test.parquet"))
        tr = pd.read_parquet(os.path.join(P, "p033/panels", sub, "truth.parquet"))
        v = pd.read_parquet(os.path.join(P, "p046/replay", REPLAY[sub], "p046_variants.parquet"))
        v = v[v["variant"] == "A+p4+q1q2"]
        meta = json.load(open(os.path.join(P, "p046/replay", REPLAY[sub], "p046_replay_meta.json")))
        ident[sub] = meta["identity"]["A+p4+q1q2"]
        assert len(v) == t["molecule_id"].nunique(), f"{sub}: replay の分子数が panel と違う"
        for mid, g in t.groupby("molecule_id", sort=False):
            sp = []
            for mz, it, p, a, md in zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"],
                                        g["adduct"], g["ionization_mode"]):
                m2, w2 = net.prep_spectrum(mz, it, float(p))
                sp.append((m2, w2, float(p), str(a), str(md)))
            spectra[mid] = sp
            masses[mid] = net.mol_mass([s[2] for s in sp], [s[3] for s in sp])
            mids_all.append(mid)
        for mid, s in zip(v["molecule_id"], v["smiles"]):
            lists[mid] = code15(s)
        truth_s.update(dict(zip(tr["molecule_id"], tr["smiles"])))
    assert set(lists) == set(mids_all)
    flat = sorted({s for v in lists.values() for s in v})
    nw = int(os.environ.get("CASMI_MAX_WORKERS", "8"))
    chunks = [flat[i::nw * 4] for i in range(nw * 4)]
    with ProcessPoolExecutor(nw) as ex:
        res = list(ex.map(_keys, chunks))
    s2k = {s: k for ch, ks in zip(chunks, res) for s, k in zip(ch, ks)}
    keys = {m: [s2k[s] for s in v] for m, v in lists.items()}
    nb = 4 if name == "e180" else 1
    inp = {"panel": name, "kind": "attack", "batches": batches(mids_all, nb), "spectra": spectra, "masses": masses,
           "lists": lists, "keys": keys}
    tk = {m: truth_keyset(s) for m, s in truth_s.items()}
    truth = {"truth": tk, "covered": {m: True for m in mids_all}, "truth_smiles": truth_s}
    info = {"n_mol": len(mids_all), "replay_identity_vs_p042": ident, "n_key_none": int(sum(k is None for v in keys.values() for k in v)),
            "n_empty_list": int(sum(1 for v in lists.values() if not v))}
    return inp, truth, info


def visible_panel():
    t = pd.read_parquet(os.path.join(ROOT, "data/raw/test.parquet"))
    spectra, masses = {}, {}
    for mid, g in t.groupby("molecule_id", sort=False):
        sp = []
        for mz, it, p, a, md in zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"],
                                    g["adduct"], g["ionization_mode"]):
            m2, w2 = net.prep_spectrum(mz, it, float(p))
            sp.append((m2, w2, float(p), str(a), str(md)))
        spectra[mid] = sp
        masses[mid] = net.mol_mass([s[2] for s in sp], [s[3] for s in sp])
    mids = sorted(spectra)
    inp = {"panel": "visible", "kind": "visible", "batches": [mids, mids[:12]], "spectra": spectra, "masses": masses,
           "lists": {}, "keys": {}}
    return inp, None, {"n_mol": len(mids), "batch_names": ["all400", "commit12"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    jobs = [(n, own_panel) for n in OWN] + [(n, atk_panel) for n in ATK] + [("visible", lambda _: visible_panel())]
    for name, fn in jobs:
        inp, truth, info = fn(name)
        pickle.dump(inp, open(os.path.join(OUT, f"{name}.pkl"), "wb"))
        if truth is not None:
            pickle.dump(truth, open(os.path.join(OUT, f"truth_{name}.pkl"), "wb"))
        meta[name] = info
        print(name, json.dumps(info, ensure_ascii=False), flush=True)
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
