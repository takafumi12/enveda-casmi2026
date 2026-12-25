"""PROP-035 段 2: 公式 GLACIER (ms-pred commit 708148c、MassSpecGym ckpt) で候補の spectrum を予測し、実測と照合した点を返す。

自前のコード (Ahmed の casmi26-glacier の runner・shim・fuse は使わない)。予測・照合の定義は PROP-003 (J で測った版、
scripts/p003_fwd_jobs.py・p003_fwd_predict.py・p003_fwd_sims.py) と同じ:
  - 対象 spectrum = positive かつ [M+H]+ (b421 の GLACIER [M+H]+ 限定と同じ)
  - CE = collision_energy_ev の各成分 (欠測は 20/40/60 eV)、instrument token = Orbitrap 系 → "Orbitrap"、それ以外 → "QTOF"
  - 予測 1 本は同 m/z (4 桁丸め) を合算 → 最大 1、CE 成分の予測は強度和 → 最大 1 → query の precursor で pp_v1
  - 類似度 = library チャネルと同じ半 bin 2 格子の max cosine、分子の点 = 予測が得られた spectrum の平均
subprocess で動かす (torch 2.6 + dgl の site、rdkit 2025.3.6): `python -m casmi.fwd_glacier in.json out.json --ckpt ... --budget S`
in.json = [{"mid", "cands": [smiles], "spectra": [{"mz", "it", "prec", "ces", "instr"}]}]、out.json = {mid: {smiles: 点 | null}}
並べ替え (rerank_groups) は主プロセス側で使う (torch 不要)。
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

MISSING_CE = (20.0, 40.0, 60.0)


def instr_token(s) -> str:
    t = str(s).lower() if s is not None else ""
    orbi = any(x in t for x in ["orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr"])
    return "Orbitrap" if orbi else "QTOF"


def make_items(test, cands: dict) -> list:
    """test (DataFrame) と {mid: [smiles]} → runner の入力。[M+H]+ の positive spectrum が無い分子は入れない。"""
    items = []
    for mid, g in test.groupby("molecule_id", sort=False):
        cs = cands.get(mid) or cands.get(str(mid)) or []
        sp = []
        for r in g.itertuples():
            if r.ionization_mode != "positive" or r.adduct != "[M+H]+":
                continue
            ce = r.collision_energy_ev
            ce = [round(float(c), 1) for c in np.atleast_1d(np.asarray(ce, float))] if ce is not None else []
            ce = [c for c in ce if np.isfinite(c)]
            sp.append({"mz": np.asarray(r.ms2_mzs, float).tolist(), "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),
                       "prec": float(r.precursor_mz), "ces": ce or list(MISSING_CE), "instr": instr_token(r.instrument_type)})
        if cs and sp:
            items.append({"mid": str(mid), "cands": list(cs), "spectra": sp})
    return items


def rerank_groups(smis: list, base: list, forms: list, gl: dict, lam: float = 1.0) -> list:
    """同式の候補の枠を保ったまま、群の中を z(base) + lam·z(GL) の降順に並べ替えた添字を返す。

    z は群ではなく list 全体で取る (b421 の z 定義と同じ考え方)。GL が無い候補は z(GL) = 0。2 本以上ある群だけ並べ替える。"""
    b = np.asarray(base, float)
    g = np.array([gl.get(s) if gl.get(s) is not None else np.nan for s in smis], float)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    ok = np.isfinite(g)
    zg = np.zeros(len(g))
    if ok.sum() >= 2:
        zg[ok] = (g[ok] - g[ok].mean()) / (g[ok].std() + 1e-9)
    s = zb + lam * zg
    order = list(range(len(smis)))
    groups: dict = {}
    for i, f in enumerate(forms):
        groups.setdefault(f, []).append(i)
    for idx in groups.values():
        if len(idx) < 2 or not ok[idx].any():
            continue
        for slot, j in zip(idx, sorted(idx, key=lambda k: (-s[k], k))):
            order[slot] = j
    return order


def _norm_pred(mz, it):
    mz = np.round(np.asarray(mz, np.float64), 4)
    it = np.asarray(it, np.float64)
    okk = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[okk], it[okk]
    if len(mz) == 0:
        return mz, it
    u, inv = np.unique(mz, return_inverse=True)
    s = np.zeros(len(u))
    np.add.at(s, inv, it)
    return u, s / s.max()


def _combine(parts):
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return np.zeros(0), np.zeros(0)
    mz = np.concatenate([p[0] for p in parts])
    it = np.concatenate([p[1] for p in parts])
    u, inv = np.unique(mz, return_inverse=True)
    s = np.zeros(len(u))
    np.add.at(s, inv, it)
    return u, s / s.max()


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--msp", required=True, help="ms-pred の src dir (commit 708148c)")
    ap.add_argument("--budget", type=float, default=4000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--sparse-k", type=int, default=100)
    a = ap.parse_args(argv)
    t0 = time.time()
    sys.path.insert(0, a.msp)
    import pathlib

    import torch
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    from ms_pred.common import chem_utils
    from ms_pred.glacier import dataset as gds
    from ms_pred.glacier import joint_model
    from ms_pred.glacier import predict_smis_joint as psj

    from casmi.channels.spectral import OFFSETS, build_matrix, cosine_2grid
    from casmi.spectra import preprocess

    items = json.load(open(a.inp))
    out = {it["mid"]: {s: None for s in it["cands"]} for it in items}
    meta = {"status": "start", "n_mols": len(items), "rdkit": __import__("rdkit").__version__, "torch": torch.__version__}
    json.dump(out, open(a.out, "w"))
    ug = torch.serialization.get_unsafe_globals_in_checkpoint(a.ckpt)
    assert set(ug) <= {"pathlib.PosixPath"}, f"想定外の global: {ug}"
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        d = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = joint_model.JointModel(**d["hyper_parameters"])
    model.load_state_dict(d["state_dict"], strict=True)
    model.eval()
    model.freeze()
    tp = gds.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer", embed_elem_group=model.embed_elem_group,
                           multi_hop_max_dist=model.multi_hop_max_dist)

    def canon(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or any(x.GetAtomicNum() not in chem_utils.VALID_ATOM_NUM for x in mol.GetAtoms()):
            return None
        mol = Chem.RemoveHs(mol)
        return None if mol.GetNumAtoms() > 100 else Chem.MolToSmiles(mol)

    # ジョブ = (正準 SMILES, adduct, CE, instr) の一意な組。分子の優先順 = 入力の順 (時間切れで後ろの分子が欠ける)
    jobs, jix, req = [], {}, []
    for it in items:
        for s in it["cands"]:
            c = canon(s)
            if c is None:
                continue
            for k, spc in enumerate(it["spectra"]):
                js = []
                for ce in spc["ces"]:
                    key = (c, "[M+H]+", float(ce), spc["instr"])
                    if key not in jix:
                        jix[key] = len(jobs)
                        jobs.append(key)
                    js.append(jix[key])
                req.append((it["mid"], s, k, js))
    meta.update(n_jobs=len(jobs), n_req=len(req))
    entries = [(c, f"job{j}", ce, ad, ins, "") for j, (c, ad, ce, ins) in enumerate(jobs)]
    ds = psj.GraphormerFeatDataset(entries, tree_processor=tp, sort_for_batching=False, feat_cache_size=8192)
    from torch.utils.data import DataLoader

    model = model.to(a.device)
    pred, stopped = {}, False
    with torch.inference_mode():
        for batch in DataLoader(ds, num_workers=0, collate_fn=psj.collate_predict, shuffle=False, batch_size=a.bs):
            if time.time() - t0 > a.budget:
                stopped = True
                break
            batch = psj._batch_to_device(batch, a.device)
            r = model.predict_inten_frag_batch_sparse(batch, a.sparse_k)
            for k, name in enumerate(batch["pred_names"]):
                c = int(r["counts"][k])
                pred[int(name[3:])] = _norm_pred(np.asarray(r["masses"][k, :c].cpu() if hasattr(r["masses"], "cpu") else r["masses"][k, :c]),
                                                 np.asarray(r["intens"][k, :c].cpu() if hasattr(r["intens"], "cpu") else r["intens"][k, :c]))
    meta.update(n_pred=len(pred), budget_stop=stopped, secs_pred=round(time.time() - t0))
    by_mid = {it["mid"]: it for it in items}
    acc: dict = {}
    for mid, s, k, js in req:
        if any(j not in pred for j in js):
            continue
        spc = by_mid[mid]["spectra"][k]
        qm, qi = preprocess(np.asarray(spc["mz"]), np.asarray(spc["it"]), spc["prec"])
        m, i = _combine([pred[j] for j in js])
        m, i = preprocess(m, i, spc["prec"])
        if not len(m):
            continue
        if not len(qm):
            sim = 0.0
        else:
            off = np.array([0, len(m)], np.int64)
            Rs = {o: build_matrix(m, i, off, np.array([spc["prec"]]), False, o) for o in OFFSETS}
            sim = float(cosine_2grid(Rs, [qm], [qi], [spc["prec"]], False)[0, 0])
        acc.setdefault((mid, s), []).append(sim)
    for (mid, s), v in acc.items():
        out[mid][s] = float(np.mean(v))
    n_scored_mol = sum(1 for m in out.values() if any(x is not None for x in m.values()))
    meta.update(status="ok", n_mols_scored=n_scored_mol, n_cands_scored=len(acc), secs=round(time.time() - t0))
    json.dump(out, open(a.out, "w"))
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    print("GLACIER", meta, flush=True)


if __name__ == "__main__":
    main()
