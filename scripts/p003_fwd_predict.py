"""PROP-003 §2 #4: 公式 ms-pred (commit 708148c、data/external/ms-pred) で forward 予測を回す。**.venv_fwd 専用**。

    DGLBACKEND=pytorch CASMI_MEM_GB=0 CUDA_VISIBLE_DEVICES=N scripts/run_limited.sh --cores 16 \
        .venv_fwd/bin/python scripts/p003_fwd_predict.py --model glacier --out data/processed/p003/pred_glacier.parquet

- ckpt は torch.load(weights_only=True) のみで読み、Model(**hyper_parameters).load_state_dict(strict=True) で組む
  (repo の load_from_checkpoint は使わない。repo は改変しない)
- 入力 = fwd_jobs.parquet (smiles / adduct / ce / instr / job)。出力 = job ごとの予測 peak (m/z, 強度) と status
- 予測できない構造 (parse 不能・対象外元素・重原子 > 100・結合 7 本以上の原子) は status に理由を残し、黙って落とさない
- 完了マーカー: <out>.done (成果物の存在で完了判定)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")
ROOT = Path(__file__).resolve().parents[1]
MSP = ROOT / "data/external/ms-pred"
sys.path.insert(0, str(MSP / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

CKPT = {"glacier": ROOT / "data/external/ms-pred-ckpt/glacier/best.ckpt",
        "iceberg_gen": ROOT / "data/external/ms-pred-ckpt/iceberg/gen/best.ckpt",
        "iceberg_inten": ROOT / "data/external/ms-pred-ckpt/iceberg/inten_contr/best.ckpt"}


def load_sd(path):
    """weights_only=True のみ。ICEBERG の公式 ckpt は hyper_parameters に pathlib.PosixPath を含むので、その 1 クラスだけを
    許可する (司令承認 2026-10-03)。それ以外の global が出たら止める。"""
    import pathlib
    ug = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    assert set(ug) <= {"pathlib.PosixPath"}, f"想定外の global: {ug}"
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        d = torch.load(path, map_location="cpu", weights_only=True)
    return d["hyper_parameters"], d["state_dict"]


def canon(smi):
    """predict_smis_joint.prepare_entry と同じ前処理。失敗は (None, 理由)。"""
    from rdkit import Chem
    from ms_pred.common import chem_utils
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, "parse"
    if any(a.GetAtomicNum() not in chem_utils.VALID_ATOM_NUM for a in mol.GetAtoms()):
        return None, "element"
    mol = Chem.RemoveHs(mol)
    if mol.GetNumAtoms() > 100:
        return None, "too_large"
    # GLACIER の木の featurize (magma.fragmentation) は原子ごとの結合を MAX_ATOM_BONDS = 6 の配列に置くので、
    # 7 本以上の結合を持つ原子 (超原子価の P・S・I や金属錯体) は DataLoader の中で IndexError になり全体が落ちる (PROP-140 の shard 1)
    from ms_pred.magma.fragmentation import MAX_ATOM_BONDS
    if max((a.GetDegree() for a in mol.GetAtoms()), default=0) > MAX_ATOM_BONDS:
        return None, "degree"
    return Chem.MolToSmiles(mol), "ok"


def run_glacier(jobs, device, bs, workers, sparse_k, log, feat_cache=8192):
    from torch.utils.data import DataLoader
    from ms_pred.glacier import joint_model, dataset as gds
    from ms_pred.glacier import predict_smis_joint as psj
    hp, sd = load_sd(CKPT["glacier"])
    model = joint_model.JointModel(**hp)
    missing = model.load_state_dict(sd, strict=True)
    log(f"glacier loaded: {len(sd)} tensors, {missing}")
    model.eval(); model.freeze()
    tp = gds.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer",
                           embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
    entries = [(s, f"job{j}", float(c), a, i, "") for s, j, c, a, i in
               zip(jobs["csmi"], jobs["job"], jobs["ce"], jobs["adduct"], jobs["instr"])]
    ds = psj.GraphormerFeatDataset(entries, tree_processor=tp, sort_for_batching=True, feat_cache_size=feat_cache)
    kw = dict(num_workers=workers, collate_fn=psj.collate_predict, shuffle=False, batch_size=bs)
    if workers > 0:
        kw.update(multiprocessing_context="fork", prefetch_factor=4, persistent_workers=False, pin_memory=False)
    it = iter(DataLoader(ds, **kw))           # fork は CUDA 初期化の前 (repo と同じ順序)
    model = model.to(device)
    out = {}
    n = 0
    t0 = time.time()
    with torch.inference_mode():
        for batch in it:
            batch = psj._batch_to_device(batch, device)
            r = model.predict_inten_frag_batch_sparse(batch, sparse_k)
            for k, name in enumerate(batch["pred_names"]):
                c = int(r["counts"][k])
                out[int(name[3:])] = (np.asarray(r["masses"][k, :c], np.float32), np.asarray(r["intens"][k, :c], np.float32))
            n += len(batch["pred_names"])
            if n % (bs * 200) < bs:
                log(f"glacier {n}/{len(entries)} {n / (time.time() - t0):.0f}/s")
    return out


def run_iceberg(jobs, device, bs, sparse_k, log):
    from ms_pred.iceberg import gen_model, inten_model, joint_model
    hg, sg = load_sd(CKPT["iceberg_gen"])
    hi, si = load_sd(CKPT["iceberg_inten"])
    g = gen_model.FragGNN(**hg); log(f"gen {g.load_state_dict(sg, strict=True)} ({len(sg)} tensors)")
    i = inten_model.IntenGNN(**hi); log(f"inten {i.load_state_dict(si, strict=True)} ({len(si)} tensors)")
    model = joint_model.JointModel(g, i).to(device)
    model.eval(); model.freeze()
    from rdkit import Chem
    na = {s: Chem.MolFromSmiles(s).GetNumAtoms() for s in jobs["csmi"].unique()}
    jj = jobs.assign(na=jobs["csmi"].map(na)).sort_values(["na", "csmi"], kind="stable")
    rows = list(zip(jj["job"], jj["csmi"], jj["ce"].astype(float), jj["adduct"], jj["instr"]))
    out = {}
    t0 = time.time()
    k = 0
    while k < len(rows):
        b = rows[k:k + bs]
        try:
            with torch.inference_mode():
                r = model.predict_mol([x[1] for x in b], collision_eng=[x[2] for x in b], precursor_mz=[0.0] * len(b),
                                      adduct=[x[3] for x in b], threshold=0.0, device=device, max_nodes=100,
                                      instrument=[x[4] for x in b], canonical_root_smi=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2); log(f"OOM -> bs {bs}"); continue
        for x, spec in zip(b, r["spec"]):
            sp = spec.detach().float().cpu().numpy()
            top = np.argsort(-sp[:, 1], kind="stable")[:sparse_k]
            out[int(x[0])] = (sp[top, 0].astype(np.float32), sp[top, 1].astype(np.float32))
        k += len(b)
        if (k // bs) % 200 == 0:
            log(f"iceberg {k}/{len(rows)} {k / (time.time() - t0):.0f}/s bs {bs}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["glacier", "iceberg"], required=True)
    ap.add_argument("--jobs", default=str(ROOT / "data/processed/p003/fwd_jobs.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke 用に先頭 N ジョブだけ")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_MAX_WORKERS", 8)) // 2)
    ap.add_argument("--sparse-k", type=int, default=100)
    ap.add_argument("--feat-cache", type=int, default=8192,
                    help="worker ごとの featurize の cache の件数。件数で数えるので大きな構造が続くと worker 1 つで 40 GB に"
                         "育つ (PROP-140 の 42 万構造、8 worker で 320 GB)。並びは (原子数, smi) で同じ構造の CE は隣り合うので小さくてよい")
    a = ap.parse_args()
    out = Path(a.out)
    logf = open(str(out) + ".log", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    import rdkit
    log(f"rdkit {rdkit.__version__} torch {torch.__version__} cuda {torch.cuda.is_available()}")
    assert rdkit.__version__.startswith("2025.03"), "ms-pred は RDKit 2025.03 を要求"
    jobs = pd.read_parquet(a.jobs)
    if a.limit:
        jobs = jobs.head(a.limit)
    cs = [canon(s) for s in jobs["smiles"]]
    jobs["csmi"] = [c for c, _ in cs]
    jobs["status"] = [r for _, r in cs]
    ok = jobs[jobs["status"] == "ok"]
    log(f"jobs {len(jobs)} ok {len(ok)} status {jobs['status'].value_counts().to_dict()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.model == "glacier":
        pred = run_glacier(ok, device, a.bs, a.workers, a.sparse_k, log, a.feat_cache)
    else:
        pred = run_iceberg(ok, device, a.bs, a.sparse_k, log)
    jobs.loc[jobs["status"].eq("ok") & ~jobs["job"].isin(list(pred)), "status"] = "no_output"
    jobs["mz"] = [pred[j][0].tolist() if j in pred else None for j in jobs["job"]]
    jobs["it"] = [pred[j][1].tolist() if j in pred else None for j in jobs["job"]]
    n_ok = int(jobs["mz"].notna().sum())
    assert n_ok > 0, "予測が 0 件 (配線切れ)"
    jobs[["job", "status", "mz", "it"]].to_parquet(out, index=False)
    meta = {"model": a.model, "n_jobs": int(len(jobs)), "n_pred": n_ok, "status": jobs["status"].value_counts().to_dict(),
            "ms_pred_commit": "708148c2a8eb0c32120644436fefd2fe90cd2214", "ckpt": {k: str(v) for k, v in CKPT.items()},
            "sparse_k": a.sparse_k, "deterministic": False}
    json.dump(meta, open(str(out) + ".done", "w"), ensure_ascii=False, indent=1)
    log(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
