"""PROP-067 中止条件と忘却の診断: 公式 ckpt と FT の best.ckpt の val loss を、E・O の val と MSG の val に分けて測る。**.venv_fwd、GPU**。

ms-pred の train_contr_joint.train_model() と同じ dataset の作り方 (IntenContrDataset、fix_decoys=True、num_fixed_decoys 5、
学習の decoy 表、loader は単一プロセス) で、val の 2 つの部分集合それぞれに pl.Trainer.validate を当てる。decoy の引きは seed 固定で両 ckpt 同じ。
出力: experiments/evidence/p067-train/valsplit_<tag>.json
実行: CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p067_valsplit.py --tag F25_s1 --arm F25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/external/ms-pred/src"))
WORK = ROOT / "data/processed/p067/work"
OFF = ROOT / "data/external/ms-pred-ckpt/glacier/best.ckpt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arm", required=True)
    a = ap.parse_args()
    import pandas as pd
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader
    from ms_pred import common
    from ms_pred.glacier import joint_model
    from ms_pred.glacier.dataset import IntenContrDataset, TreeProcessor
    os.chdir(WORK)
    ds = Path("data/spec_datasets/p067")
    df = pd.read_csv(ds / f"labels_{a.arm}.tsv", sep="\t")
    spl = pd.read_csv(ds / f"splits/{a.arm}.tsv", sep="\t")
    val = set(spl[spl.Fold_0 == "val"].name)
    df = df[df.spec.isin(val)]
    parts = {"EO": df[~df.spec.str.startswith("MassSpecGym")], "MSG": df[df.spec.str.startswith("MassSpecGym")]}
    h5 = ds / "magma_outputs/magma_tree_with_inten.hdf5"
    names = {Path(i).stem: i for i in common.HDF5Dataset(h5).get_all_names()}
    tp = TreeProcessor(pe_embed_k=14, root_encode="graphormer", embed_elem_group=True, multi_hop_max_dist=10)
    res = {"tag": a.tag}
    for ck_tag, ck in (("official", OFF), (a.tag, sorted((WORK / f"results/{a.tag}/run2").glob("version_*/best.ckpt"), key=lambda p: p.stat().st_mtime)[-1])):
        model = joint_model.JointModel.load_from_checkpoint(str(ck))
        model.contr_threshold = 0.4                  # train_contr_joint が学習時に上書きする値と同じ
        for pname, sub in parts.items():
            pl.seed_everything(0)
            d = IntenContrDataset(sub, magma_h5=h5, magma_map=names, num_workers=0, root_encode="graphormer", embed_elem_group=True,
                                  tree_processor=tp, datatype="HDF5", num_decoys=5, pubchem_path=str(ROOT / "data/processed/p067/decoys_train_v2.hdf5"),
                                  all_decoy_nums=20, fix_decoys=True)
            dl = DataLoader(d, num_workers=0, collate_fn=d.get_collate_fn(), shuffle=False, batch_size=16)   # 単一プロセス = decoy の引きが seed 0 で両 ckpt 同じ
            tr = pl.Trainer(accelerator="gpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False)
            r = tr.validate(model, dl, verbose=False)[0]
            res.setdefault(ck_tag, {})[pname] = {k: float(v) for k, v in r.items()} | {"n": len(d)}
            print(ck_tag, pname, res[ck_tag][pname], flush=True)
    eo_off, eo_ft = res["official"]["EO"]["val_loss"], res[a.tag]["EO"]["val_loss"]
    res["abort_eo_not_below_official"] = bool(eo_ft >= eo_off)
    res["msg_val_ratio_ft_over_official"] = res[a.tag]["MSG"]["val_loss"] / res["official"]["MSG"]["val_loss"]
    out = ROOT / f"experiments/evidence/p067-train/valsplit_{a.tag}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
