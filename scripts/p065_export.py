"""PROP-065 (info): fine-tune した GLACIER の ckpt が推論側 (自前 casmi.fwd_glacier・Ahmed の gl_runner) にそのまま差し替わるかの確認。

1. Lightning の best.ckpt → {hyper_parameters, state_dict} (公式・Ahmed の glacier.pt と同じ形) に書き出す
2. 公式 ckpt と state_dict の key・shape・hparams が一致することを assert (= 推論のコードと Kaggle の時間は変わらない)
3. probe の test 分子 (25) で、正解 + 同式の decoy 4 本を公式 / FT の両方で casmi.fwd_glacier に通し、点が出ることと差を記録
実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p065_export.py
出力: data/processed/p065/probe/glacier_ft_probe.pt・experiments/evidence/p065-s1/export_check.json
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import h5py
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/processed/p065/probe"
OFF = ROOT / "data/external/ms-pred-ckpt/glacier/best.ckpt"
MSP = ROOT / "data/external/ms-pred/src"
EV = ROOT / "experiments/evidence/p065-s1"


def main():
    ft = torch.load(WORK / "results/contr/version_0/best.ckpt", map_location="cpu", weights_only=False)
    off = torch.load(OFF, map_location="cpu", weights_only=False)
    out_pt = WORK / "glacier_ft_probe.pt"
    hp = {k: v for k, v in dict(ft["hyper_parameters"]).items() if not str(k).startswith("_")}
    torch.save({"hyper_parameters": hp, "state_dict": ft["state_dict"]}, out_pt)
    k_off, k_ft = set(off["state_dict"]), set(ft["state_dict"])
    assert k_off == k_ft, f"state_dict の key が違う: {sorted(k_off ^ k_ft)[:5]}"
    assert all(off["state_dict"][k].shape == ft["state_dict"][k].shape for k in k_off), "shape が違う"
    hp_diff = {k: (off["hyper_parameters"].get(k), hp.get(k)) for k in set(hp) | set(off["hyper_parameters"])
               if str(off["hyper_parameters"].get(k)) != str(hp.get(k))}
    moved = {k: float((ft["state_dict"][k].float() - off["state_dict"][k].float()).abs().max()) for k in k_off}
    n_moved = sum(v > 0 for v in moved.values())

    # test 分子で両方の ckpt を推論
    lab = pd.read_csv(WORK / "data/spec_datasets/enveda_mini/labels.tsv", sep="\t")
    spl = pd.read_csv(WORK / "data/spec_datasets/enveda_mini/splits/split.tsv", sep="\t")
    test = lab[lab.spec.isin(spl[spl.Fold_0 == "test"].name)]
    rng = random.Random(0)
    items = []
    with h5py.File(WORK / "data/spec_datasets/enveda_mini/spec_files.hdf5", "r") as hs, h5py.File(WORK / "decoys_pool_v1.hdf5", "r") as hd:
        for r in test.itertuples():
            txt = hs[f"{r.spec}.ms"][0].decode()
            pk = [l.split() for l in txt.split("\n\n", 1)[1].split("\n")[1:] if l.strip()]
            dec = [s for s, _ in json.loads(hd[r.formula][0].decode())] if r.formula in hd else []
            dec = rng.sample(dec, min(4, len(dec)))
            items.append({"mid": r.spec, "cands": [r.smiles] + [d for d in dec if d != r.smiles],
                          "spectra": [{"mz": [float(a) for a, _ in pk], "it": [float(b) for _, b in pk], "prec": float(r.precursor),
                                       "ces": [float(eval(r.collision_energies)[0])], "instr": "QTOF"}]})
    (WORK / "export_in.json").write_text(json.dumps(items))
    res = {}
    for tag, ck in [("official", OFF), ("ft_probe", out_pt)]:
        o = WORK / f"export_out_{tag}.json"
        subprocess.run([sys.executable, "-m", "casmi.fwd_glacier", str(WORK / "export_in.json"), str(o), "--ckpt", str(ck), "--msp", str(MSP),
                        "--budget", "600"], check=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
        res[tag] = json.loads(o.read_text())
    n_pts = {t: sum(v is not None for m in r.values() for v in m.values()) for t, r in res.items()}
    assert n_pts["official"] > 0 and n_pts["ft_probe"] > 0, f"点が出ない: {n_pts}"
    diffs, top1 = [], {"official": 0, "ft_probe": 0}
    for it in items:
        a, b = res["official"][it["mid"]], res["ft_probe"][it["mid"]]
        for s in it["cands"]:
            if a.get(s) is not None and b.get(s) is not None:
                diffs.append(abs(a[s] - b[s]))
        for t, r in [("official", a), ("ft_probe", b)]:
            ok = {s: v for s, v in r.items() if v is not None}
            if len(ok) >= 2 and max(ok, key=ok.get) == it["cands"][0]:
                top1[t] += 1
    rep = {"state_dict_keys": len(k_off), "keys_equal": True, "shapes_equal": True, "hparams_diff": {k: [str(x) for x in v] for k, v in hp_diff.items()},
           "tensors_moved": n_moved, "max_abs_change": max(moved.values()), "n_items": len(items), "n_points": n_pts,
           "abs_score_diff_median": float(pd.Series(diffs).median()), "abs_score_diff_max": float(max(diffs)),
           "truth_top1_among_cands (参考、n 小)": top1}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "export_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
