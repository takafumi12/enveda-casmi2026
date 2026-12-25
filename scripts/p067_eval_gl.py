"""PROP-067 評価の GL の点付け。**.venv_fwd 専用**。攻めの gl_runner (entropy、平均 CE の 5 eV 丸め) で ckpt だけ差し替える。

  --stage export  FT の best.ckpt → gl_runner の形 {hyper_parameters, state_dict} (data/processed/p067/ckpt/<tag>.pt)。
                  公式 best.ckpt・攻めの glacier.pt と key・shape・hparams が同じことを assert。公式 best.ckpt と glacier.pt の重みの一致も記録
  --stage items   評価の入力を作る (正解を見るのは「正解の SMILES を候補に入れる」ことだけ。順位・点は見ない)
                  J (J-np・J-e180・J-alt、t0 抽出): 候補 = 正解 + 評価 decoy (pool_v1 の J 以外・key の md5 末尾 bit 1・同式)
                    うち train に無い構造 (B1、≤ 20) と train の構造 (≤ 10) + A v2 の上位 25 (PROP-003 cand_table の in_rerank、J-alt・J-np)
                    → [M+H]+ の spectrum の item (mid) と [M+Na]+ の spectrum の item (mid|Na、正解 + decoy だけ)
                  mem (記憶の診断 N7): E・O の学習構造 各 1,000 の、学習に使わなかった [M+H]+ spectrum 1 本 + 正解 + B1 decoy ≤ 20
                  E180・MB116: p042 の再生 (*_ref) の ICE の候補 (= 攻めの cell 15 の gl_items と同じ候補集合)・[M+H]+ だけ
  --stage score --tag <tag> [--ckpt <pt>]   item 集合ごとに gl_fuse.run_gl を回す (--ckpt 無し = 攻めの glacier.pt = arm O)
出力: data/processed/p067/eval/{items_*.json,cand_meta.parquet}・data/processed/p067/gl/<tag>/<set>/gl_out.json・
      experiments/evidence/p067-eval/{export_<tag>.json,items_info.json,score_<tag>.json}
実行: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p067_eval_gl.py --stage score --tag O
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "data/processed/kaggle_assets/casmi26-p026-b420-assets"
ICE_PKG, GL_PKG = AS / "casmi26-iceberg", AS / "casmi26-glacier"
sys.path.insert(0, str(ICE_PKG))
sys.path.insert(0, str(GL_PKG))
SPLIT = ROOT / "data/processed/splits/split_v2"
P67 = ROOT / "data/processed/p067"
EVD = P67 / "eval"
EV = ROOT / "experiments/evidence/p067-eval"
OFF = ROOT / "data/external/ms-pred-ckpt/glacier/best.ckpt"
SITE = ROOT / "data/processed/p059/local/e180_400/kroot/kaggle/working/ice_site"
EXT = {"e180_400": "data/processed/p042/local/e180_400_ref", "e180_rest1172": "data/processed/p042/local/e180_rest1172_ref",
       "mb116": "data/processed/p042/local/mb116"}
WK = "kroot/kaggle/working"
H, NA = "[M+H]+", "[M+Na]+"
N_B1, N_TR, N_MEM = 20, 10, 1000
TE_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "instrument_type",
           "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]


def md5f(x) -> float:
    return int(hashlib.md5(str(x).encode()).hexdigest()[:12], 16) / 16 ** 12


def best_ckpt(tag):
    """results/<tag>/run2/version_*/best.ckpt の最も新しいもの (再開すると version が増える)。"""
    c = sorted((P67 / f"work/results/{tag}/run2").glob("version_*/best.ckpt"), key=lambda p: p.stat().st_mtime)
    assert c, f"best.ckpt が無い: {tag}"
    return c[-1]


def stage_export(tag):
    import torch
    src = best_ckpt(tag)
    ft = torch.load(src, map_location="cpu", weights_only=False)
    off = torch.load(OFF, map_location="cpu", weights_only=False)
    gl = torch.load(GL_PKG / "ckpt/glacier.pt", map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(ft["hyper_parameters"]).items() if not str(k).startswith("_")}
    out = P67 / f"ckpt/{tag}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hyper_parameters": hp, "state_dict": ft["state_dict"]}, out)
    chk = torch.load(out, map_location="cpu", weights_only=True)          # gl_runner と同じ読み方で読めること
    ko, kf, kg = set(off["state_dict"]), set(chk["state_dict"]), set(gl["state_dict"])
    assert ko == kf == kg, f"key が違う: {sorted(ko ^ kf)[:5]} {sorted(ko ^ kg)[:5]}"
    assert all(off["state_dict"][k].shape == chk["state_dict"][k].shape for k in ko), "shape が違う"
    hp_off = {k: v for k, v in dict(off["hyper_parameters"]).items() if not str(k).startswith("_")}
    hp_diff = {k: [str(hp_off.get(k)), str(hp.get(k))] for k in set(hp) | set(hp_off) if str(hp_off.get(k)) != str(hp.get(k))}
    moved = {k: float((chk["state_dict"][k].float() - off["state_dict"][k].float()).abs().max()) for k in ko}
    off_eq_gl = all(torch.equal(off["state_dict"][k].float(), gl["state_dict"][k].float()) for k in ko)
    rep = {"tag": tag, "src": str(src), "out": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "keys": len(ko),
           "hparams_diff_vs_official": hp_diff, "tensors_moved": int(sum(v > 0 for v in moved.values())),
           "max_abs_change": max(moved.values()), "official_best_equals_attack_glacier_pt": bool(off_eq_gl),
           "epoch": ft.get("epoch"), "global_step": ft.get("global_step")}
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"export_{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def train_rows_te(rows, extra):
    """train.parquet の行位置 → build_ice_input の形の DataFrame (molecule_id は extra で付ける)。"""
    rows = np.asarray(rows, np.int64)
    order = np.argsort(rows)
    t = pq.read_table(ROOT / "data/raw/train.parquet", columns=TE_COLS).take(rows[order]).to_pandas()
    t = t.iloc[np.argsort(order)].reset_index(drop=True)
    for k, v in extra.items():
        t[k] = v
    return t


def stage_items():
    import fuse as ice_fuse
    EVD.mkdir(parents=True, exist_ok=True)
    info = {}
    groups = pd.read_parquet(SPLIT / "groups.parquet", columns=["group_id", "metric_key", "normalized_smiles", "formula_rdkit", "fold"])
    g1 = groups.groupby("group_id", as_index=False).first()
    train_keys = set(groups[groups.fold.ne("J")].metric_key.dropna())
    msg_keys = set(pd.read_parquet(ROOT / "data/processed/p003/msg_keys.parquet").key.dropna())
    pool = pd.read_parquet(ROOT / "data/processed/candidate_db/pool_v1/pool.parquet", columns=["key", "smiles", "formula", "j_group"])
    pool = pool[pool.j_group.eq(-1)]
    pool = pool[pool.key.map(lambda k: int(hashlib.md5(str(k).encode()).hexdigest(), 16) & 1).eq(1)].copy()
    pool["in_train"] = pool.key.isin(train_keys)
    by_f = {f: g for f, g in pool.groupby("formula")}

    def decoys(mid, formula):
        g = by_f.get(formula)
        if g is None:
            return [], []
        g = g.assign(_o=[md5f(f"{mid}:{k}") for k in g.key]).sort_values("_o")
        return g[~g.in_train].head(N_B1), g[g.in_train].head(N_TR)

    meta_rows = []

    def add_meta(mid, panel, smis_roles):
        for s, role, key, intr in smis_roles:
            meta_rows.append({"mid": mid, "panel": panel, "smiles": s, "role": role, "key": key, "in_train": intr,
                              "in_msg": (key in msg_keys) if key else None})

    # J
    panels = pd.read_parquet(SPLIT / "panels.parquet")
    panels = panels[panels.panel.isin(["J-np", "J-e180", "J-alt"])].merge(g1[["group_id", "metric_key", "formula_rdkit"]], on="group_id")
    ps = pd.read_parquet(SPLIT / "panel_spectra.parquet")
    ps = ps[ps.molecule_id.isin(set(panels.molecule_id))]
    te = train_rows_te(ps.row.to_numpy(), {"molecule_id": ps.molecule_id.to_numpy()})
    cand = pd.read_parquet(ROOT / "data/processed/p003/cand_table.parquet")
    cand = cand[cand.in_rerank].sort_values(["qid", "a_pos"])
    av2 = {q: list(zip(g.smiles, g.key)) for q, g in cand.groupby("qid")}
    cands_h, cands_na = {}, {}
    for r in panels.itertuples():
        b1, tr = decoys(r.molecule_id, r.formula_rdkit)
        roles = [(r.truth_smiles, "truth", r.metric_key, False)]
        roles += [(s, "b1", k, False) for s, k in zip(getattr(b1, "smiles", []), getattr(b1, "key", []))]
        roles += [(s, "tr", k, True) for s, k in zip(getattr(tr, "smiles", []), getattr(tr, "key", []))]
        base = list(roles)
        roles += [(s, "av2", k, k in train_keys) for s, k in av2.get(f"{r.panel}:{r.molecule_id}", [])]
        seen, uniq = set(), []
        for x in roles:
            if x[0] not in seen:
                seen.add(x[0]); uniq.append(x)
        add_meta(r.molecule_id, r.panel, uniq)
        cands_h[r.molecule_id] = [x[0] for x in uniq]
        cands_na[r.molecule_id] = list(dict.fromkeys(x[0] for x in base))
    items_all = ice_fuse.build_ice_input(te, cands_h)
    it_h = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == H]) for it in items_all]
    it_h = [it for it in it_h if it["spectra"]]
    items_na = ice_fuse.build_ice_input(te, cands_na)
    it_na = [dict(it, mid=it["mid"] + "|Na", spectra=[s for s in it["spectra"] if s.get("adduct") == NA]) for it in items_na]
    it_na = [it for it in it_na if it["spectra"]]
    json.dump(it_h, open(EVD / "items_J.json", "w"))
    json.dump(it_na, open(EVD / "items_JNa.json", "w"))
    info["J"] = {"mol_H": len(it_h), "mol_Na": len(it_na), "cands_H": sum(len(i["cands"]) for i in it_h),
                 "cands_Na": sum(len(i["cands"]) for i in it_na)}

    # mem: 学習構造の、学習に使わなかった [M+H]+ spectrum
    sel = pd.read_parquet(P67 / "sel.parquet", columns=["row", "group_id", "layer", "val", "ce1", "fam"])
    used = set(sel.row)
    meta = pd.read_parquet(ROOT / "data/processed/train_meta.parquet", columns=["row", "adduct", "instrument_type", "ingest_lib"])
    rows = pd.read_parquet(SPLIT / "rows.parquet", columns=["row", "group_id", "fold", "label_conflict"])
    m = pd.concat([meta, rows[["group_id", "fold", "label_conflict"]]], axis=1)
    m = m[m.adduct.eq(H) & ~m.label_conflict & m.fold.ne("J") & ~m.row.isin(used)]
    mem_te, cands_mem = [], {}
    for layer in ("E", "O"):
        s = sel[(sel.layer == layer) & ~sel.val]
        gs = s.drop_duplicates("group_id").assign(_o=lambda d: [md5f(f"mem{layer}:{g}") for g in d.group_id]).sort_values("_o")
        alt = m[m.group_id.isin(set(gs.group_id))]
        if layer == "E":
            alt = alt[alt.ingest_lib.eq("enveda-180")]
        else:
            alt = alt[alt.ingest_lib.ne("enveda-180")]
        alt = alt.assign(_o=[md5f(f"memrow:{r}") for r in alt.row]).sort_values("_o").drop_duplicates("group_id")
        pick = gs[gs.group_id.isin(set(alt.group_id))].head(N_MEM)
        alt = alt.set_index("group_id").loc[pick.group_id]
        gg = g1.set_index("group_id").loc[pick.group_id]
        for gid, row, smi, key, f in zip(pick.group_id, alt.row, gg.normalized_smiles, gg.metric_key, gg.formula_rdkit):
            mid = f"mem{layer}:{gid}"
            b1, _ = decoys(mid, f)
            roles = [(smi, "truth", key, True)] + [(s_, "b1", k, False) for s_, k in zip(getattr(b1, "smiles", []), getattr(b1, "key", []))]
            add_meta(mid, f"mem-{layer}", roles)
            cands_mem[mid] = [x[0] for x in roles]
            mem_te.append((row, mid))
        info[f"mem_{layer}"] = int(len(pick))
    te_m = train_rows_te([r for r, _ in mem_te], {"molecule_id": [m_ for _, m_ in mem_te]})
    it_m = ice_fuse.build_ice_input(te_m, cands_mem)
    it_m = [it for it in it_m if it["spectra"]]
    json.dump(it_m, open(EVD / "items_mem.json", "w"))
    info["mem_items"] = len(it_m)

    # E180・MB116 (攻めの cell 15 の gl_items と同じ候補)
    for panel, work in EXT.items():
        wk = ROOT / work / WK
        ice = json.load(open(wk / "ice_work/ice_out.json"))
        tep = pd.read_parquet(ROOT / "data/processed/p033/panels" / panel / "test.parquet")
        cands = {m_: list(c) for m_, c in ice.items() if c}
        items = ice_fuse.build_ice_input(tep, cands)
        items = [dict(it, spectra=[s for s in it["spectra"] if s.get("adduct") == H]) for it in items]
        items = [it for it in items if it["spectra"]]
        json.dump(items, open(EVD / f"items_{panel}.json", "w"))
        info[panel] = {"mol": len(items), "cands": sum(len(i["cands"]) for i in items)}
    pd.DataFrame(meta_rows).to_parquet(EVD / "cand_meta.parquet", index=False)
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "items_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False, indent=1))


SETS = ["J", "JNa", "mem", "e180_400", "e180_rest1172", "mb116"]


def stage_score(tag, ckpt, sets):
    import gl_fuse
    assert os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "0"), "GPU 0 を避けて CUDA_VISIBLE_DEVICES を明示する"
    assert (SITE / ".ice_site_ok").exists(), f"site が無い: {SITE}"
    if tag != "O":
        assert ckpt and Path(ckpt).exists(), "FT の arm は --ckpt が要る"
    rep = {"tag": tag, "ckpt": ckpt or str(GL_PKG / "ckpt/glacier.pt")}
    for s in sets:
        items = json.load(open(EVD / f"items_{s}.json"))
        wd = P67 / f"gl/{tag}/{s}"
        wd.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        res = gl_fuse.run_gl(str(GL_PKG), items, workdir=str(wd), device="cuda", budget_s=1e6, site=str(SITE),
                             wheels=str(ICE_PKG / "wheels"), python=sys.executable, extra_args=(["--ckpt", ckpt] if ckpt else []))
        n_c = sum(len(it["cands"]) for it in items)
        n_sc = sum(v is not None for d in res.values() for v in d.values())
        n_nan = sum(v is not None and not np.isfinite(v) for d in res.values() for v in d.values())
        rep[s] = {"mol": len(items), "cands": n_c, "scored": n_sc, "nan": n_nan, "sec": round(time.time() - t0, 1),
                  "sec_per_mol": round((time.time() - t0) / max(1, len(items)), 3)}
        print(s, rep[s], flush=True)
        assert n_sc > 0.9 * n_c, f"{tag}/{s}: 点の付いた候補が少ない {n_sc}/{n_c}"
    EV.mkdir(parents=True, exist_ok=True)
    (EV / f"score_{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["export", "items", "score"], required=True)
    ap.add_argument("--tag")
    ap.add_argument("--ckpt")
    ap.add_argument("--sets", default=",".join(SETS))
    a = ap.parse_args()
    if a.stage == "export":
        stage_export(a.tag)
    elif a.stage == "items":
        stage_items()
    else:
        stage_score(a.tag, a.ckpt, a.sets.split(","))
