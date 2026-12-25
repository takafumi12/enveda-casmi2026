#!/usr/bin/env python3
"""提出 Notebook 用の Kaggle Dataset の中身を data/processed/kaggle_assets/<版>/ に組む (--variant a = PROP-002 #6、afull = PROP-007、p1 = PROP-008 P1)。

中身 (a / afull は全て自前で作ったもの + CC0 の COCONUT。p1 だけは LB probe 用に公開 FPNet 対 (CC0) と pool の 6,930 bit FP を含む):
  casmi/                       src/casmi の写し (推論コード、MIT 予定)
  train_structures.parquet     train の normalized_smiles → metric_key / 式 / 単同位体質量 / 電荷 (コンペデータ由来、NB の計算時間短縮)
  coconut_2026-10.parquet      COCONUT 2.0 (CC0) を標準化・key 化した表 (scripts/build_coconut.py)
  excluded_rows.parquet        label 衝突 44 行 (参照から除く)
  fpnet_*.pt                   FPNet (a: 学習 fold の偶奇 half 2 本、afull: train 全体 1 本)
  ranker_s{0,1,2}.txt          LightGBM ranker (a: panel 用モデル、afull: train 全体)
  manifest.json                版・sha256・由来
  dataset-metadata.json        `kaggle datasets create` 用 (private)
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P002 = ROOT / "data" / "processed" / "p002"
# 版: a = PROP-002 の評価用モデル (OOF FPNet 2 本 + ranker 3 本)、afull = PROP-007 の全 train 学習 (FPNet = 全 train の 2-fold OOF 2 本 + ranker 3 本)
VARIANTS = {
    "a": {"out": "casmi26-p002-a", "slug": "casmi26-p002-a-assets", "prop": "PROP-002",
          "fpnet": [P002 / "fpnet_h0.pt", P002 / "fpnet_h1.pt"], "ranker": [P002 / "ranker" / f"model_s{s}.txt" for s in (0, 1, 2)],
          "model": "A (4 チャネル + LightGBM lambdarank)"},
    "afull": {"out": "casmi26-p007-afull", "slug": "casmi26-p007-afull-assets", "prop": "PROP-007",
              "fpnet": [ROOT / "data/processed/p007/fpnet_h0.pt", ROOT / "data/processed/p007/fpnet_h1.pt"],
              "ranker": [ROOT / "data/processed/p007/ranker" / f"model_s{s}.txt" for s in (0, 1, 2)],
              "model": "A-full (A と同じ構成を train 全体で学習)"},
    # PROP-008 P1 (LB probe): A の FPNet を公開 FPNet 対 (prvsiyan/casmi26-fp-models-v2、CC0) に差し替え、ranker は同じ学習分子で学習し直し
    "p1": {"out": "casmi26-p008-p1", "slug": "casmi26-p008-p1-assets", "prop": "PROP-008",
           "fpnet": [ROOT / "data/processed/p008/public/fpnet/fp_single_s2.pt",
                     ROOT / "data/processed/p008/public/fpnet/fp_merged_m1.pt"],
           "ranker": [ROOT / "data/processed/p008/p1/ranker" / f"model_s{s}.txt" for s in (0, 1, 2)],
           "model": "A + 公開 FPNet 対 (P1 probe、ranker 再学習)", "fpnet_kind": "public_pair",
           "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
           "weights_source": "FPNet = prvsiyan/casmi26-fp-models-v2 (Kaggle CC0、コンペ train で学習)、ranker = 自前学習 (PROP-008)"},
    # PROP-008 ③④ (A'): FPNet ブロックを自前で学習 (公開仕様、split_v2 の学習 fold、OOF 2 half × single/merged)、ranker は OOF 特徴で学習し直し
    "own": {"out": "casmi26-p008-own", "slug": "casmi26-p008-own-assets", "prop": "PROP-008",
            "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_h{h}.pt" for h in (0, 1) for v in ("single", "merged")],
            "ranker": [ROOT / "data/processed/p008/own/ranker" / f"model_s{s}.txt" for s in (0, 1, 2)],
            "model": "A' (A + 自前学習の FPNet ブロック: 6,930 bit・同窓 decoy softmax CE・single/merged の対 × OOF 2 half)",
            "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
            "weights_source": "FPNet・ranker とも自前学習 (PROP-008、split_v2 の学習 fold)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)"},
    # PROP-016: A' (FPNet 4 本 + 決定的設定 run1 の ranker 5 本平均 — 判定方式 v3) + 上限つき PubChem (前段の A の FPNet 2 本)。
    # PubChem の索引は別の Dataset (casmi26-pubchem-idx、scripts/p016_build_index_ds.py)
    "p016": {"out": "casmi26-p016", "slug": "casmi26-p016-assets", "prop": "PROP-016",
             "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_h{h}.pt" for h in (0, 1) for v in ("single", "merged")],
             "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
             "model": "A' (自前 FPNet ブロック + 決定的設定の ranker 5 本平均) + 上限つき PubChem (K=3・間隔 2・5 本・FPNet 順)",
             "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
             "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
             "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "index_dataset": "casmi26-pubchem-idx"},
             "weights_source": "FPNet・ranker とも自前学習 (PROP-008・判定方式 v3 の決定的設定)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)。PubChem は NCBI (台帳: 要確認の但し書き)"},
    # PROP-017 R1: PROP-016 と同じモデル + PubChem 専用 ranker (学習 fold 0-3、seed 0-4 の score 平均)。後段の上位 100 本で特徴、上位 50 本を並べる
    "p017": {"out": "casmi26-p017", "slug": "casmi26-p017-assets", "prop": "PROP-017",
             "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_h{h}.pt" for h in (0, 1) for v in ("single", "merged")],
             "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
             "model": "A' (自前 FPNet ブロック + 決定的設定の ranker 5 本平均) + 上限つき PubChem (K=3・間隔 2・5 本) + PubChem 専用 ranker (m=50)",
             "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
             "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
             "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
             "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
             "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
             "weights_source": "FPNet・ranker・PubChem ranker とも自前学習 (PROP-008・判定方式 v3・PROP-017)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)。PubChem は NCBI (台帳: 要確認の但し書き)"},
    # PROP-020 F100+R1: PROP-017 (p017) と同じ構成で、A' 側と PubChem 2 段目・R1 の特徴の FPNet を F100×2 の 2 対平均に替えた版。
    # PubChem 1 段目 (A の FPNet)・R1 (PubChem 専用 ranker、学習行は A' の OOF のまま — 学習し直さない)・A' の ranker は p017 と同じ
    "f100r1": {"out": "casmi26-p020-f100r1", "slug": "casmi26-p020-f100r1-assets", "prop": "PROP-020",
               "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
               "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
               "model": "PROP-017 R1 (A' の ranker 5 本平均 + 上限つき PubChem + PubChem 専用 ranker m=50) の FPNet を F100×2 に (PROP-020)",
               "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
               "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
               "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
               "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
               "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
               "weights_source": "FPNet・ranker・PubChem ranker とも自前学習 (PROP-008・PROP-017・PROP-020)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)。PubChem は NCBI (台帳: 要確認の但し書き)"},
    # PROP-035 段 1: f100r1 と同じモデル・資産。違いは推論コード (a_infer.predict の engine2 / fuse_e2) だけ。E2 の資産は別 Dataset
    # casmi26-p035-e2-assets (scripts/p035_build_e2_assets.py)、融合の mode (c1 / c2) は NB 側で指定
    "p035": {"out": "casmi26-p035", "slug": "casmi26-p035-assets", "prop": "PROP-035",
             "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
             "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
             "model": "PROP-020 F100+R1 + 公開 engine 2 (E2 単独 = C1 / E2 主 + 自前 α 0.6 の RRF = C2) の後に R1 を固定枠へ (PROP-035 段 1)",
             "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
             "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
             "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
             "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
             "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
             "weights_source": "自前部分は f100r1 と同じ (PROP-008・PROP-017・PROP-020)。engine 2 の資産 (prvsiyan CC0・CC BY・ChEBI/LM host 可・megayak CC0) は別 Dataset casmi26-p035-e2-assets"},
    # PROP-039: p035 と同じ資産で、自前 engine の ranker を X (27 特徴 + D の dfp_* 4 列、data/processed/p039/rank) に替え、
    # D (fine-tune 済み DreaMS + FP head、p038_head.py の d1_s0_e2.pt) を足す。E2・PubChem は p035 と同じ
    "p039c2": {"out": "casmi26-p039", "slug": "casmi26-p039-assets", "prop": "PROP-039",
               "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
               "ranker": [ROOT / "data/processed/p039/rank/models" / f"A_X_s{s}.txt" for s in (0, 1, 2, 3, 4)],
               "dreams_head": ROOT / "data/processed/p038/head/d1_s0_e2.pt",
               "model": "PROP-035 C2 (E2 主 + 自前 F100 α 0.6 の RRF + R1) の自前 engine の ranker を X (+ DreaMS の dfp_* 4 列) に (PROP-039)",
               "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
               "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
               "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
               "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
               "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
               "weights_source": "自前部分は p035 と同じ + ranker X (PROP-039、split_v2 の学習 fold) + D = DreaMS ssl_model (Zenodo 10997887 CC BY 4.0 / HF MIT、host 名指し可 745841) を train の学習 fold で fine-tune (PROP-038)"},
    # PROP-039 受け手 C1 用: p035 と同じ資産 (自前 engine の ranker は A のまま) で、R1 を D の特徴つき (r1d、scripts/p039_r1d.py) に替え、
    # D の重みを足す
    "p039c1": {"out": "casmi26-p039c1", "slug": "casmi26-p039c1-assets", "prop": "PROP-039",
               "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
               "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
               "dreams_head": ROOT / "data/processed/p038/head/d1_s0_e2.pt",
               "model": "PROP-035 C1 (E2 + R1) の R1 を D の特徴 (d2_pct・dgap2・d2_s2_pct) つきで学び直したもの (PROP-039)",
               "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
               "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
               "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
               "pc_ranker": [ROOT / "data/processed/p039/r1d" / f"r1d_m50_s{s}.txt" for s in range(5)],
               "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
               "pc_features_extra": ["d2_pct", "dgap2", "d2_s2_pct"],
               "weights_source": "自前部分は p035 と同じ + R1 を D の特徴つきで学び直し (PROP-039、split_v2 の学習 fold 0-3) + D = DreaMS ssl_model (Zenodo 10997887 CC BY 4.0 / HF MIT、host 名指し可 745841) を train の学習 fold で fine-tune (PROP-038)"},
    # PROP-035 段 2: p035 と同じモデル。違いは推論コード (casmi.e2_post・popularity・fwd_glacier、pubchem_list の pop union)。
    # GLACIER の site・ckpt は casmi26-p035-fwd、popularity は casmi26-p035-pop (どちらも別 Dataset)
    "p035s2": {"out": "casmi26-p035s2", "slug": "casmi26-p035s2-assets", "prop": "PROP-035",
               "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
               "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
               "model": "PROP-035 段 2: C1 (E2 + R1) + popularity (E2 の list に μ 0.25、R1 に λ 0.25・union 200) + 公式 GLACIER ([M+H]+、同式内 λ 1.0)",
               "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
               "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
               "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
               "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
               "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
               "weights_source": "自前部分は f100r1 と同じ。E2 は casmi26-p035-e2-assets、GLACIER は casmi26-p035-fwd (ms-pred 公式)、popularity は casmi26-p035-pop (NCBI)"},
    # PROP-035 段 2・3 の共通の版 (p035s2 + popularity の高速化 + 昇格)
    "p035s3": {"out": "casmi26-p035s3", "slug": "casmi26-p035s3-assets", "prop": "PROP-035",
               "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
               "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
               "model": "PROP-035 段 2・3 (popularity の引き当てを高速化、昇格の配線を追加。既定は off): C1 (E2 + R1) + popularity (E2 の list に μ 0.25、R1 に λ 0.25・union 200) + 公式 GLACIER ([M+H]+、同式内 λ 1.0)",
               "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
               "a_fpnet": [ROOT / "data/processed/p002/fpnet_h0.pt", ROOT / "data/processed/p002/fpnet_h1.pt"],
               "pubchem": {"k1": 2000, "n": 5, "K": 3, "s": 2, "m": 50, "m_feat": 100, "index_dataset": "casmi26-pubchem-idx"},
               "pc_ranker": [ROOT / "data/processed/p017/ranker" / f"r1_m50_s{s}.txt" for s in range(5)],
               "pc_features": ROOT / "experiments/evidence/p017-g0/features.json",
               "weights_source": "自前部分は f100r1 と同じ。E2 は casmi26-p035-e2-assets、GLACIER は casmi26-p035-fwd (ms-pred 公式)、popularity は casmi26-p035-pop (NCBI)"},
    # PROP-020 F100×2: J・test 側の FPNet = 学習 fold 0-4 全量の対 × seed 2 (7・17) の平均、ranker = A' の決定的設定 5 本平均 (判定方式 v3)
    "f100": {"out": "casmi26-p020-f100", "slug": "casmi26-p020-f100-assets", "prop": "PROP-020",
             "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_all_s{s}.pt" for s in (7, 17) for v in ("single", "merged")],
             "ranker": [ROOT / "data/processed/ranker_det_v1/run1/models" / f"A_s{s}.txt" for s in (0, 1, 2, 3, 4)],
             "model": "A' の ranker 5 本平均 + 学習 fold 全量の FPNet 対 × seed 2 (PROP-020 F100×2)",
             "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
             "weights_source": "FPNet・ranker とも自前学習 (PROP-008・PROP-020、split_v2 の学習 fold)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)"},
    # PROP-014 w probe: A' と同じモデル (FPNet 4 本 + ranker s0-2 の 3 本平均)。違いは推論コードの lib_demote_theta だけ (NB 側で指定)
    "p014probe": {"out": "casmi26-p014-probe", "slug": "casmi26-p014-probe-assets", "prop": "PROP-014",
                  "fpnet": [ROOT / "data/processed/p008/fpnet" / f"fp_{v}_h{h}.pt" for h in (0, 1) for v in ("single", "merged")],
                  "ranker": [ROOT / "data/processed/p008/own/ranker" / f"model_s{s}.txt" for s in (0, 1, 2)],
                  "model": "A' (PROP-008) + PROP-014 w probe (train 参照 cos ≥ θ の候補を降格)",
                  "fpnet_kind": "public_pair", "pool_fp_model": ROOT / "data/processed/p008/p1/pool_submit_fp6930.npy",
                  "weights_source": "FPNet・ranker とも自前学習 (PROP-008、split_v2 の学習 fold)。bit 定義 fp_bits.npy は prvsiyan/coconut-casmi26-candidates (CC BY 4.0)"},
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="a", choices=sorted(VARIANTS))
    a = ap.parse_args()
    v = VARIANTS[a.variant]
    OUT = ROOT / "data" / "processed" / "kaggle_assets" / v["out"]
    SLUG = v["slug"]
    for p in v["fpnet"] + v["ranker"]:
        assert p.exists(), f"モデルが無い: {p}"
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "casmi", OUT / "casmi", ignore=shutil.ignore_patterns("__pycache__"))
    g = pd.read_parquet(ROOT / "data/processed/splits/split_v2/groups.parquet",
                        columns=["normalized_smiles", "metric_key", "formula_rdkit", "mono_mass", "net_charge"])
    g.to_parquet(OUT / "train_structures.parquet", index=False)
    shutil.copy(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet", OUT / "coconut_2026-10.parquet")
    shutil.copy(ROOT / "data/processed/splits/split_v2/excluded_rows.parquet", OUT / "excluded_rows.parquet")
    extra = {}
    if v.get("fpnet_kind") == "public_pair":
        import numpy as np

        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from casmi import a_infer

        co = pd.read_parquet(ROOT / "data/processed/candidate_db/coconut_2026-10.parquet")
        pool = a_infer.build_pool(g, co)
        fpm = np.load(v["pool_fp_model"], mmap_mode="r")
        assert len(fpm) == len(pool), (len(fpm), len(pool))
        shutil.copy(v["pool_fp_model"], OUT / "pool_fp6930.npy")
        shutil.copy(ROOT / "data/processed/p008/public/coco/fp_bits.npy", OUT / "fp_bits.npy")  # 抜き取り再計算の照合用
        # pool の並びが NB 実行時と同じことを key 列の sha256 で照合する (FP は pidx 順)
        extra = {"fpnet_kind": "public_pair", "pool_fp_model": "pool_fp6930.npy", "pool_n": int(len(pool)),
                 "pool_keys_sha256": hashlib.sha256("\n".join(pool["key"]).encode()).hexdigest()}
    fp_names = [p.name for p in v["fpnet"]]
    for p in v["fpnet"]:
        shutil.copy(p, OUT / p.name)
    if v.get("a_fpnet"):   # PROP-016: 前段の A の FPNet
        for i, p in enumerate(v["a_fpnet"]):
            shutil.copy(p, OUT / f"fpnet_a_h{i}.pt")
        extra.update(a_fpnet=[f"fpnet_a_h{i}.pt" for i in range(len(v["a_fpnet"]))], pubchem=v["pubchem"])
        if not (OUT / "fp_bits.npy").exists():
            shutil.copy(ROOT / "data/processed/p008/public/coco/fp_bits.npy", OUT / "fp_bits.npy")
    if v.get("pc_ranker"):   # PROP-017: PubChem 専用 ranker と凍結した特徴
        names = []
        for i, p in enumerate(v["pc_ranker"]):
            assert p.exists(), f"PubChem ranker が無い: {p}"
            names.append(f"pc_ranker_s{i}.txt")
            shutil.copy(p, OUT / names[-1])
        extra["pubchem"] = dict(v["pubchem"], ranker=names,
                                features=json.load(open(v["pc_features"]))["frozen"]["pc"] + v.get("pc_features_extra", []))
    if v.get("dreams_head"):   # PROP-039: D の重み (backbone + FP head)
        assert v["dreams_head"].exists(), v["dreams_head"]
        shutil.copy(v["dreams_head"], OUT / "dreams_head.pt")
        extra["dreams_head"] = "dreams_head.pt"
    rk_names = []
    for i, p in enumerate(v["ranker"]):
        rk_names.append(f"ranker_s{i}.txt")
        shutil.copy(p, OUT / rk_names[-1])
    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    man = {"prop": v["prop"], "model": v["model"], "split": "split_v2",
           "fpnet": fp_names, "ranker": rk_names,
           "sources": {"coconut": "COCONUT 2.0 2026-10 dump (CC0、coconut.naturalproducts.net)",
                       "train_structures": "コンペ train.parquet 由来",
                       "weights": v.get("weights_source", f"自前学習 ({v['prop']})")},
           **extra,
           "sha256": {str(p.relative_to(OUT)): sha(p) for p in files}}
    json.dump(man, open(OUT / "manifest.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"title": SLUG, "id": f"kanekotakafumi/{SLUG}", "licenses": [{"name": "other"}]},
              open(OUT / "dataset-metadata.json", "w"), indent=1)
    print(f"{OUT}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
