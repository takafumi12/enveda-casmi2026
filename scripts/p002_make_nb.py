#!/usr/bin/env python3
"""提出雛形 (notebooks/submit_template.ipynb) から A 系の提出 Notebook を生成する (--variant a = PROP-002 #6、afull = PROP-007)。

雛形の「入力パス解決・rdkit offline install・key 関数・提出検証」cell はそのまま使い、
ダミー予測の cell を A の推論 (`casmi.a_infer`、Dataset `casmi26-p002-a-assets` 同梱のコード) に差し替える。
出力: notebooks/submit_p002_a.ipynb (a) / notebooks/submit_p007_afull.ipynb (afull)。期待 sha256 は data/processed/kaggle_assets/<版>/ から埋め込む
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TPL = ROOT / "notebooks" / "submit_template.ipynb"

MD = """# Enveda CASMI 2026 — A (PROP-002 基準線)

- 4 チャネル (library 検索 / analog 伝播 / FPNet / MetFrag-lite) + LightGBM lambdarank (seed 3 本の平均)
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。参照 = 全 train spectrum (label 衝突 44 行を除く)
- モデル (FPNet 2 本・ranker 3 本) は panel 評価に使ったものそのまま (学習 fold で学習)。重み・コードは自前 Dataset `casmi26-p002-a-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。fallback (未知 adduct・窓の拡大) は件数を `run_stats.json` に出す
"""

MD_FULL = """# Enveda CASMI 2026 — A-full (PROP-007: A を train 全体で学習)

- 構成は A (PROP-002) と同じ: 4 チャネル (library 検索 / analog 伝播 / FPNet / MetFrag-lite) + LightGBM lambdarank (seed 3 本の平均)
- 違いはモデルの学習データだけ: train 全体 (判定用の構造 J を含む、label 衝突 44 行だけ除く) で学習。FPNet は構造 group の偶奇で 2-fold にした 2 本の平均 (ranker の学習行と同じ「自分を見ていない model」の出力)、ranker は 3 本
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。参照 = 全 train spectrum。重み・コードは自前 Dataset `casmi26-p007-afull-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。fallback (未知 adduct・窓の拡大) は件数を `run_stats.json` に出す
"""

MD_P1 = """# Enveda CASMI 2026 — PROP-008 P1 (LB probe): A + 公開 FPNet 対

- A (PROP-002) と同じ 4 チャネル + LightGBM lambdarank (seed 3 本)。**違いは FPNet だけ**: 自前 FPNet (ECFP4 2048・BCE) を
  公開 FPNet 対 (prvsiyan/casmi26-fp-models-v2、Kaggle 表記 CC0: 1 spectrum ずつ学習した single + 融合入力で学習した merged、
  6,930 bit) に差し替え、ranker を A と同じ学習分子で学習し直した
- 目的は部品の帰属 (LB で A 0.254 との差を見る)。最終提出の候補ではない
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。重み・コード・pool の 6,930 bit FP は Dataset `casmi26-p008-p1-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。fallback は件数を `run_stats.json` に出す
"""

MD_OWN = """# Enveda CASMI 2026 — PROP-008 A' (A + 自前学習の FPNet ブロック)

- A (PROP-002) と同じ 4 チャネル + LightGBM lambdarank (seed 3 本)。FPNet だけを、公開 analog-propagation NB の学習仕様
  (6,930 bit・同じ ±10 ppm 窓の decoy との softmax CE・augmentation・single / merged 入力の 2 view) で**自前に学習した**ものに置き換えた
  (split_v2 の学習 fold、構造 group の偶奇で 2 half → 4 本。推論は 2 half の平均)。ranker は自分を見ていない half の出力で学習し直した
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。重み・コード・pool の 6,930 bit FP は Dataset `casmi26-p008-own-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。fallback は件数を `run_stats.json` に出す
"""

MD_P014 = """# Enveda CASMI 2026 — PROP-014 w probe (info 提出、LB は下がる前提)

- A' (PROP-008) と同じモデル (FPNet 4 本 + LightGBM lambdarank seed 0-2 の 3 本平均)。**違いは並べ替えだけ**: train の参照 spectrum と
  cos ≥ θ (__THETA__) の候補を最後尾へ送る (θ は学習 fold 4 の class 1 模擬で正解の 95% を降格する値、J を見ずに固定)
- 目的: LB(probe) − LB(A' 0.279) ≈ w·Δc1 から、test のうち正解構造の参照が train にある割合 w を推定する (情報のための 1 本)
- 配線の検査: 降格を含む分子の割合が [0.15, 1.0] を外れたら停止 (降格 0 件を「w ≈ 0」と読み違えないため)
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。重み・コード・pool の 6,930 bit FP は Dataset `casmi26-p014-probe-assets`
"""

MD_P016 = """# Enveda CASMI 2026 — PROP-016 A' + 上限つき PubChem

- A' (PROP-008: 4 チャネル + 自前学習の FPNet ブロック) の ranker を判定方式 v3 の決定的設定 5 本 (seed 0-4) の score 平均にしたもの
- **PubChem の候補を A' の上位 3 件の下の固定枠 (位置 4, 6, 8, 10, 12) にだけ差し込む** (PROP-016、J-alt +0.0183 [+0.0142, +0.0222]、
  J-np −0.0077・J-c1 −0.0039 は非劣性の範囲で算術どおり)。PubChem の候補 = 質量窓 (±10 ppm) → A の FPNet (ECFP4) で上位 2,000 行
  → A' の FPNet (6,930 bit) で並べ、A' の候補と metric key で重複除去した上位 5 本
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓 + PubChem (NCBI、別 Dataset `casmi26-pubchem-idx`)。重み・コードは Dataset `casmi26-p016-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。PubChem の差し込みの件数を `run_stats.json` に出し、ほぼ 0 件なら止める
"""

MD_P017 = """# Enveda CASMI 2026 — PROP-017 A' + 上限つき PubChem + PubChem 専用 ranker

- PROP-016 (A' の決定的 ranker 5 本平均 + PubChem を A' の上位 3 件の下の固定枠 4, 6, 8, 10, 12 に差し込み) と同じ枠
- **PubChem の中の順を PubChem 専用 ranker (PROP-017 R1) で並べ替える**: 後段 (A' の FPNet) の上位 100 本で特徴を作り、上位 50 本を
  ranker (LightGBM lambdarank、学習 fold の PubChem の候補どうしで学習、seed 0-4 の score 平均) で並べた先頭 5 本を差し込む。
  特徴 = FPNet の対数尤度と順位・MetFrag・A' の FPNet 上位 5 件との類縁・窓の行数 (由来・library の特徴は使わない)。J-alt +0.0048 [+0.0030, +0.0067] (R0 比)
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓 + PubChem (NCBI、別 Dataset `casmi26-pubchem-idx`)。重み・コードは Dataset `casmi26-p017-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。PubChem の差し込み・並べ替えの件数を `run_stats.json` に出し、ほぼ 0 件なら止める
"""

CELL_PUBCHEM = '''# PROP-016: PubChem の索引 (別 Dataset) の場所と版の照合、差し込みの設定
import numpy as np  # noqa: E402

PC_DIR = os.path.dirname(find_one("hform.npy"))
EXPECTED_PC_MANIFEST_SHA256 = "__PC_MANIFEST_SHA__"
_got = _sha256(os.path.join(PC_DIR, "manifest.json"))
assert _got == EXPECTED_PC_MANIFEST_SHA256, f"PubChem 索引の Dataset の版が NB と違う: {_got[:12]}"
_pcm = json.load(open(os.path.join(PC_DIR, "manifest.json")))
for _f in ("mass.npy", "off.npy", "charge.npy", "DONE"):   # smiles / cid / hform (4-7 GB) は大きいので大きさだけ照合
    assert _sha256(os.path.join(PC_DIR, _f)) == _pcm["sha256"][_f], f"PubChem 索引のファイルが manifest と違う: {_f}"
_pc = assets["pubchem"]
assert _pc and assets["a_fpnet"], "資産に PubChem の設定 / A の FPNet が無い"
_kw = dict(_kw, pubchem={"index_dir": PC_DIR, "a_fpnet": assets["a_fpnet"], "bits_pub": np.load(os.path.join(ASSET_DIR, "fp_bits.npy")),
                         "k1": _pc["k1"], "n": _pc["n"], "K": _pc["K"], "s": _pc["s"],
                         # PROP-017 R1: PubChem 専用 ranker (manifest にあるときだけ)
                         **({"ranker": [os.path.join(ASSET_DIR, f) for f in _pc["ranker"]], "features": _pc["features"],
                             "m": _pc["m"], "m_feat": _pc["m_feat"]} if _pc.get("ranker") else {})})
print("PUBCHEM", PC_DIR, {k: _pc[k] for k in ("k1", "n", "K", "s")})
'''

CELL_PUBCHEM_CHECK = '''# PROP-016 配線の検査: PubChem の候補を差し込めた分子の割合 (hidden test の rerun のログは見られないので、外れたら止める)
_n_mol = sub["molecule_id"].nunique()
STATS["pubchem"] = {k: st[k] for k in ("pubchem_molecules", "pubchem_inserted", "pubchem_window_empty")}
print("PUBCHEM_STATS", STATS["pubchem"], "/ 分子", _n_mol)
assert st["pubchem_molecules"] >= 0.8 * _n_mol, f"PubChem の候補を差し込めた分子が少なすぎる: {st['pubchem_molecules']}/{_n_mol}"
if _pc.get("ranker"):   # PROP-017: ranker で並べ替えた分子 (PubChem の候補がある分子は全部のはず)
    STATS["pubchem"].update({k: st[k] for k in ("pubchem_ranked_molecules", "pubchem_ranked_candidates")})
    print("PUBCHEM_RANK", {k: st[k] for k in ("pubchem_ranked_molecules", "pubchem_ranked_candidates")})
    assert st["pubchem_ranked_molecules"] == st["pubchem_molecules"], "PubChem ranker を通らなかった分子がある"
'''

MD_F100 = """# Enveda CASMI 2026 — PROP-020 F100×2 (A' + 学習量 100% の FPNet)

- A' (PROP-008) の 4 チャネル + LightGBM lambdarank (決定的設定の 5 本平均 — 判定方式 v3)。FPNet だけを、学習 fold 0-4 の全構造で学習した
  対 (single + merged) × seed 2 の平均に替えた (A' は OOF の片 half 学習の 2 対)。ranker は A' のまま
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓。重み・コード・pool の 6,930 bit FP は Dataset `casmi26-p020-f100-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。fallback は件数を `run_stats.json` に出す
"""

MD_F100R1 = """# Enveda CASMI 2026 — PROP-020 F100+R1 (PROP-017 R1 の FPNet を F100×2 に)

- PROP-017 R1 (A' の決定的 ranker 5 本平均 + PubChem を固定枠 4, 6, 8, 10, 12 に差し込み + PubChem 専用 ranker で並べ替え) と同じ構成
- **FPNet だけを F100×2 (学習 fold 0-4 の全構造で学習した対 × seed 2 の平均) に替えた**: A' 側の特徴・PubChem の 2 段目の並び・PubChem 専用
  ranker の FPNet 特徴が F100×2 になる。PubChem の 1 段目 (A の FPNet)・A' の ranker・PubChem 専用 ranker は PROP-017 のまま (学習し直していない)
- 候補 = 全 train 構造 ∪ COCONUT 2.0 (CC0) の ±10 ppm 窓 + PubChem (NCBI、別 Dataset `casmi26-pubchem-idx`)。重み・コードは Dataset `casmi26-p020-f100r1-assets`
- internet off。提出前に stereo 除去・metric key 重複除去・検証。PubChem の差し込み・並べ替えの件数を `run_stats.json` に出し、ほぼ 0 件なら止める
"""

MD_P035 = """# Enveda CASMI 2026 — PROP-035 段 1: 自前 F100+R1 + 公開 engine 2 (規約に確実に合う系統)

- 自前 F100+R1 (PROP-020) に、公開 engine 2 (prvsiyan → megayak → seyit の two-ranker + ChEBI/LIPID MAPS + AFIX、b421 cell 6 のコードを無改変)
  を subprocess で足す。C1 = E2 の上位 40 をそのまま主 list に / C2 = E2 主 (1/(3+r)) + 自前 F100 の上位 40 (0.6/(3+r)) の RRF。
  そのあと PROP-017 R1 の PubChem を固定枠 4, 6, 8, 10, 12 に差し込む (融合 list と同じ構造は除く)
- Ahmed の Dataset は使わない。E2 の資産は Dataset `casmi26-p035-e2-assets` (prvsiyan CC0・CC BY・ChEBI/LM (host 可 745841)・megayak CC0)、
  自前の重み・コードは `casmi26-p035-assets`、PubChem は `casmi26-pubchem-idx` (NCBI)
- internet off。提出前に stereo 除去・metric key 重複除去・検証。E2・融合・PubChem の件数を `run_stats.json` に出し、外れたら止める
"""

MD_P039 = """# Enveda CASMI 2026 — PROP-039: PROP-035 C2 + DreaMS の FP 特徴 (規約に確実に合う系統)

- PROP-035 C2 (自前 F100+R1 + 公開 engine 2 の RRF) の自前 engine の ranker を X に替える: 27 特徴に、fine-tune 済み DreaMS (ssl_model を
  train の学習 fold で fine-tune、正イオン・precursor ≤ 1000 の spectrum だけ) の FP の対数尤度 4 列 (dfp_*) を足して学び直した LambdaMART
- 資産: 自前の重み・コード・D は `casmi26-p039-assets`、E2 は `casmi26-p035-e2-assets`、PubChem は `casmi26-pubchem-idx`。Ahmed の Dataset は使わない
- internet off。提出前に stereo 除去・metric key 重複除去・検証。D・E2・融合・PubChem の件数を `run_stats.json` に出し、外れたら止める
"""

VARIANTS = {
    "a": {"out": ROOT / "notebooks" / "submit_p002_a.ipynb", "assets": ROOT / "data/processed/kaggle_assets/casmi26-p002-a",
          "md": MD},
    "afull": {"out": ROOT / "notebooks" / "submit_p007_afull.ipynb",
              "assets": ROOT / "data/processed/kaggle_assets/casmi26-p007-afull", "md": MD_FULL},
    "p1": {"out": ROOT / "notebooks" / "submit_p008_p1.ipynb", "assets": ROOT / "data/processed/kaggle_assets/casmi26-p008-p1",
           "md": MD_P1},
    "f100": {"out": ROOT / "notebooks" / "submit_p020_f100.ipynb", "assets": ROOT / "data/processed/kaggle_assets/casmi26-p020-f100",
             "md": MD_F100},
    "own": {"out": ROOT / "notebooks" / "submit_p008_own.ipynb", "assets": ROOT / "data/processed/kaggle_assets/casmi26-p008-own",
            "md": MD_OWN},
    "p016": {"out": ROOT / "notebooks" / "submit_p016_capped.ipynb",
             "assets": ROOT / "data/processed/kaggle_assets/casmi26-p016", "md": MD_P016,
             "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p017": {"out": ROOT / "notebooks" / "submit_p017_pcrank.ipynb",
             "assets": ROOT / "data/processed/kaggle_assets/casmi26-p017", "md": MD_P017,
             "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p035s3": {"out": ROOT / "notebooks" / "submit_p035s3_base.ipynb",
               "assets": ROOT / "data/processed/kaggle_assets/casmi26-p035s3", "md": MD_P035,
               "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p035s2": {"out": ROOT / "notebooks" / "submit_p035s2_base.ipynb",
               "assets": ROOT / "data/processed/kaggle_assets/casmi26-p035s2", "md": MD_P035,
               "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p035": {"out": ROOT / "notebooks" / "submit_p035_base.ipynb",
             "assets": ROOT / "data/processed/kaggle_assets/casmi26-p035", "md": MD_P035,
             "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p039c2": {"out": ROOT / "notebooks" / "submit_p039_base.ipynb",
               "assets": ROOT / "data/processed/kaggle_assets/casmi26-p039", "md": MD_P039,
               "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "p039c1": {"out": ROOT / "notebooks" / "submit_p039c1_base.ipynb",
               "assets": ROOT / "data/processed/kaggle_assets/casmi26-p039c1", "md": MD_P039.replace(
                   "自前 engine の ranker を X に替える", "R1 (PubChem 専用 ranker) を D の特徴つきで学び直したものに替える (受け手 C1)").replace(
                   "casmi26-p039-assets", "casmi26-p039c1-assets"),
               "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    "f100r1": {"out": ROOT / "notebooks" / "submit_p020_f100r1.ipynb",
               "assets": ROOT / "data/processed/kaggle_assets/casmi26-p020-f100r1", "md": MD_F100R1,
               "pc_assets": ROOT / "data/processed/kaggle_assets/casmi26-pubchem-idx"},
    # PROP-014: θ は gate 0 (ledger p014-g0) で固定した値。--theta-none は identity smoke 用 (A' と同じ出力になるはず)
    "p014probe": {"out": ROOT / "notebooks" / "submit_p014_probe.ipynb",
                  "assets": ROOT / "data/processed/kaggle_assets/casmi26-p014-probe", "md": MD_P014,
                  "probe_theta": 0.19385498762130737},
}

CELL_LOAD = '''# A の資産 (自前 Dataset) とコード
ASSET_DIR = os.path.dirname(os.path.dirname(find_one("casmi/a_infer.py")))
# 期待 sha256 は NB 生成時に埋め込んだ値 (scripts/p002_make_nb.py)。Dataset 同梱の manifest とだけ照合すると、
# 旧版 Dataset は旧版 manifest と一致して通ってしまう (自己参照 — kernel v2 で実際に旧版が mount され KeyError)。
# a_infer を import する前に、この NB 自身が持つ値で照合する
import hashlib  # noqa: E402

EXPECTED_MANIFEST_SHA256 = "__MANIFEST_SHA__"
EXPECTED_FILES_SHA256 = __FILES_SHA__


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


_got = _sha256(os.path.join(ASSET_DIR, "manifest.json"))
assert _got == EXPECTED_MANIFEST_SHA256, (
    f"資産 Dataset の版が NB と違う: manifest.json の sha256 {_got[:12]} != 期待 {EXPECTED_MANIFEST_SHA256[:12]} "
    "(Dataset の新版が未処理のまま旧版が mount された可能性 — 新版の処理を待って再実行)")
_bad = [r for r, s in EXPECTED_FILES_SHA256.items()
        if not os.path.exists(os.path.join(ASSET_DIR, r)) or _sha256(os.path.join(ASSET_DIR, r)) != s]
assert not _bad, f"資産 Dataset のファイルが NB の期待と違う: {_bad[:10]}"
print(f"LOADED assets 版照合 manifest {_got[:12]} + {len(EXPECTED_FILES_SHA256)} ファイル一致 (NB 埋め込みの期待値)")
sys.path.insert(0, ASSET_DIR)
from casmi import a_infer  # noqa: E402

assets = a_infer.load_assets(ASSET_DIR)
print("assets", json.dumps({k: v for k, v in assets["manifest"].items() if k != "sha256"}, ensure_ascii=False))
test = pd.read_parquet(os.path.join(COMP_DIR, "test.parquet"))
mol_ids = test["molecule_id"].unique().tolist()
print(f"LOADED test spectra={len(test):,} molecules={len(mol_ids):,}")
STATS.update(test_spectra=len(test), test_molecules=len(mol_ids))
assert len(test) > 0 and len(mol_ids) > 0, "test 0 件"
'''

CELL_REF = '''# 参照 (全 train の pp_v1 peak と 2 格子の bin 行列) と pool (全 train ∪ COCONUT)
ref = a_infer.RefLib(TRAIN_PATH, assets["structures"], assets["excluded_rows"])
pool = a_infer.build_pool(assets["structures"], assets["coconut"])
pool_fp = a_infer.fingerprints(pool["smiles"].tolist(), workers=min(os.cpu_count(), 8), ctx="fork")  # torch import 前
print(f"LOADED train rows={len(ref.meta):,} / pool={len(pool):,}")
STATS.update(train_rows=len(ref.meta), pool=len(pool))
assert len(ref.meta) > 2_000_000 and len(pool) > 600_000
_kw = {}
if assets.get("fpnet_kind", "a") == "public_pair":  # PROP-008 P1: pool の並びが資産の 6,930 bit FP と同じか (key 列の sha256)
    import hashlib  # noqa: E402

    _ks = hashlib.sha256("\\n".join(pool["key"]).encode()).hexdigest()
    assert _ks == assets["manifest"]["pool_keys_sha256"], "pool の並びが資産の FP と違う"
    # 抜き取り 256 行の FP をこの環境の rdkit で計算し直して資産と照合 (bit 定義・rdkit 版・並びのずれを止める)
    import numpy as np  # noqa: E402
    from casmi.channels.pubfp import fingerprints_pub  # noqa: E402

    _ix = np.random.default_rng(0).choice(len(pool), 256, replace=False)
    _re = fingerprints_pub(pool["smiles"].to_numpy()[_ix].tolist(), np.load(os.path.join(ASSET_DIR, "fp_bits.npy")),
                           workers=2, ctx="fork")
    _neq = int((_re != assets["pool_fp_model"][_ix]).any(1).sum())
    assert _neq == 0, f"pool の 6,930 bit FP が資産と {_neq}/256 行で不一致"
    print(f"LOADED pool_fp_model {assets['pool_fp_model'].shape} / pool key sha256 一致 / 抜き取り 256 行の FP 一致")
    _kw = {"fpnet_kind": "public_pair", "pool_fp_model": assets["pool_fp_model"]}
'''

CELL_PRED = '''import torch  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
sub, st = a_infer.predict(test, ref, pool, pool_fp, assets["fpnet"], assets["ranker"], device=DEVICE, stats={}, **_kw)
STATS["fallback"] = st
print("FALLBACK", json.dumps(st, ensure_ascii=False))
# 未知 adduct の fallback 率と最初の窓の成功率に閾値 (review I4。可視 test は 0 件 / 1.0)
assert st["unknown_adduct_frac"] <= 0.05, f"未知 adduct が多すぎる: {st['unknown_adducts']}"
assert st["frac_molecules_first_window_ok"] >= 0.9, st
print(f"fallback 率: 未知 adduct {st['unknown_adduct_frac']:.3%} (正 {st['unknown_adduct_spectra_pos']} / 負 "
      f"{st['unknown_adduct_spectra_neg']})、10 ppm 窓の成功 {st['frac_molecules_first_window_ok']:.3f}、"
      f"peak 0 の spectrum {st['zero_peak_spectra']}")
nc = sub["smiles"].str.count(";") + 1
print(f"候補数/分子 min={nc.min()} median={nc.median():g} max={nc.max()}")
assert nc.min() > 0
import resource  # noqa: E402

STATS["maxrss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)  # Linux: KB 単位
print(f"ピークメモリ (maxrss) {STATS['maxrss_gb']} GB")
'''


CELL_PROBE = '''# PROP-014 w probe: train 参照 cos ≥ θ の候補を降格 (θ = None なら A' と同じ並び — identity smoke 用)
PROBE_THETA = __THETA_PY__
_kw = dict(_kw, lib_demote_theta=PROBE_THETA)
print("PROBE_THETA", PROBE_THETA)
'''

CELL_PROBE_CHECK = '''# PROP-014 配線の検査: 降格を含む分子の割合 (hidden test の rerun のログは見られないので、外れたら止めて Scoring Error にする)
if PROBE_THETA is not None:
    _n = st["lib_demote_scored_molecules"]
    _frac = st["lib_demote_molecules"] / max(_n, 1)
    STATS["lib_demote"] = {"molecules": st["lib_demote_molecules"], "scored": _n, "frac": _frac,
                           "candidates": st["lib_demote_candidates"]}
    print(f"LIB_DEMOTE 降格を含む分子 {st['lib_demote_molecules']}/{_n} ({_frac:.3f})、降格した候補 {st['lib_demote_candidates']:,}")
    assert _n > 0 and 0.15 <= _frac <= 1.0, f"降格の割合が事前登録の範囲外: {_frac}"
'''


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="a", choices=sorted(VARIANTS))
    ap.add_argument("--theta-none", action="store_true", help="PROP-014: θ = None の identity 版を --out に書く")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    v = VARIANTS[args.variant]
    OUT, ASSETS = Path(args.out) if args.out else v["out"], v["assets"]
    nb = json.load(open(TPL))
    cells = nb["cells"]
    src = ["".join(c["source"]) for c in cells]
    # 雛形: [0] md / [1] パス / [2] rdkit / [3] key 関数・検証 / [4] 読み込み / [5] ダミー DB / [6] ダミー予測 / [7] 書き出し
    assert "COMP_DIR" in src[1] and "rdkit" in src[2] and "validate_submission" in src[3] and "submission.csv" in src[-1]

    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}

    # 期待 sha256 を NB に埋め込む (manifest に sha256 が無い = 旧形式なら生成を止める)
    import hashlib

    man_path = ASSETS / "manifest.json"
    man = json.load(open(man_path))
    assert isinstance(man.get("sha256"), dict) and man["sha256"], "manifest に sha256 が無い (資産を作り直せ)"
    msha = hashlib.sha256(man_path.read_bytes()).hexdigest()
    load = CELL_LOAD.replace("__MANIFEST_SHA__", msha).replace("__FILES_SHA__", json.dumps(man["sha256"], indent=1))
    md_text = v["md"]
    body = [code(load), code(CELL_REF), code(CELL_PRED)]
    if "pc_assets" in v:  # PROP-016: 推論の前に PubChem の設定を _kw に足し、推論の後で差し込みの件数を検査
        pc_sha = hashlib.sha256((v["pc_assets"] / "manifest.json").read_bytes()).hexdigest()
        body = [code(load), code(CELL_REF), code(CELL_PUBCHEM.replace("__PC_MANIFEST_SHA__", pc_sha)), code(CELL_PRED),
                code(CELL_PUBCHEM_CHECK)]
    if "probe_theta" in v:  # PROP-014: 推論の前に θ を _kw に足し、推論の後で降格の件数を検査
        th = None if args.theta_none else v["probe_theta"]
        md_text = md_text.replace("__THETA__", f"{th}")
        body = [code(load), code(CELL_REF), code(CELL_PROBE.replace("__THETA_PY__", repr(th))), code(CELL_PRED),
                code(CELL_PROBE_CHECK)]
    new = [{"cell_type": "markdown", "metadata": {}, "source": md_text.splitlines(True)}, cells[1], cells[2], cells[3],
           *body, cells[-1]]
    for c in new:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"] = new
    json.dump(nb, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(OUT)


if __name__ == "__main__":
    main()
