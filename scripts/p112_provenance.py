"""PROP-112 段 2b: assets v3 の PROVENANCE.md を v2 の物 (experiments/evidence/p104-s2/PROVENANCE.md) から書き換える (置換ごとに一致 1 を assert)。
埋めた物: S7 の Kaggle 版と CSV の sha256 (#1 の一部)、fp-models-v2・iceberg・glacier の Kaggle 版 (#2、Kaggle API 2026-10-30 で全て version 1 のみ)、
fp-models-v2 の出どころ (c1028-C の書き込み案 docs/analysis/fp-models-v2-provenance.md)、S9 MultiMS2 と ranker v2 の生成コード、#7 の扱い。
出力: experiments/evidence/p112-smoke/PROVENANCE.md (コンペデータを含まない記述だけ)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p112_provenance.py
"""
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
SRC = WT / 'experiments/evidence/p104-s2/PROVENANCE.md'
DST = WT / 'experiments/evidence/p112-smoke/PROVENANCE.md'
s = SRC.read_text()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:120])
    s = s.replace(old, new)


rep("""DRAFT, 2026-10-27 (PROP-104 c1027-C). It covers the four private Kaggle Datasets the notebook reads:
`kanekotakafumi/casmi26-p103-assets` (version 2 = this version, 9 unused third-party weight files removed),
`casmi26-p103-pctier`, `casmi26-p103-pcl`, `casmi26-p103-own`.""",
    """2026-10-30 (PROP-112; first draft 2026-10-27, PROP-104 c1027-C). It covers the four private Kaggle Datasets the notebook reads:
`kanekotakafumi/casmi26-p103-assets` (version 3 = this version; version 2 removed 9 unused third-party weight files,
version 3 changes only this file and `MANIFEST.json`), `casmi26-p103-pctier`, `casmi26-p103-pcl`,
`casmi26-p103-own` (version 2: engine-1 ranker retrained with MultiMS2 spectra added, §2d).""")
rep("""| S7 | PubChemLite, as the filtered CSV `pubchemlite_filtered.csv` of Kaggle Dataset `cosmicbe/casmi26-pubchemlite` | Kaggle version UNKNOWN (要確認); PubChemLite release UNKNOWN (要確認) | 2026-10-19 (file mtime) |""",
    """| S7 | PubChemLite, as the filtered CSV `pubchemlite_filtered.csv` of Kaggle Dataset `cosmicbe/casmi26-pubchemlite` | Kaggle **version 1** (the only version; last updated 2026-09-19, Kaggle API 2026-10-30); PubChemLite release UNKNOWN (要確認: the dataset description is empty) | 2026-10-19 (file mtime) |""")
rep("""| sha256 UNKNOWN (要確認) | PCL bank |""",
    """| sha256 `4a2d111a1fd63e993f65beed48745df0dbc7590993199f968beed392551ec2fc` (local file, 32,686,644 bytes) | PCL bank |""")
rep("""| S8 | DreaMS self-supervised checkpoint""",
    """| S9 | MultiMS2 spectral library (Povoa Correia, Rutz, Zamboni; ETH Zurich IMSB), MS/MS of standards on SCIEX ZenoTOF 7600 | Zenodo 10.5281/zenodo.17250693 v2.0.0 (2025-10-02); obtained as the rows with `source == multims2` of Kaggle Dataset `sergiomalv/casmi-open-msms-spectra` (`public_spectra.parquet`, sha256 `11b2cb81…e131`) | 2026-10-09 (Kaggle API download, `data/external/open_msms/`) | https://zenodo.org/records/17250693 ; https://www.kaggle.com/datasets/sergiomalv/casmi-open-msms-spectra | CC0-1.0 (Zenodo record; the parquet's per-row `licence` column is `CC0-1.0` for all 18,544 MultiMS2 rows). GigaScience doi:10.1093/gigascience/giag069 | sha256 of the parquet (above) | engine-1 ranker training rows (MM2-B, §2d) |
| S8 | DreaMS self-supervised checkpoint""")
rep("""| `prvsiyan/casmi26-fp-models-v2` weights (FP logits for 12 of the 31 columns) | `scripts/p103_s1_o5rows.py` | third-party weights, also shipped unchanged (§3) |""",
    """| `prvsiyan/casmi26-fp-models-v2` weights (FP logits for 12 of the 31 columns) | `scripts/p103_s1_o5rows.py` | third-party weights, also shipped unchanged; their version, sha256, training code and inputs are in §3 |""")
rep("""| `casmi26-fp-models-v2/fp_single_s2.pt`, `fp_merged_m1.pt` | Kaggle `prvsiyan/casmi26-fp-models-v2`, version UNKNOWN (要確認); trained on competition train (training code: `cubres/enveda-casmi-2026` legacy-v2) | 2026-10-03 (file mtime) |""",
    """| `casmi26-fp-models-v2/fp_single_s2.pt`, `fp_merged_m1.pt` | Kaggle `prvsiyan/casmi26-fp-models-v2` **version 1** (the only version; created 2026-09-16), sha256 `c19aa290…b614a` / `261529c8…8294` (= the dataset card). Training code: https://github.com/cubres/enveda-casmi-2026 , `reproduction/legacy-v2/checkpoint_lineage/original_sources/` (`train_fp3.py` = S2, `train_fp4.py` = M1, `fpmodel.py`; commit `242e4b3c`, 2026-10-25) with the preparation code in `reproduction/legacy-v2/public_source/`. Training inputs: Kaggle `prvsiyan/casmi26-spec-fp` version 1 and `prvsiyan/casmi26-pool` version 1, built from the competition `train.parquet` and COCONUT 2.0 (CSV 09-2026, CC0). Retraining is not bit-identical (seed set after model construction); the hosts state this is sufficient (discussion 748882, 2026-10-27) | 2026-10-03 (file mtime) |""")
rep("""via Kaggle `ahmedberatozer/casmi26-iceberg` (version UNKNOWN (要確認))""",
    """via Kaggle `ahmedberatozer/casmi26-iceberg` **version 1** (the only version; last updated 2026-09-26, Kaggle API 2026-10-30)""")
rep("""via Kaggle `ahmedberatozer/casmi26-glacier` (version UNKNOWN (要確認))""",
    """via Kaggle `ahmedberatozer/casmi26-glacier` **version 1** (the only version; last updated 2026-09-28, Kaggle API 2026-10-30)""")
rep("""| `p103_p2nodv_s11.pkl` | engine-1 LightGBM ranker, 141 features (no derivation features), seeds 0–3 | `scripts/p100_prep.py` (training queries) → `scripts/p103_s2_i11.py` (re-index to pool_v1) → `scripts/p103_s2_p2_chain.sh` (`scripts/p100_rows.py --mode rows --fp own` → `scripts/p102_dcol.py` (D columns from our D) → `scripts/p102_s1_rows_fn.py` (fragnet columns)) → `scripts/p103_s3_nodv.py --stage train` | S0, pool_v1, our Q/D/fragnet tables |""",
    """| `p103_p2nodv_s11.pkl` (version 2, PROP-112; sha256 `87fcb3e3…ee4f`) | engine-1 LightGBM LambdaRank ranker, 141 features (no derivation features), seeds 0–3, 500 rounds. Training rows = (a) the competition-train rows of the version-1 ranker (6,694 query groups, weight 1) + (b) 1,180 MultiMS2 queries (half B of our structure-cluster split `mm2_split_v1`; weight 0.15 × 6,694 / n_B) whose candidate `mass_ppm` is shifted so the true candidate's ppm follows the train-row distribution (quantile map) | (a) as in version 1: `scripts/p100_prep.py` (training queries) → `scripts/p103_s2_i11.py` (re-index to pool_v1) → `scripts/p103_s2_p2_chain.sh` (`scripts/p100_rows.py --mode rows --fp own` → `scripts/p102_dcol.py` (D columns) → `scripts/p102_s1_rows_fn.py` (fragnet columns)). (b) `scripts/p110_panel.py` (MultiMS2 rows of S9, split `mm2_split_v1`) → `scripts/p111_bpanel.py` (half B as query dirs) → `scripts/p111_chain.sh` (runs the notebook's engine 1 up to the ranker input, `scripts/p111_e1_nb.py`, to capture the 141 features) → `scripts/p111_train.py --stage rows` (label = metric-key match). Training: `scripts/p112_train9c.py` (ppm alignment + LightGBM; reproduces the shipped booster strings exactly) → `scripts/p112_harm.py --stage wrap` (stores the boosters in the version-1 dict layout: `features`, `params`, `rounds`) | S0, S9, pool_v1, our Q/D/fragnet tables |""")
rep("""| `LICENSE-NOTICE.txt` | DreaMS attribution (MIT) | written by hand | — |""",
    """| `LICENSE-NOTICE.txt` | DreaMS attribution (MIT) and the MultiMS2 (CC0-1.0) statement for the ranker (version 2) | written by hand (version-2 sentence by `scripts/p112_own.py`) | — |""")
rep("""The whole Dataset is assembled by `scripts/p103_s3_assets.py` (version 1) and `scripts/p104_c_assets.py` (version 2).""",
    """The whole Dataset is assembled by `scripts/p103_s3_assets.py` (version 1), `scripts/p104_c_assets.py` (version 2) and
`scripts/p112_assets.py` (version 3: this file and `MANIFEST.json` only). `casmi26-p103-own` version 2 is assembled by `scripts/p112_own.py`.""")
rep("""S8 DreaMS ssl ─► D (fine-tuned on S0)
```""", """S8 DreaMS ssl ─► D (fine-tuned on S0)
S9 MultiMS2 (half B) ─► engine-1 ranker rows (with S0 rows) ─► ranker (own v2)
```""")
rep("""1. S7 PubChemLite: version of the Kaggle Dataset `cosmicbe/casmi26-pubchemlite` that was downloaded, the PubChemLite
   release it was filtered from, the filtering rule used by cosmicbe, and the sha256 of `pubchemlite_filtered.csv`.
2. Kaggle versions of `prvsiyan/casmi26-fp-models-v2`, `ahmedberatozer/casmi26-iceberg` and
   `ahmedberatozer/casmi26-glacier` (only the local download date 2026-10-03 is recorded).
3. License of the ICEBERG/GLACIER packaging code (runners and shims; Kaggle label "other").
4. License of the engine-2 feature functions from the public notebook code (Apache-2.0 assumed).
5. Exact server release dates of S1–S3 rely on preserved file mtimes; the download date relies on a marker file mtime.
6. S0 and S4 download dates rely on file mtimes only.
7. Public link to the repository that holds `scripts/` (to be added before publication).""",
    """1. S7 PubChemLite: the PubChemLite release that `cosmicbe` filtered and the filtering rule (the Kaggle dataset
   description is empty). Resolved in version 3: Kaggle version 1 (the only version) and the CSV's sha256 (§1).
2. Resolved in version 3: `prvsiyan/casmi26-fp-models-v2`, `ahmedberatozer/casmi26-iceberg` and
   `ahmedberatozer/casmi26-glacier` are each at version 1, their only version, last updated before our download (§3);
   the fp-models-v2 training code and inputs are in §3.
3. License of the ICEBERG/GLACIER packaging code (runners and shims; Kaggle label "other") — open; it bears on prize
   eligibility only.
4. License of the engine-2 feature functions from the public notebook code (Apache-2.0 assumed) — open, same scope as 3.
5. Exact server release dates of S1–S3 rely on preserved file mtimes; the download date relies on a marker file mtime
   (recorded as such; no other evidence exists).
6. S0 and S4 download dates rely on file mtimes only (recorded as such).
7. Public link to the repository that holds `scripts/`: the repository will be made public after the competition deadline.""")
assert 'version UNKNOWN' not in s
DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(s)
print('[p112 provenance]', DST, len(s), 'UNKNOWN 残り', s.count('UNKNOWN'))
