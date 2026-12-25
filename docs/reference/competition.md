# コンペ早見表 — Enveda CASMI 2026: Molecule ID From Mass Spectra

原典: `reference/pages/*.md` (Kaggle ページの取得物、2026-10-02)、公式 metric: `reference/metric/metric.py`。
本ファイルは要約。**端の挙動は公式 metric コードが正** (kaggriculture の「README より engine を信じる」と同じ原則)。

## 1. 基本

| 項目 | 値 |
|---|---|
| URL suffix | `enveda-CASMI26-molecule-id-mass-spectra` |
| 種別 | Featured / **Code competition (Notebook 提出)**、賞金 $50k (1 位 $16k … 5 位 $6k) |
| 期間 | 2026-09-14 開始 / **12-07 Entry・Team merge 締切** / **12-14 23:59 UTC 最終締切** |
| 提出上限 | **5 回/日**、最終選択 **2 本** (通常の code comp — kaggriculture の FIFO 枠ではない) |
| Notebook 制約 | CPU/GPU とも **≤ 9h**、**internet 無効**、出力 `submission.csv` |
| 外部データ | 無料・公開・全参加者が等しく入手可能なものは可。**商用利用/再配布を制限するライセンスは賞金対象外** (NIST は失格と host 明言) → `docs/reference/external-data-licenses.md` |
| 勝者ライセンス | MIT (学習コード・推論コード・環境記述の提出義務) |
| チーム | 最大 5 人 |
| LB 状況 (10-02) | 1 位 0.471、20 位 0.413、2,079 チーム。公開 NB 最高 ~0.40 (v4n fusion) |

## 2. タスク

LC-MS/MS スペクトル (1 分子あたり 1-16 本、中央値 3) から **分子ごとに** SMILES を最大 25 個、確度順に出す。

| 項目 | 値 |
|---|---|
| test | ~1,500 spectra / ~400 分子。**public LB は 31% (≈ 124 分子)、final (private) は残り 69% (≈ 276 分子)** (Leaderboard の表記「approximately 31% of the test data」、2026-10-28 確認)。**全て Bruker timsTOF**。単同位体質量 157-1,159 Da (中央値 348) |
| 可視 test.parquet | **train からの抜粋のダミー** — rerun 時に hidden test に差し替え。**統計を取るな** |
| adduct (test) | `[M+H]+ [M+NH4]+ [M-H2O+H]+ [M-2H2O+H]+ [M+Na]+ [M+K]+ [M-H]- [M-H2O-H]- [M+CH2O2-H]- [M+Cl]-` (10 種) |
| 化学空間 | 天然物 (植物・哺乳類・微生物)、仮説天然物、天然物類縁、天然に存在しうる合成物 |
| 前処理済み | 前駆体質量が構造と不整合なものは削除 / base peak < 1,000 counts 削除 / precursor+2 Da 超の peak 削除 |

### novelty 3 クラス (配分・所属は非公開)

| class | 定義 | 主ルート |
|---|---|---|
| 1 | 公開スペクトルライブラリに参照あり | train との spectral library 検索 |
| 2 | 構造は PubChem / COCONUT にあるがスペクトルなし | DB 候補検索 (質量/式) + ranker |
| 3 | PubChem に無い新規構造 | de novo 生成 / 類縁体改変 |

## 3. 評価: MRR@25

- 1 分子 = 最初の正解位置 r で 1/r、25 位内に無ければ 0。**public LB の 1 分子 ≈ 0.008** (n≈124)、private ≈ 0.0036 (n≈276)、test 全体 ≈ 0.0025 (n≈400)。2026-10-28 まで repo は public を ~400 分子と誤って置いていた
- 一致判定: **RDKit 2026.03.3 の `TautomerEnumerator().Canonicalize` → InChIKey 先頭 14 字**
- 🔴 **solution は stereo を除去してから canonicalize** (host 回答, discussion 744556)。予測側は除去されない →
  stereo 付き SMILES は tautomer 正規化後の key が変わりうる (実例あり) → **提出 SMILES は必ず stereo 除去**
- solution の `smiles` は `,` 区切りで複数正解を持ちうる (現状は 1 個想定)
- 予測側に無い molecule_id は 0 点 (エラーではない)。重複 id・null・26 個以上・空はエラー
- heavy-atom 組成 gate で高速化しているだけで、判定は key 一致のみ
- 候補の重複除去は **metric と同じ key で** (tautomer 違いで枠を浪費しない — 公開 discussion で 8% の分子に該当)

実装: `src/casmi/metric.py` (公式と同一 key 関数 + ローカル採点)。

## 4. データ

### train.parquet (~2.5M spectra / ~275k 構造、3.0 GB)

| ingest_lib | spectra | 構造 | 備考 |
|---|---|---|---|
| enveda-180 | 1,153,785 | 182,941 | **test と同じ timsTOF**。ただし合成ドラッグライク (化学空間が test と違う) |
| pluskal_ms2 (MSnLib) | 527,581 | 46,821 | Orbitrap、NCE |
| riken | 347,171 | 15,892 | 植物二次代謝物 |
| gnps | 220,849 | 45,750 | 天然物最大、最も不均質 |
| massbank / mona / spectraverse / msdial | 10 万-4 万 | 9-12k | |
| drug_plus / masaryk | ~2.5k / 652 | | |
| **enveda-np-examples** | 1,151 | 250 | **test に最も近い** (同装置・同パイプラインの天然物)。開発 panel の核 |

列: test 12 列 (`molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities, base_peak_intensity, adduct,
ionization_mode, instrument_type, precursor_mz, collision_energy_ev, collision_energy_orig, *_units`) +
train 追加 (`normalized_smiles` = label、`inchikey`、`inchikey14`、`molecular_formula`、`ingest_lib`、`adduct_orig`、
`precursor_error_ppm`、`num_peaks`)。

- 衝突エネルギーは **`collision_energy_ev` を使う** (NCE は近似換算、unit 不明は null)
- 既知の汚れ: 同一スペクトルで別ラベル 22 組 (msdial vs riken、discussion 744446) / 正イオンモードの
  enveda-180 m/z が +0.49 mDa ずれる疑い (校正の電子質量、discussion 743395、host 調査中)

## 5. 公開 discussion から得た事実 (未検証 — 自前で再測するまで「参考」)

| 主張 | 出典 | 我々の扱い |
|---|---|---|
| DB ルートの誤りの 98% は**同一分子式の異性体**。式・質量窓はレバーでない | 743254 | 開発指標に「同式異性体 panel」を持つ |
| timsTOF の前駆体誤差は 99% が 5 ppm 内 | 743254 | 質量窓の初期値 |
| ranker の seed 差で holdout ±0.007。< 0.005 は追うな | 743254 | eval-protocol のノイズ床初期値 |
| 「真構造を DB から消す」novel 模擬は到達率を ~3 倍過大評価 | 743254 | class 3 の評価に注意 |
| PubChem が held-out の ~96% を含むが候補 ~10,000/分子 | 744417 | 候補生成より ranker が律速 |
| 構造に依存する証拠 (in-silico fragmentation) が異性体分離に効く | 743254 | 主施策候補 |
| 公開 holdout と timsTOF NP panel は LB 予測で食い違うことがある | 743254 | 両 panel を常に併記 |

## 6. CLI 早見表

```bash
K=/path/to/enveda/scripts/kg.sh     # kaggle CLI wrapper (orbit_wars venv の kaggle)
$K competitions leaderboard enveda-CASMI26-molecule-id-mass-spectra -s | head
$K competitions submissions enveda-CASMI26-molecule-id-mass-spectra | head
$K competitions topics list enveda-CASMI26-molecule-id-mass-spectra -s new
$K competitions topics show enveda-CASMI26-molecule-id-mass-spectra <topic_id>
$K kernels list --competition enveda-CASMI26-molecule-id-mass-spectra --sort-by voteCount
```

提出 (Notebook の commit → Submit) は**ユーザーが行う** (CLAUDE.md 提出ルール)。
