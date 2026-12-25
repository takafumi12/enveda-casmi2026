# notebooks — 提出 Notebook

| ファイル | 内容 |
|---|---|
| `submit_template.ipynb` | 提出雛形 (PROP-001 #6)。ダミー予測 = 前駆体質量 10 ppm 一致の train 構造を学習頻度順。stereo 除去・metric key 重複除去・検証・LOADED assert・fallback 計数 (`FALLBACK` 行 + `run_stats.json`) 入り |
| `kaggle/kernel-metadata.json` | `kaggle kernels push` 用の雛形。`id` (`<user>/<slug>`) と `dataset_sources` (rdkit wheel Dataset) は未記入 |

**提出はユーザーが行う** (CLAUDE.md 提出ルール)。runner は push も submit もしない。

## Kaggle 上の入力 (Notebook の "Add Input")

| 入力 | 中身 | NB 内での探し方 |
|---|---|---|
| コンペデータ `enveda-CASMI26-molecule-id-mass-spectra` (mount 名は大文字 CASMI26 — G4 で実測) | `train.parquet` / `test.parquet` / `sample_submission.csv` | `/kaggle/input/competitions/<slug>/` → `/kaggle/input/<slug>/` の固定パス (slug 完全一致 → 大小無視の一致) を先に見て、無ければ glob (このとき `WARN` を出し `run_stats.json` の `comp_dir_fallback_glob=true`) |
| rdkit 2026.3.3 wheel | `rdkit-2026.3.3-cp3XX-*.whl` (Kaggle image の Python 版に合う wheel) | `/kaggle/input/**/rdkit-2026.3.3-cp3XX-*.whl` を glob |

rdkit wheel の候補は 2 つ:

1. 公式 metric NB が参照する `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel` (metric 用の Dataset)。
   参加者の Notebook から Add Input できるかは**要確認**
2. 自前 Dataset: `data/external/rdkit-2026-3-3-wheel/` (cp311 / cp312 の manylinux_2_28 wheel、PyPI から取得。SHA256 は下表) を
   private Dataset として upload する (`! scripts/kg.sh datasets create -p data/external/rdkit-2026-3-3-wheel` — 要 `dataset-metadata.json`)

| wheel | sha256 |
|---|---|
| rdkit-2026.3.3-cp311-cp311-manylinux_2_28_x86_64.whl | 49daed64f54ca589590cf63c5ec4c43afb94301cdf4ca85fec270fcd675e2c4d |
| rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl | c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d |

NB は image に rdkit 2026.03.3 があればそのまま使い、無いか版違いなら wheel を `pip install --no-deps --no-index` する
(rdkit の依存 numpy / Pillow は Kaggle image にある)。

**版違いの rdkit が image に既にある場合 (review IR3、未検証の経路)**: NB は install 後に `sys.modules` から rdkit を消して
import し直すが、拡張 `.so` は同じプロセスでは読み直せないので古い版が残りうる。そのときは版の assert で落ちる (静かな失敗ではない)。
落ちたら「Restart & Run All」(install 済みの状態で kernel を再起動) すれば新しい版が読まれる。ローカル smoke が通しているのは
「rdkit 無し」と「正しい版が既にある」の 2 経路だけ。

## G4 の手順 (Kaggle 上での実行 — 司令が CLI で行う)

1. CLI の場合: `kernel-metadata.json` の `id` と `dataset_sources` を埋め、NB を同じ dir に複製してから push する
   (`cp notebooks/submit_template.ipynb notebooks/kaggle/ && scripts/kg.sh kernels push -p notebooks/kaggle`)。
   複製は push 直前にだけ作り、正本は `notebooks/submit_template.ipynb` 1 つに保つ。Web の場合は Import Notebook
2. Add Input: コンペデータ + rdkit wheel Dataset。Settings: **Internet off**、Accelerator なし (CPU)
3. Save Version → "Save & Run All (Commit)"。ログで次を確認する:
   - `rdkit 2026.03.3`
   - `LOADED test spectra=… molecules=… / train rows=2,539,608`、`LOADED candidate DB structures=277,566`
   - `FALLBACK {...}`: `unknown_adduct_spectra` (未知 adduct で [M+H]+ 扱いにした spectrum 数)・`spectra_by_window`
     (10/50/500 ppm/最近傍のどの窓で候補が出たか)・`molecules_widened`・`frac_molecules_first_window_ok`
     (最初の 10 ppm 窓で候補が出た分子の割合。0.5 未満なら assert で落とす — G4 ではこの値を記録する)
   - `候補数/分子 min=… p10=… median=… max=…` (min が 0 なら assert で落ちる)
   - Output に `run_stats.json` (上の数字の JSON)
   - `submission.csv … 行` (= test の分子数)、経過秒 (ローカルでは 150-165 s)
4. Output の `submission.csv` で Submit (ダミー予測なので LB は ~0 の想定。目的は「提出が通ること」)

## ローカル smoke (提出前に毎回)

```bash
# 可視 test で完走 + 公式 metric の形式検査 (rdkit 無しの新しい venv で wheel install 経路も通す)
.venv/bin/python scripts/smoke_submission.py --mode visible --fresh-venv --out experiments/evidence/<id>/
# J-np panel を test 形式にして完走 + 公式 score = ハーネス mrr25 (ダミー予測なのでスコアの値に意味は無い)
.venv/bin/python scripts/smoke_submission.py --mode panel --out experiments/evidence/<id>/
```

smoke は Notebook の code cell をそのまま連結して、Kaggle と同じ配置の一時 dir (`KAGGLE_INPUT_ROOT` / `KAGGLE_WORKING_DIR` で差し替え) で走らせる。
ローカル smoke は Kaggle 上の commit の代わりにならない (R7)。G4 は Kaggle で通した時点で通過とする。

---

## PROP-002: A (基準線) の提出 Notebook — `submit_p002_a.ipynb`

生成: `scripts/p002_make_nb.py` (雛形の パス解決・rdkit install・key 関数・提出検証 cell をそのまま使い、予測 cell を `casmi.a_infer` に差し替え)。
**NB は資産の期待 sha256 (manifest.json + 全ファイル) を埋め込んで生成される** — 資産を作り直したら必ず NB も生成し直し、Dataset の新版の処理完了を待ってから kernel を push する (版ずれは NB が import 前に止める。PROP-002 F6)。
**正本はスクリプト側** — NB を手で直さず、`a_infer.py` か生成スクリプトを直して作り直す。

| 入力 (Add Input) | 中身 | ライセンス |
|---|---|---|
| コンペデータ | train / test | コンペ規約 (CC BY-NC、競技内利用可) |
| `metric/rdkit-2026-3-3-wheel` (公式 metric 用) か自前 `kanekotakafumi/rdkit-2026-3-3-wheel-casmi26` | rdkit 2026.3.3 wheel | BSD-3。**metric 用 Dataset は参加者 NB から添付できる** (v4n の kernel-metadata が `metric/rdkit-2026-3-3-wheel` を使っている — PROP-001 要確認 (a) の答え) |
| 自前 `kanekotakafumi/casmi26-p002-a-assets` (private) | `scripts/p002_build_assets.py` の出力 (`data/processed/kaggle_assets/casmi26-p002-a/`): casmi コード・train_structures・COCONUT 表・excluded_rows・FPNet 2 本・ranker 3 本・manifest (sha256) | 自前学習物 + COCONUT (CC0) + コンペデータ由来の表 |

Settings: **Internet off**、Accelerator は GPU T4 (FPNet の推論が速くなるだけで CPU でも動く)。`kernel-metadata.json` 例:

```json
{"id": "kanekotakafumi/casmi26-p002-a", "title": "casmi26-p002-a", "code_file": "submit_p002_a.ipynb",
 "language": "python", "kernel_type": "notebook", "is_private": true, "enable_gpu": true, "enable_internet": false,
 "dataset_sources": ["kanekotakafumi/casmi26-p002-a-assets", "metric/rdkit-2026-3-3-wheel"],
 "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"]}
```

手順 (司令が CLI で行う): ① `scripts/kg.sh datasets create -p data/processed/kaggle_assets/casmi26-p002-a --dir-mode zip` (更新は `datasets version`)
② NB を `notebooks/kaggle_p002/` に複製し上の metadata を置いて `scripts/kg.sh kernels push -p notebooks/kaggle_p002` ③ ログで
`LOADED train rows=2,539,608 / pool=…`、`FALLBACK {...}` (`frac_molecules_first_window_ok` ≥ 0.5)、経過時間を確認 → Submit はユーザー。

ローカル smoke: `CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/smoke_submission.py --nb notebooks/submit_p002_a.ipynb --mode visible
--assets data/processed/kaggle_assets/casmi26-p002-a --python .venv_gpu/bin/python --out experiments/evidence/p002-submit-smoke/`
(torch が要るので NB は `.venv_gpu` で走らせる。`--mode panel` は J-np を test 形式にするが、提出用構成は J を含む全 train を参照にするので**スコアは class 1 相当で意味が無い**)。

## PROP-002: v4n (公開 NB をそのまま提出、LB の参照点)

`ahmedberatozer/casmi26-v4n-inference` を**改変せず**にコピーして提出する (ledger に `final_eligible: false` — 最終 2 本には選ばない。
**最終選択は必ず手動** — 未選択だと public LB 上位が自動選択され、v4n が選ばれると賞金資格を失う)。

取得: `scripts/kg.sh kernels pull ahmedberatozer/casmi26-v4n-inference -p <dir> -m` (metadata ごと)。Web なら「Copy & Edit」→ Save Version。
GPU T4・internet off。依存 Dataset (kernel-metadata の `dataset_sources`、2026-10-02 取得。ライセンスは Kaggle 上の表記):

| Dataset | 中身 (説明文より) | 表記 |
|---|---|---|
| ahmedberatozer/casmi26-fpnet-full1 | FPNet、**np-examples を含む全 train で学習** | other (競技 train 由来、非商用) |
| ahmedberatozer/casmi26-glacier | GLACIER (ms-pred、MassSpecGym ckpt、MIT と記載) | other |
| ahmedberatozer/casmi26-iceberg | ICEBERG 2.1 (ms-pred msg_all ckpt)、rdkit 2025.3.6 wheel 同梱 | other |
| ahmedberatozer/casmi26-pubchem-tier | PubChem の質量順 SMILES (NCBI 公開データ) | other |
| ahmedberatozer/casmi26-v2-pool | train ∪ COCONUT pool (説明文は COCONUT を CC BY 4.0 と表記 — 一次は CC0) | other (非商用と明記) |
| ahmedberatozer/casmi26-v3-models | v3 の学習物 | other (非商用と明記) |
| ahmedberatozer/casmi26-v4b-models | v1 engine コード・fe_v4・FPNet A/B・DreamsFP・LightGBM ranker | other (非商用と明記、LICENSE-NOTICE 同梱) |
| metric/rdkit-2026-3-3-wheel | rdkit wheel (公式 metric 用) | unknown |

## ⚠️ Kaggle の実行環境イメージを固定する (2026-10-03)

新しく作る kernel は Kaggle の既定イメージ (2026-10 時点で Python 3.13) で動き、rdkit wheel Dataset (cp311/cp312) が合わずに止まる。`kernel-metadata.json` に `"docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"` (Python 3.12、A と同じ) を必ず書く。hidden test の再実行もこのイメージで動く。

## PROP-008 P1 (LB probe): A + 公開 FPNet 対 — `submit_p008_p1.ipynb`

生成: `scripts/p002_build_assets.py --variant p1` → `scripts/p002_make_nb.py --variant p1`。A との違いは FPNet だけ (公開 `prvsiyan/casmi26-fp-models-v2`、CC0 の 2 本を資産に同梱) と、それに合わせて学習し直した ranker 3 本、pool の 6,930 bit FP (`pool_fp6930.npy`)・`fp_bits.npy`。
NB は版照合に加えて pool の key 列 sha256 と、抜き取り 256 行の FP の再計算一致を `import torch` の前に確かめる。

| 入力 | 中身 |
|---|---|
| 自前 `kanekotakafumi/casmi26-p008-p1-assets` | `data/processed/kaggle_assets/casmi26-p008-p1/` (946 MB) |
| 自前 `kanekotakafumi/rdkit-2026-3-3-wheel-casmi26` | rdkit wheel |

kernel metadata は A-full と同じ形で docker を python3.12 に固定 (`id: kanekotakafumi/casmi26-p008-p1`、GPU on、internet off)。帰属用の probe で、最終 2 本の候補にはしない。

## PROP-008 A' (A + 自前学習の FPNet ブロック) — `submit_p008_own.ipynb`

生成: `scripts/p002_build_assets.py --variant own` → `scripts/p002_make_nb.py --variant own`。FPNet は自前学習の 4 本 (`fp_{single,merged}_h{0,1}.pt`、公開仕様、split_v2 の学習 fold を group 偶奇で 2 half) を対ごとに平均、ranker は OOF 特徴で学習した seed 0-2。判定 (`p008-own-judge`) と同じ構成。
資産 `kanekotakafumi/casmi26-p008-own-assets` (private、1.2 GB)、kernel `kanekotakafumi/casmi26-p008-own` (docker python3.12 固定、GPU)。Kaggle 実行 959 s (`p008-own-kaggle-run`)。重みは全て自前学習で、外部は bit 定義 `fp_bits.npy` (prvsiyan、CC BY 4.0) のみ。
