# venv の一覧と作り直し方

**2026-12-25: コンペ終了の片付けで `.venv` 以外の venv を削除する。** `.venv` は commit・push の検査が使うので残す。使うときは下の手順で作り直す。

venv は git 外 (repo 直下の `.venv*`)。ここには各 venv の `uv pip freeze` (2026-10-19 時点) と作り直す手順を置く。
目的は (1) 機械を移ったとき・壊れたときの復旧 (2) host の再現性の条件 (第三者の重みは学習コード + 許可されたデータで再現できる、
`docs/reference/external-data-licenses.md` 冒頭) (3) 入賞時のコード提出 (rules の Winner's Obligations: 実行に要る資源の記述)。

| venv | 用途 | 主な版 | freeze |
|---|---|---|---|
| `.venv` | 既定 (CPU)。pyproject.toml + uv.lock で管理 | rdkit 2026.3.3 (公式 metric の pin) | `venv.txt` |
| `.venv_gpu` | GPU の学習・推論 (FPNet など) | torch 2.9.1+cu128、casmi を editable | `venv_gpu.txt` |
| `.venv_fwd` | ms-pred (GLACIER / ICEBERG) の forward | torch 2.6.0+cu124・dgl 2.5.0+cu124・rdkit 2025.3.6、ms-pred を editable (`data/external/ms-pred`、commit 708148c) | `venv_fwd.txt` |
| `.venv_frigid` | FRIGID (手元評価のみ) | torch 2.6.0・pytorch-lightning 2.6.6、pygmtools は git commit 固定 | `venv_frigid.txt` |
| `.venv_gems` | GeMS (DreaMS) の取得・読み出し | h5py・numpy・pandas・pyarrow | `venv_gems.txt` |
| `.venv_ms2ds` | **PROP-093: MS2DeepScore の推論の一致の照合だけ** (正本 ms2deepscore 2.9.0 で重みを読み state_dict と照合値を書き出す、`scripts/p093_ms2ds_export.py`)。2026-10-21 ユーザーが作成 | ms2deepscore 2.9.0・matchms 0.33.1・torch 2.14.1+cu130・**rdkit 2026.3.5 (プロジェクトの pin 2026.3.3 と違う)** → metric key・学習内の照合・構造の除外には**使わない** (`.venv` の `casmi.metric` で)。pyarrow なし | `venv_ms2ds.txt` |
| `.venv_p136` | **PROP-136: Ahmed の公開の学習コード (MIT、`scripts/p136/ahmed/`) で engine 1 を学び直す** (予測器・DreaMS の fine-tune・表・模擬の問い・ranker)。包みの `casmi` を `PYTHONPATH=scripts/p136/ahmed` で読むので project の `casmi` を入れない | python 3.12・torch 2.14.0+cu130・rdkit 2026.3.3・lightgbm 4.7.0・numba 0.68.1 | `venv_p136.txt` |
| `.venv_duallgd` | DualLGD (手元評価のみ)。Python 3.10.17 | 版は freeze を参照 | `venv_duallgd.txt` |

`.venv_fwd` には pip が無い (ICE/GL の site は uv pip で入れる、`docs/reference/codebase-map.md` の落とし穴)。

## 作り直す (未検証 — 実際に作り直したらこの節を直す)

```bash
export ENVEDA_ROOT=$(git rev-parse --show-toplevel)   # freeze の editable 行が ${ENVEDA_ROOT} を使う
uv sync                                               # .venv (uv.lock から)
UV_PROJECT_ENVIRONMENT=.venv_gpu uv sync --extra gpu  # .venv_gpu (pyproject の gpu extra、cu128 index)

# pyproject で管理していない 3 つは freeze から入れる
uv venv --python 3.12 .venv_fwd
uv pip install --python .venv_fwd/bin/python -r envs/venv_fwd.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --find-links https://data.dgl.ai/wheels/torch-2.6/cu124/repo.html \
  --find-links https://data.pyg.org/whl/torch-2.6.0+cu124.html
uv venv --python 3.12 .venv_frigid && uv pip install --python .venv_frigid/bin/python -r envs/venv_frigid.txt
uv venv --python 3.12 .venv_gems   && uv pip install --python .venv_gems/bin/python -r envs/venv_gems.txt
uv venv --python 3.12 .venv_ms2ds  && uv pip install --python .venv_ms2ds/bin/python -r envs/venv_ms2ds.txt   # PROP-093 の照合専用 (rdkit 2026.3.5、pin と違う)
```

ms-pred は `data/external/ms-pred` に `git clone https://github.com/coleygroup/ms-pred` → `git checkout 708148c` してから `.venv_fwd` を入れる。

## freeze を更新する

venv に何か足したら、同じ commit で freeze も更新する:

```bash
for v in .venv .venv_gpu .venv_frigid .venv_fwd .venv_gems .venv_ms2ds; do
  uv pip freeze --python $v/bin/python | sed "s#file://$PWD#file://\${ENVEDA_ROOT}#" > envs/${v#.}.txt
done
```
