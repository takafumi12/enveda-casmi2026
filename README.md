# Enveda CASMI 2026

Kaggle [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) に取り組んだコードです。
分子ごとの MS/MS スペクトルから候補の SMILES を最大 25 個、確度の高い順に出力します。評価指標は MRR@25 です。

作業用の private repo から、コードと主な文書だけを抜き出しました。実験の記録、施策ごとの文書、運用用のスクリプトは含みません。
そのため、コードのコメントや文書には、この repo に無いファイル (`docs/proposals/`、`experiments/` など) への参照が残っています。

## 構成

| 場所 | 内容 |
|---|---|
| `src/casmi/` | ライブラリ (一致判定・候補 DB・特徴・並べ替え・評価) |
| `scripts/` | 実験・解析・提出準備のスクリプト。`pNNN_*` の番号は施策の番号 |
| `notebooks/` | Kaggle 提出用の Notebook |
| `tests/` | pytest のテスト。一部はコンペデータや実験の出力を必要とする |
| `reference/metric/` | 公式の評価指標 |
| `envs/` | 仮想環境のパッケージ一覧と作り直し方 |
| `docs/` | 評価の方法、データの台帳、外部データの出どころとライセンス、用語集 |

## 使い方

Python 3.12 と [uv](https://docs.astral.sh/uv/) を使います。

```bash
uv sync
.venv/bin/python -m pytest -q
```

コンペデータは規約 (rules §7) で再配布が禁止されているため、含めていません。Kaggle から取得し、`data/raw/` に置いてください。
スクリプト中の `/path/to/enveda` は、この repo を置いた場所に読み替えてください。

## 第三者のコードとデータ

- `scripts/p136/ahmed/` は Ahmed Berat Özer さんが公開した学習コードです (MIT)。`LICENSE` と `THIRD_PARTY_NOTICES.txt` を同じ場所に置いています。
- 一部のスクリプトと Notebook は、Kaggle で公開された Notebook のコードを取り込んでいます。出どころは各ファイルのコメントに記しています。
- 外部のデータと重みの条件は [`docs/reference/external-data-licenses.md`](docs/reference/external-data-licenses.md) にまとめています。

この repo 全体のライセンスは、まだ定めていません。
