"""PROP-060: 提出の行が公式 metric (live) で無効にならないことを確かめる。p059_sub_check.py と同じく p045_sub_check.py の検査を、対象と出力先だけ替えて流用する。

対象 = p060_parts.py の後処理済み (`:post`) の本線 (base) と +fg (MB116・E180 400・E180 1,172)。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p060_sub_check.py
出力: experiments/evidence/p060-local/sub_check/{summary.json,per_file.csv,flagged_candidates.csv,e2e.json}
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import p045_sub_check as S

W = 'data/processed/p060/local/{}/p060_variants.parquet'
S.TARGETS = [(f'p060_{p}_{v}', W.format(p) + f':{v}:post', 'local')
             for p in ('mb116', 'e180_400', 'e180_rest1172') for v in ('base', 'fg')]
S.OUT = S.ROOT / 'experiments/evidence/p060-local/sub_check'
_CAND = S.ROOT / 'data/processed/p060/p060_cand_props.parquet'

_orig_to_parquet = pd.DataFrame.to_parquet


def _to_parquet(self, path, *a, **kw):   # p045 の候補の性質表を上書きしない
    if str(path).endswith('p045_cand_props.parquet'):
        path = _CAND
    return _orig_to_parquet(self, path, *a, **kw)


if __name__ == '__main__':
    pd.DataFrame.to_parquet = _to_parquet
    S.main()
