"""PROP-059: 提出の行が公式 metric (live) で無効にならないことを確かめる。p045_sub_check.py の検査を、対象と出力先だけ替えて流用する。

対象 = p059_parts.py の後処理済み (`:post` = 提出 NB の stereo 除去セルを通した形) の本線と +mf (MB116・E180 400・E180 1,172)。
p045 の既定の書き込み先 (evidence/p045/sub_check・data/processed/p045_cand_props.parquet) は使わない。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p059_sub_check.py
出力: experiments/evidence/p059-local/sub_check/{summary.json,per_file.csv,flagged_candidates.csv,e2e.json}
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import p045_sub_check as S

W = 'data/processed/p059/local/{}/kroot/kaggle/working/p059_variants.parquet'
S.TARGETS = [(f'p059_{p}_{tag}', W.format(p) + f':{v}:post', 'local')
             for p in ('mb116', 'e180_400', 'e180_rest1172') for tag, v in (('base', 'A+p4+q1q2'), ('mf', 'A+p4+q1q2+mf'))]
S.OUT = S.ROOT / 'experiments/evidence/p059-local/sub_check'
_CAND = S.ROOT / 'data/processed/p059/p059_cand_props.parquet'

_orig_to_parquet = pd.DataFrame.to_parquet


def _to_parquet(self, path, *a, **kw):   # p045 の候補の性質表を上書きしない (既定の書き込み先の棚卸し)
    if str(path).endswith('p045_cand_props.parquet'):
        path = _CAND
    return _orig_to_parquet(self, path, *a, **kw)


if __name__ == '__main__':
    pd.DataFrame.to_parquet = _to_parquet
    S.main()
