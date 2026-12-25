"""PROP-070: 提出の行が公式 metric (live) で無効にならないことを確かめる。p059_sub_check.py と同じく p045_sub_check.py の検査を、対象と出力先だけ替えて流用する。

対象 = p070_gate0.py の部分再生の r150 の後処理済み (`r150:post`、新昇格の対象 + 対照) (MB116・E180 400・E180 1,172)。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p070_sub_check.py
出力: experiments/evidence/p070-nb/sub_check/{summary.json,per_file.csv,flagged_candidates.csv,e2e.json}
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import p045_sub_check as S

W = 'data/processed/p070/g0/{}/p070_variants.parquet'
S.TARGETS = [(f'p070_{p}_{v}', W.format(p) + f':{v}:post', 'local')
             for p in ('mb116', 'e180_400', 'e180_rest1172') for v in ("r150",)]
S.OUT = S.ROOT / 'experiments/evidence/p070-nb/sub_check'
_CAND = S.ROOT / 'data/processed/p070/p070_cand_props.parquet'

_orig_to_parquet = pd.DataFrame.to_parquet


def _to_parquet(self, path, *a, **kw):   # p045 の候補の性質表を上書きしない
    if str(path).endswith('p045_cand_props.parquet'):
        path = _CAND
    return _orig_to_parquet(self, path, *a, **kw)


if __name__ == '__main__':
    pd.DataFrame.to_parquet = _to_parquet
    S.main()
