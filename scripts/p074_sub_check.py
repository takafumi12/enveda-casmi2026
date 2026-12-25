"""PROP-074: offline smoke の最終 list (提出 NB の文字列で回した E180 400 の部分再生、engine 2 = depth 7) を
p045_sub_check の検査 (公式 metric live の e2e・key None・行内 key 重複・stereo 残り) に通す
(順位の照合は p074_smoke.py で gate 0 の bag:post と文字列一致を確かめ済み)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p074_sub_check.py
出力: experiments/evidence/p074-nb/sub_check/ (p045 の出力)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import pandas as pd
import p045_sub_check as S

F = 'experiments/evidence/p074-nb/smoke_final.parquet'
S.TARGETS = [('p074_smoke_final', F + ':p74:post', 'local')]
S.OUT = S.ROOT / 'experiments/evidence/p074-nb/sub_check'
_CAND = S.ROOT / 'data/processed/p074/p074_cand_props.parquet'
_orig_to_parquet = pd.DataFrame.to_parquet


def _to_parquet(self, path, *a, **kw):   # p045 の候補の性質表を上書きしない
    if str(path).endswith('p045_cand_props.parquet'):
        path = _CAND
    return _orig_to_parquet(self, path, *a, **kw)


if __name__ == '__main__':
    pd.DataFrame.to_parquet = _to_parquet
    S.main()
