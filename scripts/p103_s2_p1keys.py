"""PROP-103 段 2 腕 P1: panel の正解と P1 の 1 位の key が v2-pool・pool_v1 のどちらにあるかを数える (.venv、CPU、診断)。
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p103_s2_p1keys.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p102_s3 as S3  # noqa: E402
import p103_s2_p1lists as PL  # noqa: E402
import p100_score as PS  # noqa: E402
from casmi.metric import metric_key  # noqa: E402

k1 = set(pd.read_parquet(os.path.join(PL.D, 'tables_v1/pool/pool_meta.parquet'), columns=['key']).key)
k2 = set(pd.read_parquet(os.path.join(PL.D, 'tables_v2/pool/pool_meta.parquet'), columns=['key']).key)
out = {}
for panel in S3.PANELS:
    T = pd.read_parquet(os.path.join(S3.MAIN, PS.TRUTH[panel]))
    tk = [metric_key(s) for s in T.smiles]
    L0 = json.load(open(os.path.join(S3.P102, 'lists', PL.ARM, f'{panel}.json')))
    L1 = json.load(open(os.path.join(PL.OUT, 'lists', f'{panel}.json')))
    t1 = [L1[m]['keys'][0] for m in L1]; t0 = [L0[m]['keys'][0] for m in L0]
    out[panel] = dict(truth_in_v2=sum(k in k2 for k in tk), truth_in_v1=sum(k in k1 for k in tk), n=len(tk),
                      p1_top1_in_v2=sum(k in k2 for k in t1), p1_top1_in_v1=sum(k in k1 for k in t1),
                      base_top1_in_v2=sum(k in k2 for k in t0), base_top1_in_v1=sum(k in k1 for k in t0),
                      ex_p1_top1_not_v2=[k for k in t1 if k not in k2][:3], ex_base_top1=[k for k in t0][:3])
    print(panel, out[panel], flush=True)
