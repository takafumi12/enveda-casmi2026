"""PROP-105 段 1: E180 rest1172 の comp を分子単位で 3 分割する (GPU 3 枚で δ′4 の NB を並べるため、壁時計だけが理由 = R3)。
R9 の列挙 (10-27): δ′4 の NB の採点の経路に分子をまたぐ計算は無い (engine 2 は分子ごとの採点・学習済みの ranker、engine 1 の z は
分子の中の上位 60 本、昇格の閾値・pop は定数、frag/lru の cache は純関数)。run 単位で効くのは budget (ICE 5400 s・GL 4000 s・
N1 1200 s・GL2 1200 s) だけで、分割は 1 run の負荷を下げる側。分割の効き目は base の再生 = 分割した NB の submission.csv の identity で確かめる。
出力: data/processed/p105/s1/comp/rest_{0,1,2}/{test.parquet, sample_submission.csv, truth.parquet, train.parquet (実体への link)}
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = (ROOT / 'data').resolve()
SRC = MAIN / 'processed/p033/panels/e180_rest1172'
OUT = MAIN / 'processed/p105/s1/comp'
K = 3


def main():
    te = pd.read_parquet(SRC / 'test.parquet')
    ss = pd.read_csv(SRC / 'sample_submission.csv')
    tr = pd.read_parquet(SRC / 'truth.parquet')
    mids = sorted(te.molecule_id.astype(str).unique())
    assert len(mids) == 1172 and set(mids) == set(ss.molecule_id.astype(str)), 'rest1172 の分子が sample_submission と合わない'
    train = (SRC / 'train.parquet').resolve()
    assert train.is_file(), train
    seen = []
    for k in range(K):
        part = set(mids[k::K])
        od = OUT / f'rest_{k}'
        od.mkdir(parents=True, exist_ok=True)
        t = te[te.molecule_id.astype(str).isin(part)]
        t.to_parquet(od / 'test.parquet', index=False)
        ss[ss.molecule_id.astype(str).isin(part)].to_csv(od / 'sample_submission.csv', index=False)
        tr[tr.molecule_id.astype(str).isin(part)].to_parquet(od / 'truth.parquet', index=False)
        if not (od / 'train.parquet').exists():
            os.symlink(train, od / 'train.parquet')
        assert t.molecule_id.nunique() == len(part) > 0
        seen += sorted(part)
        print(f'rest_{k}: {len(part)} 分子 / {len(t)} spectra')
    assert sorted(seen) == mids and len(set(seen)) == len(mids), '分割が rest1172 を覆わない'


if __name__ == '__main__':
    main()
