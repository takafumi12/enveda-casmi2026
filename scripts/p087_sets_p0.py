"""PROP-087: P0 (MSG test 200) と P1 (MSG train 100) を、並べ替えの対応表つきの集合 parquet にする。

p087_sets.py が作った *_order.parquet の先頭から採り、derangement (seed 0、同じ関数) で shuffle_src を付ける。
式の列 (forms) は正解の式 1 つだけ (P0・P1 で式 (b) は読まない)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p087_sets_p0.py
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed/p087/sets')
from p087_sets import derangement   # 同じ scripts ディレクトリ


def main():
    for name, n in (('P0', 200), ('P1', 100)):
        d = pd.read_parquet(os.path.join(OUT, f'{name}_order.parquet')).head(n).reset_index(drop=True)
        d['forms'] = [[f] for f in d.truth_formula]
        p, tries = derangement(d.truth_key.values, 0)
        d['shuffle_src'] = d.molecule_id.values[p]
        d['max_tc_msg_train'] = np.nan
        d.to_parquet(os.path.join(OUT, f'{name}.parquet'))
        print(name, len(d), 'derangement tries', tries, 'self pairs', int((d.shuffle_src == d.molecule_id).sum()))


if __name__ == '__main__':
    main()
