"""PROP-086 段 1 ③ の計器の手元の側の入力: 可視 test の先頭 12 分子の comp (提出 NB の SMOKE switch = cell 6 と同じ選び方) を作る。
  sorted(test.molecule_id.unique())[:12] の行だけの test.parquet + train.parquet・sample_submission.csv の symlink
既にあれば作り直した内容 (DataFrame) と一致することを assert し、分子の id の一覧と sha256 を返す (s1.json に入れる)。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p086_visible_comp.py
"""
import hashlib, json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'data/processed/p033/local/commit12/kroot/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')
DST = os.path.join(ROOT, 'data/processed/p086/visible_comp')
SMOKE_N = 12


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    full = pd.read_parquet(os.path.join(SRC, 'test.parquet'))
    keep = sorted(full.molecule_id.unique())[:SMOKE_N]
    sub = full[full.molecule_id.isin(keep)]
    os.makedirs(DST, exist_ok=True)
    p = os.path.join(DST, 'test.parquet')
    if os.path.exists(p):
        old = pd.read_parquet(p)
        assert old.reset_index(drop=True).equals(sub.reset_index(drop=True)), '既存の visible_comp/test.parquet が作り直しと違う'
    else:
        sub.to_parquet(p)
    for f in ('train.parquet', 'sample_submission.csv'):
        if not os.path.exists(os.path.join(DST, f)):
            os.symlink(os.path.realpath(os.path.join(SRC, f)), os.path.join(DST, f))   # 実体のパスで張る
    pc = json.load(open(os.path.join(ROOT, 'data/processed/p033/local/commit12/kroot/kaggle/working/pc_lists.json')))
    assert sorted(pc) == sorted(map(str, keep)), '枠 (commit12 の pc_lists) の分子が SMOKE の 12 分子と違う'
    out = dict(molecule_ids=[str(m) for m in keep], test_parquet_sha256=sha(p), source_test_sha256=sha(os.path.join(SRC, 'test.parquet')),
               n_rows=int(len(sub)))
    print(json.dumps(out, ensure_ascii=False))
    return out


if __name__ == '__main__':
    main()
