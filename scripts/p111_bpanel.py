"""PROP-111 段 2a: MM2-B (mm2_split_v1 の half B、1,180 構造) の comp dir を k = 2 draw で書く (p110_panel の書き出し関数をそのまま使う)。
spectrum の元 = p110 と同じ keep (train にあり・J と H に無く・train 重複でない = dup_rule が偽)。本数は J-np の 1 分子あたりの本数から
seed 20261029 で引き、持っている本数で頭打ち。draw 1 は draw 0 で使わなかった spectrum だけから引く (残りが 0 の構造は draw 1 なし)。
装置は `QTOF` に写す (論点 4)。library = 全 train。molecule_id = M2B0_xxxxx / M2B1_xxxxx (xxxxx = B の中の構造の番号、2 draw で同じ)。
漏れの assert: B と A の構造の重なり 0・B の spectrum と A の comp の spectrum の重なり 0・draw 0 と 1 の spectrum の重なり 0。
出力 (git 外): data/processed/p111/panels/mm2b_k{0,1}/{test,truth,sample_submission}.parquet・data/processed/p111/mm2b_layers.parquet
集計: experiments/evidence/p111-g1/bpanel.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p111_bpanel.py
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import p110_panel as PP  # noqa: E402

PP.OUTD = PP.P / 'p111'      # write_comp は OUTD/panels/<name> に書く
EV = ROOT / 'experiments/evidence/p111-g1'
SEED = 20261029


def main():
    rng = np.random.default_rng(SEED)
    sp = pd.read_parquet(PP.P / 'p110/mm2_spec.parquet')
    pk = pd.read_parquet(PP.D / 'external/open_msms/public_spectra.parquet', columns=['ms2_mzs', 'ms2_normalized_intensities']).iloc[sp.ri.values]
    sp['ms2_mzs'] = pk.ms2_mzs.values; sp['ms2_normalized_intensities'] = pk.ms2_normalized_intensities.values
    sp['spectrum_id'] = 90_000_000 + sp.ri.astype('int64')
    keep = sp[sp.in_train & ~sp.dup_rule & ~sp.in_J & ~sp.in_H].copy()
    cl = pd.read_parquet(PP.P / 'p110/mm2_split_v1.parquet')
    assert (cl.split_id == 'mm2_split_v1').all()
    B = cl[cl.half == 'B'].sort_values('key').reset_index(drop=True)
    Akeys = set(cl.loc[cl.half == 'A', 'key'])
    assert len(B) == 1180 and not (set(B.key) & Akeys), '[p111] B と A の構造が重なる'
    pan = pd.read_parquet(PP.P / 'splits/split_v2/panels.parquet', columns=['panel', 'n_spectra'])
    nd = pan.loc[pan.panel == 'J-np', 'n_spectra'].astype(int).values
    assert len(nd) == 250
    by = {k: x for k, x in keep.groupby('key')}
    rows = {0: [], 1: []}; meta = {0: [], 1: []}
    for i, k in enumerate(B.key):
        x = by[k]; left = np.arange(len(x))
        for dr in (0, 1):
            if len(left) == 0:
                continue
            kk = int(rng.choice(nd)); use = min(kk, len(left))
            sel = np.sort(rng.choice(left, use, replace=False))
            left = np.setdiff1d(left, sel)
            pick = x.iloc[sel].copy(); pick['molecule_id'] = f'M2B{dr}_{i:05d}'
            rows[dr].append(pick); meta[dr].append((i, kk, use))
    res = {}
    Aspec = set(pd.read_parquet(PP.P / 'p110/panels/mm2a/test.parquet', columns=['spectrum_id']).spectrum_id.astype(str))
    used = {}
    for dr in (0, 1):
        s = pd.concat(rows[dr], ignore_index=True)
        ix = [m[0] for m in meta[dr]]
        mol = B.iloc[ix].copy(); mol['molecule_id'] = [f'M2B{dr}_{i:05d}' for i in ix]
        used[dr] = set(s.spectrum_id.astype(str))
        assert not (used[dr] & Aspec), '[p111] B の spectrum が A にある'
        kd = np.array([m[1] for m in meta[dr]]); ku = np.array([m[2] for m in meta[dr]])
        res[f'mm2b_k{dr}'] = PP.write_comp(f'mm2b_k{dr}', mol, s, 'QTOF', PP.TRAIN_FULL,
                                         dict(k_used_mean=round(float(ku.mean()), 3), k_capped_frac=round(float((ku < kd).mean()), 3)))
    assert not (used[0] & used[1]), '[p111] draw 0 と 1 の spectrum が重なる'
    lay = B[['key', 'cluster', 'elem', 'np_score', 'pop']].copy(); lay['bidx'] = np.arange(len(B))
    lay.to_parquet(PP.OUTD / 'mm2b_layers.parquet', index=False)
    res['leak'] = dict(B_A_struct=0, B_A_spec=0, k0_k1_spec=0, n_cluster_B=int(B.cluster.nunique()), seed=SEED, split_id='mm2_split_v1')
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(EV / 'bpanel.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: (v.get('n_mol'), v.get('n_spec')) if 'n_mol' in v else v for k, v in res.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
