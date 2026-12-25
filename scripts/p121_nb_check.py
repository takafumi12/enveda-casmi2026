"""PROP-121 段 2 (N1 の前段、GPU 不要): NB の A のセルと同じ経路 (新しい python の子プロセスで a121.nb.cli) を lane の保存の入力で回し、
A′ (data/processed/p121/a0/A/<lane>.parquet、scripts/p121_a.py) と全列・全行・n_B・作れない分子が一致するかを見る。

子プロセスのコマンド・env は NB の A のセルと同じ (PYTHONDONTWRITEBYTECODE・NUMBA_NUM_THREADS=1・OMP_NUM_THREADS=1・CUDA_VISIBLE_DEVICES='')。
出力: data/processed/p121/nbcheck/<lane>/ (A.parquet・mol.jsonl・meta.json・cfg.json、git 外) / experiments/evidence/p121-smoke/nb_check_<lane>.json
usage: CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p121_nb_check.py --lane e180_400
"""
import argparse, json, os, pickle, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p121_a  # noqa: E402

PR = p121_a.PR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--max', type=int, default=0)
    a = ap.parse_args()
    import pandas as pd
    p = p121_a.lane_paths(a.lane)
    od = os.path.join(PR, 'p121/nbcheck', a.lane + (f'_max{a.max}' if a.max else '')); os.makedirs(od, exist_ok=True)
    B = pickle.load(open(p['base'], 'rb'))
    bk = os.path.join(od, 'base_keys.pkl')
    pickle.dump({str(m): list(v[1]) for m, v in B.items()}, open(bk, 'wb'))
    n0b = json.load(open(os.path.join(ROOT, 'experiments/evidence/p121-a0/n0b.json')))
    cfg = dict(paths={k: p[k] for k in ('probe_dir', 'code', 'pcdir', 'pool', 'pop', 'work', 'e2')}, test=p['test'], z=p['z'],
               base_keys=bk, eng=p['eng'], heads=os.path.join(PR, 'p121/head'),
               shas={k: v['sha256'] for k, v in n0b['models'].items()}, workers=int(os.environ.get('CASMI_MAX_WORKERS', '8')),
               out_dir=od, max=a.max)
    json.dump(cfg, open(os.path.join(od, 'cfg.json'), 'w'), indent=1)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    t0 = time.time()
    cmd = [sys.executable, '-c', f'import sys; sys.path.insert(0, {HERE!r}); from a121 import nb; nb.cli({os.path.join(od, "cfg.json")!r})']
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    open(os.path.join(od, 'child.log'), 'w').write(r.stdout + '\n--- stderr\n' + r.stderr)
    assert r.returncode == 0, ('子プロセスが落ちた', r.returncode, r.stderr[-2000:])
    secs = time.time() - t0
    N = pd.read_parquet(os.path.join(od, 'A.parquet'))
    R = pd.read_parquet(os.path.join(PR, 'p121/a0/A', f'{a.lane}.parquet'))
    if a.max:
        R = R[R.molecule_id.isin(set(N.molecule_id))].reset_index(drop=True)
    cols_diff = {}
    assert list(N.columns) == list(R.columns), (list(N.columns), list(R.columns))
    same_shape = N.shape == R.shape
    if same_shape:
        for c in N.columns:
            x, y = N[c].values, R[c].values
            if x.dtype.kind == 'f':
                bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            else:
                bad = ~(pd.Series(x).fillna('<NA>').astype(str).values == pd.Series(y).fillna('<NA>').astype(str).values)
            if bad.any():
                cols_diff[c] = int(bad.sum())
    meta = json.load(open(os.path.join(od, 'meta.json')))
    mR = json.load(open(os.path.join(PR, 'p121/a0/A', f'{a.lane}_meta.json')))
    res = dict(lane=a.lane, max=a.max, rows_nb=int(len(N)), rows_ref=int(len(R)), same_shape=same_shape, cols_diff=cols_diff,
               cannot_nb=meta['cannot'], cannot_ref=mR['cannot'], n_built=meta['n_built'], n_B_median=meta['n_B_median'],
               inB_rows_nb=int(N.A_a_inB.sum()), secs=round(secs, 1), child_meta={k: v for k, v in meta.items() if k not in ('lay', 'cannot')})
    res['pass'] = bool(same_shape and not cols_diff and (a.max or sorted(map(tuple, meta['cannot'])) == sorted(map(tuple, mR['cannot']))))
    ev = os.path.join(ROOT, 'experiments/evidence/p121-smoke'); os.makedirs(ev, exist_ok=True)
    json.dump(res, open(os.path.join(ev, f'nb_check_{a.lane}{"_max" + str(a.max) if a.max else ""}.json'), 'w'), indent=1, default=str)
    print('[p121 nb_check]', json.dumps({k: v for k, v in res.items() if k != 'child_meta'}, default=str), flush=True)
    assert res['pass'], res


if __name__ == '__main__':
    main()
