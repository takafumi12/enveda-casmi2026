"""PROP-147 段 1 の前の配線の smoke: B 系の腕 (hx の行あり) を 1 本、注入の前に通す (出力は --out の外の dir、本番の arms に書かない)。

prep_hx の e1 の差し替え (XR.swap) だけを恒等にして (e1 の 126 列は O の注入のまま)、H′ の差し替え・build_T_b の hx の分岐・seal_b の hx の封印・
兄弟外し (train_b)・腕の学習と採点を本番と同じ経路で通す。値は本番でない (配線と時間だけを見る)。
usage: PYTHONHASHSEED=0 PYTHONPATH=<wt>/src CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/b_smoke.py --arm B1_r1_h0 --out <dir>
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_b as FB  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True); ap.add_argument('--nseed', type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
assert os.path.realpath(a.out) != os.path.realpath(FB.OUTB)
FB.HXROWS = os.path.join(a.out, 'hx_rows.parquet'); FB.EV1D = os.path.join(a.out, 'ev')


def _swap(hx, lanes, d, cols):
    """e1 の差し替えを恒等に。R の表にだけ在る元素 5 列は乱数で埋める (配線だけを見る)"""
    import numpy as np
    T = hx.copy(); rng = np.random.default_rng(0)
    for c in cols:
        if c not in T.columns:
            T[c] = rng.normal(size=len(T)).astype(np.float32)
    T['e1__mass_ppm_r3'] = T.e1__mass_ppm.values; T['e1__mass_ppm_rank_r3'] = T.e1__mass_ppm_rank.values
    return T


FB.XR.swap = _swap
t0 = time.time()
FB.stage_prep_hx()
print('[b_smoke] prep_hx', round(time.time() - t0), 's', flush=True)
FB.bind()
FB.FX.OUT = a.out; FB.FX.EV = FB.EV1D
src = os.path.realpath(os.path.join(FB.XR.PREPD, 'np_rows.parquet')); dst = os.path.join(a.out, 'np_rows.parquet')
if not os.path.lexists(dst):
    os.symlink(src, dst)
FB.bind = lambda: None
t0 = time.time()
FB.stage_arm(a.arm, a.nseed)
print('[b_smoke] arm', a.arm, round(time.time() - t0), 's', flush=True)
