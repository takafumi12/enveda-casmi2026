"""PROP-103 段 0 gate 0-c: Ahmed の fp_bits (raw 16,551 bit から選んだ 10,226 bit) の選び方を、許可データ (train 構造・pool_v1) の上の
規則で再現できるか (通過 = 同じ集合、Jaccard = 1、線は ledger p103-rule)。v2-pool の上の探索は診断。
材料: scripts/p103_g0c_rawfp.py の raw FP (rdkit 2025.3.6 = fwd、train は 2026.3.3 = r2026 も)。
出力: experiments/evidence/p103-s0/g0c.json (bit ごとの数でなく、規則ごとの一致の数だけ)
"""
import itertools, json, os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
V2 = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool'
G = MR / 'data/processed/p103/g0c'
OUT = ROOT / 'experiments/evidence/p103-s0'
OUT.mkdir(parents=True, exist_ok=True)
NRAW = 16551
BLOCKS = [("ecfp4", 4096), ("ecfp6", 4096), ("fcfp4", 2048), ("rdk6", 2048), ("ap", 2048), ("tt", 2048), ("maccs", 167)]
EDGES = np.cumsum([0] + [n for _, n in BLOCKS])
bits = np.load(V2 / 'fp_bits.npy').astype(np.int64)
SEL = np.zeros(NRAW, bool); SEL[bits] = True
assert SEL.sum() == 10226
R = {}


def colsum(raw, w=None, rows=None):
    s = np.zeros(NRAW, np.float64)
    idx = np.arange(raw.shape[0]) if rows is None else np.flatnonzero(rows)
    for i in range(0, len(idx), 20000):
        j = idx[i:i + 20000]
        u = np.unpackbits(raw[j], axis=1)[:, :NRAW].astype(np.float32)
        s += (u.T @ (w[j].astype(np.float32) if w is not None else np.ones(len(j), np.float32))).astype(np.float64)
    return s


def check_sel(raw, ref_packed, name):
    """raw[:, bits] を packbits した行が Ahmed の選んだ FP (train_fp_sel / pool_fp) と一致する割合"""
    n = raw.shape[0]; eq = 0; bit_diff = 0
    for i in range(0, n, 20000):
        u = np.unpackbits(raw[i:i + 20000], axis=1)[:, :NRAW][:, bits]
        p = np.packbits(u, axis=1)
        r = ref_packed[i:i + 20000]
        e = (p == r).all(1); eq += int(e.sum())
        bit_diff += int(np.unpackbits(p ^ r, axis=1)[:, :10226].sum())
    R[f'match_{name}'] = dict(n=n, row_exact=eq / n, bit_diff_total=bit_diff)
    print(name, R[f'match_{name}'], flush=True)


def best_threshold(f, sel):
    """f ≥ t の 1 本の閾値で選ぶとき、対称差が最小になる t と、その時の誤り (選ばれたのに外れ / 外れたのに入る) と Jaccard"""
    order = np.argsort(-f, kind='stable')
    fs, ss = f[order], sel[order]
    # 上から k 本を選ぶとき (同点は分けない)
    tp = np.cumsum(ss); fp = np.cumsum(~ss)
    fn = ss.sum() - tp
    err = fp + fn
    # 同点の境界でだけ切れる
    cut_ok = np.r_[fs[:-1] != fs[1:], True]
    err = np.where(cut_ok, err, np.iinfo(np.int64).max)
    k = int(np.argmin(err))
    t = float(fs[k])
    jac = tp[k] / (tp[k] + fp[k] + fn[k])
    return dict(t=t, n_sel_pred=int(k + 1), extra=int(fp[k]), missing=int(fn[k]), jaccard=float(jac),
                min_f_sel=float(f[sel].min()), max_f_notsel=float(f[~sel].max()) if (~sel).any() else None,
                separable=bool((~sel).sum() == 0 or f[sel].min() > f[~sel].max()))


def best_band(f, sel):
    """lo ≤ f ≤ hi の帯 (両側) で、対称差が最小の帯 (hi を上の値から順に試す)"""
    best = None
    vals = np.unique(f[sel])
    his = np.unique(np.r_[f[sel].max(), np.quantile(f[sel], [1.0])])
    # hi の候補 = 選ばれた bit の最大値と、それより上の外れの値の境
    cands_hi = np.unique(np.r_[f[sel].max(), f[(~sel) & (f > f[sel].min())]])
    cands_hi = cands_hi[cands_hi >= f[sel].max()][:50]
    for hi in cands_hi:
        m = f <= hi
        r = best_threshold(np.where(m, f, -1.0), sel)
        if best is None or r['extra'] + r['missing'] < best['extra'] + best['missing']:
            best = dict(r, hi=float(hi))
    return best


def per_block(f, sel):
    out = {}
    for (name, n), a, b in zip(BLOCKS, EDGES[:-1], EDGES[1:]):
        r = best_threshold(f[a:b], sel[a:b])
        out[name] = dict(n_sel=int(sel[a:b].sum()), t=r['t'], extra=r['extra'], missing=r['missing'], separable=r['separable'])
    return out


def rules(f, sel, n_rows, name):
    g = best_threshold(f, sel)
    band = best_band(f, sel)
    frac = f / max(n_rows, 1)
    # 分散 p(1-p) (= 0.5 を中心にした対称の帯) で 1 本の閾値
    var = best_threshold(frac * (1 - frac), sel)
    pb = per_block(f, sel)
    R[f'rule_{name}'] = dict(n_rows=n_rows, global_threshold=g, band=band, variance=var, per_block=pb,
                             per_block_all_separable=all(v['separable'] for v in pb.values()))
    print(name, 'global', {k: g[k] for k in ('t', 'extra', 'missing', 'jaccard', 'separable')},
          '| band', {k: band[k] for k in ('t', 'hi', 'extra', 'missing', 'jaccard')},
          '| var', {k: var[k] for k in ('extra', 'missing', 'jaccard')},
          '| per_block_sep', R[f'rule_{name}']['per_block_all_separable'], flush=True)


def main():
    tr = pd.read_parquet(V2 / 'train_structs.parquet', columns=['n_spec', 'n_tims', 'libmask', 'key'])
    pm = pd.read_parquet(V2 / 'pool_meta.parquet', columns=['src', 'train_sid'])
    raw_tr = np.load(G / 'raw_train_fwd.npy'); raw_tr26 = np.load(G / 'raw_train_r2026.npy')
    raw_v2 = np.load(G / 'raw_v2pool_fwd.npy', mmap_mode='r'); raw_v1 = np.load(G / 'raw_pool_v1_fwd.npy', mmap_mode='r')
    # (1) Ahmed の選んだ FP と、raw[:, fp_bits] の一致 (raw の作り方が Ahmed と同じかの確認)
    check_sel(raw_tr, np.load(V2 / 'train_fp_sel.npy', mmap_mode='r'), 'train_fwd')
    check_sel(raw_tr26, np.load(V2 / 'train_fp_sel.npy', mmap_mode='r'), 'train_r2026')
    check_sel(raw_v2, np.load(V2 / 'pool_fp.npy', mmap_mode='r'), 'v2pool_fwd')
    # (2) 頻度の規則
    n = len(tr)
    f_tr = colsum(raw_tr); rules(f_tr, SEL, n, 'train_struct')
    rules(colsum(raw_tr26), SEL, n, 'train_struct_r2026')
    w = tr['n_spec'].to_numpy(np.float64); rules(colsum(raw_tr, w), SEL, float(w.sum()), 'train_spectra')
    w2 = tr['n_tims'].to_numpy(np.float64); rules(colsum(raw_tr, w2), SEL, float(w2.sum()), 'train_tims_spectra')
    f_v1 = colsum(raw_v1); rules(f_v1, SEL, raw_v1.shape[0], 'pool_v1')
    f_v2 = colsum(raw_v2); rules(f_v2, SEL, raw_v2.shape[0], 'v2pool_diag')
    coco = (pm['src'].to_numpy() == 2)
    rules(colsum(raw_v2, rows=coco), SEL, int(coco.sum()), 'v2pool_coconut_only_diag')
    # (3) 0 の bit・全 1 の bit の扱い (選ばれなかった bit の型)
    R['notsel_zero_in_train'] = int(((f_tr == 0) & ~SEL).sum())
    R['notsel_all_in_train'] = int(((f_tr == n) & ~SEL).sum())
    R['sel_zero_in_train'] = int(((f_tr == 0) & SEL).sum())
    R['sel_zero_in_v2pool'] = int(((f_v2 == 0) & SEL).sum())
    R['notsel_n'] = int((~SEL).sum())
    # 選ばれなかった bit の train での頻度の分位 (選ばれた bit との重なりを見る)
    R['freq_quantiles_train'] = dict(
        sel=np.quantile(f_tr[SEL] / n, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).round(6).tolist(),
        notsel=np.quantile(f_tr[~SEL] / n, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).round(6).tolist())
    np.save(G / 'freq_train_fwd.npy', f_tr); np.save(G / 'freq_v2pool_fwd.npy', f_v2); np.save(G / 'freq_pool_v1_fwd.npy', f_v1)
    json.dump(R, open(OUT / 'g0c.json', 'w'), indent=1)
    print(json.dumps({k: R[k] for k in R if not k.startswith('rule_')}, indent=1))


if __name__ == '__main__':
    main()
