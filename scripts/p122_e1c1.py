"""PROP-122 段 0c の前 (司令の判断 (2)、11-02): h_c1′ の e1 の c1 行を写しを除いて作り直す器 (.venv、CPU、数秒〜数分)。

経路 = p100_rows (--c1-extra で K1 の R95 の行を c1 の exclude に足す、h_c1′ の問いだけ・c1 だけ) → p102_dcol (D seed 11) →
p102_s1_rows_fn (jh) → p122_e1h (p120_e1h と同じ割り・同じ学習で h_c1 の c1 の窓だけ採点し直す)。
--stage plan  : 走らせる問い (h_c1′ = K1 の R95 で残った 262 問い ∩ queries_v1 の h panel) と足す行の表を書く
                → data/processed/p122/e1c1/{mids.txt,extra.parquet}
                queries_v1 に無い問い (旧の e1h でも c1 行が無い) は e1 欠けのまま (旧と同じ)。K1 の行の lib が engine の Library の lib と一致 (同じ spec cache) は p100_rows 側で assert
--stage check : 新しい c1 行 (rows_fn の後) を旧 (p2s11 の rows_fn) と比べる
                (a) 足す行が 0 本の問い = 新旧の行が一致 (M の |差| の最大・key の並び) = 配線の identity
                (b) 足す行がある問いの正解の lib_max の分布 (旧の中央値 0.991 → 下がるはず) と候補の数の変化
                → experiments/evidence/p122-s0/e1c1.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p122_e1c1.py --stage plan|check
"""
import argparse, glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
OUT = os.path.join(PR, 'p122/e1c1')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s0')
QV1 = os.path.join(PR, 'p103/s2/queries_v1.parquet')
OLD_ROWS = os.path.join(PR, 'p103/s2/p2/rows_fn_s11/jh_own3d_fix/rows/rows')
NEW_ROWS = os.path.join(PR, 'p122/e1c1/rows_fn_s11/jh_own3d_fix/rows/rows')


def stage_plan():
    d = pickle.load(open(os.path.join(PR, 'p122/k1/draws.pkl'), 'rb'))
    K = pd.read_parquet(os.path.join(PR, 'p122/k1/rows.parquet'))
    keep = sorted(m for m, x in d.items() if len(x['r95']))
    Q = pd.read_parquet(QV1); Q = Q[Q['drop'] == '']
    qh = set(Q.molecule_id[Q.panel == 'h'].astype(str))
    miss = [m for m in keep if m not in qh]          # 旧の e1h でも c1 行が無い問い (e1 欠けのまま、旧と同じ)
    keep = [m for m in keep if m in qh]
    E = K[K.r95 & K.molecule_id.isin(keep)][['molecule_id', 'row', 'lib', 'score', 'copy_pk']].reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'mids.txt'), 'w').write('\n'.join(keep) + '\n')
    E.to_parquet(os.path.join(OUT, 'extra.parquet'), index=False)
    n_with = E.molecule_id.nunique()
    out = dict(n_mids=len(keep), n_h_c1p_not_in_queries_v1=len(miss), not_in_q=miss, n_extra_rows=int(len(E)), n_mids_with_extra=int(n_with), n_mids_no_extra=len(keep) - int(n_with))
    print('[p122 e1c1 plan]', json.dumps(out), flush=True)
    return out


def load_c1(d, mids):
    R = {}
    for f in sorted(glob.glob(os.path.join(d, 'c*of*.pkl'))):
        rec = pickle.load(open(f, 'rb'))['rec']
        for (m, cl), r in rec.items():
            if cl == 'c1' and m in mids:
                R[m] = r
    return R


def stage_check(old_dir=OLD_ROWS, new_dir=NEW_ROWS, smoke=False):
    mids = set(open(os.path.join(OUT, 'mids.txt')).read().split())
    E = pd.read_parquet(os.path.join(OUT, 'extra.parquet'))
    with_extra = set(E.molecule_id)
    old, new = load_c1(old_dir, mids), load_c1(new_dir, mids)
    if smoke:
        mids = set(new)
    Y, _ = pickle.load(open(os.path.join(PR, 'p103/s2/p2/labels_own.pkl'), 'rb'))
    print('[p122 e1c1 check] old', len(old), 'new', len(new), flush=True)
    idt = dict(n=0, key_ne=0, shape_ne=0, max_abs=0.0)
    rows = []
    for m in sorted(mids):
        o, n = old.get(m), new.get(m)
        r = dict(molecule_id=m, extra=m in with_extra, has_old=o is not None, has_new=n is not None)
        if o is not None:
            r.update(n_old=len(o['key']), lib_old=float(o['lib_max']))
        if n is not None:
            r.update(n_new=len(n['key']), lib_new=float(n['lib_max']))
        if o is not None and n is not None and m not in with_extra:
            idt['n'] += 1
            if list(o['key']) != list(n['key']):
                idt['key_ne'] += 1
            elif o['M'].shape != n['M'].shape:
                idt['shape_ne'] += 1
            else:
                idt['max_abs'] = max(idt['max_abs'], float(np.nanmax(np.abs(o['M'].astype(np.float64) - n['M'].astype(np.float64)))) if o['M'].size else 0.0)
        yo = (m, 'c1') in Y
        r['pos_old'] = bool(np.asarray(Y[(m, 'c1')]).any()) if yo else False
        rows.append(r)
    D = pd.DataFrame(rows)
    def q(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return [round(float(x), 4) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None
    ex = D[D.extra & D.has_old & D.has_new]
    out = dict(n_mids=len(mids), n_old=int(D.has_old.sum()), n_new=int(D.has_new.sum()), identity_no_extra=idt,
               extra=dict(n=int(len(ex)), lib_max_old_q=q(ex.lib_old), lib_max_new_q=q(ex.lib_new),
                          f_lib_new_ge095=float((ex.lib_new >= 0.95).mean()) if len(ex) else None,
                          f_lib_old_ge095=float((ex.lib_old >= 0.95).mean()) if len(ex) else None,
                          n_cand_old_med=float(ex.n_old.median()) if len(ex) else None, n_cand_new_med=float(ex.n_new.median()) if len(ex) else None),
               all_new_lib_max_q=q(D.lib_new) if 'lib_new' in D else None, all_old_lib_max_q=q(D.lib_old))
    if smoke:
        print('[p122 e1c1 smoke]', json.dumps(out, ensure_ascii=False, default=float)); return
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'e1c1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p122 e1c1 check]', json.dumps(out, ensure_ascii=False, default=float), flush=True)
    assert idt['n'] > 0 and idt['key_ne'] == 0 and idt['shape_ne'] == 0 and idt['max_abs'] < 1e-3, ('配線の identity (足す行 0 本の問い)', idt)
    assert out['n_new'] == out['n_mids'], ('新しい c1 行の欠け', out['n_new'], out['n_mids'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['plan', 'check'])
    ap.add_argument('--old', default=OLD_ROWS); ap.add_argument('--new', default=NEW_ROWS); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    stage_plan() if a.stage == 'plan' else stage_check(a.old, a.new, a.smoke)


if __name__ == '__main__':
    main()
