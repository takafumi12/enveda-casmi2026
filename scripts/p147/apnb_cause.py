"""PROP-147 段 4: ap の nb_assert (p147-apnb) の pop の不一致の原因の確かめ (読むだけ・判定に使わない、司令 enveda-f3 の 11-17 の依頼)。

見立て (前の runner): 知名度の最大の書き方 `if not (k in kpop and kpop[k] >= pv): kpop[k] = pv` が NaN で既存の値を上書きし、
同じ key の entry の並びで結果が変わる。ここでは手元の経路 (scripts/p117_feat.probe) の kpop の更新の 1 回ずつを記録して確かめる。
  - 2 つの経路の key の loop の違い: p117 は cap (KEY_CAP 1000) の後も「正解の骨格と同じ骨格の PC の entry」(skm) を読む
    (`... and not skm[j]: continue`)。a121 (NB) は cap の後の cand_key 無しの entry を全部飛ばす。
  - 記録から NB の規則 (cap の後の skm の entry を除く) で kpop・kpc を作り直し、NB の A の表 (p121/A.parquet) の pop・from_pc と
    全行で照らす。並び (fz の降順、stable) は同じ z・同じ候補の配列なら両経路で同じ (fz の一致 1.0 は p147-apnb の前提で確認済み)。
出力: experiments/evidence/p147-smoke/p147ap/nb_assert_cause.json (分子ごとの表は書かない)
使い方: P116_WORK=$(realpath data)/processed/p134/libwork PYTHONHASHSEED=0 CASMI_MAX_WORKERS=16 \
  scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p147/apnb_cause.py --lane mm2a_0
"""
import argparse, inspect, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, SC); sys.path.insert(0, os.path.join(ROOT, 'src'))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke/p147ap')

ANCHOR_T = "    T = {}; t0 = time.time()\n"
ANCHOR_UPD = "            if not (k in kpop and kpop[k] >= pv):\n"
ANCHOR_END = "    # p116 の korder (cap の後は既知の key だけ) を再現"


def patch(F):
    """p117_feat.probe の写しに kpop の更新の記録を足した probe_dbg を F に定義する (元の probe は変えない)"""
    src = inspect.getsource(F.probe)
    for a in (ANCHOR_T, ANCHOR_UPD, ANCHOR_END):
        assert src.count(a) == 1, ('p117_feat.probe の目印が 1 つでない', a)
    src = src.replace('def probe(task):', 'def probe_dbg(task):', 1)
    src = src.replace(ANCHOR_T, "    T = {}; t0 = time.time(); _LOG = []\n", 1)
    src = src.replace(ANCHOR_UPD, "            _LOG.append((int(j), float(fz[j]), pv, bool(skm[j]), len(korder) >= R.KEY_CAP, cand_key[j] is None, k, k in kbest))\n" + ANCHOR_UPD, 1)
    src = src.replace(ANCHOR_END, "    res['_log'] = _LOG\n" + ANCHOR_END, 1)
    exec(compile(src, F.__file__ + ':probe_dbg', 'exec'), F.__dict__)


def fold(vis):
    """kpop の書き方そのまま (NaN で上書きされる) と NaN を飛ばす最大"""
    cur, has, nanmax = None, False, np.nan
    for pv in vis:
        if not (has and cur >= pv):
            cur, has = pv, True
        if np.isfinite(pv):
            nanmax = pv if not np.isfinite(nanmax) else max(nanmax, pv)
    return (cur if has else np.nan), nanmax


def run_one(task):
    import p117_feat as F
    r, tab = F.probe_dbg(task)
    if tab is None:
        return task[1], None
    log = r['_log']
    # cap の後の skm の entry (= NB が読まない visit)
    extra = [x for x in log if x[4] and x[5] and x[3]]
    keys_extra = set(x[6] for x in extra)
    out = []
    korder = set(tab['key'])
    for k in keys_extra:
        if k not in korder:
            continue
        vis_all = [x for x in log if x[6] == k]
        vis_nb = [x for x in vis_all if not (x[4] and x[5] and x[3])]
        p_l, nm_l = fold([x[2] for x in vis_all])
        p_nb, nm_nb = fold([x[2] for x in vis_nb])
        out.append(dict(m=task[1], key=k, truth=k in set(r['truth_keys']),
                        pop_local=p_l, pop_nbrule=p_nb, nanmax_local=nm_l, nanmax_nbrule=nm_nb,
                        pc_local=len(vis_all) > 0, pc_nbrule=len(vis_nb) > 0,
                        n_vis=len(vis_all), n_vis_nb=len(vis_nb), n_extra=len(vis_all) - len(vis_nb),
                        extra_pv=[x[2] for x in vis_all if x not in vis_nb],
                        nb_last_nan=bool(vis_nb and not np.isfinite(vis_nb[-1][2])),
                        nb_any_finite=bool(any(np.isfinite(x[2]) for x in vis_nb)),
                        seq=[[round(x[1], 5), x[2], int(x[3]), int(x[4])] for x in vis_all][:40]))
    # 記録の並びが fz の降順 (stable) か = 両経路で同じ並び
    fzs = [x[1] for x in log]
    mono = all(fzs[i] >= fzs[i + 1] for i in range(len(fzs) - 1))
    return task[1], dict(rows=out, n_log=len(log), n_extra=len(extra), mono=mono)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True, choices=['mm2a_0', 'mm2a_1'])
    a = ap.parse_args()
    assert os.environ.get('PYTHONHASHSEED') == '0'
    import multiprocessing as mp
    import pandas as pd
    import p117_feat as F
    R = F.R
    patch(F)
    wk = os.path.join(PR, 'p147/smoke/p147ap', a.lane, 'kroot/kaggle/working')
    zp = os.path.join(wk, 'p096_qz.npz')
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    t0 = time.time()
    F.init(nw, False)
    tasks = [t + ({},) for t in R.lane_tasks(a.lane, 0, zpath=zp)]
    rows, n_extra_mols, mono_bad, n_none = [], 0, 0, 0
    with mp.get_context('fork').Pool(nw) as P:
        for mid, d in P.imap_unordered(run_one, tasks, chunksize=1):
            if d is None:
                n_none += 1
                continue
            rows += d['rows']; n_extra_mols += int(d['n_extra'] > 0); mono_bad += int(not d['mono'])
    A = pd.read_parquet(os.path.join(wk, 'p121/A.parquet'), columns=['molecule_id', 'key', 'pop', 'from_pc', 'f_pconly', 'f_pool', 'f_e2', 'f_lib', 'A_a_inB'])
    A['molecule_id'] = A.molecule_id.astype(str)
    Ai = A.set_index(['molecule_id', 'key'])
    L = pd.read_parquet(os.path.join(PR, f'p147/nbassert/{a.lane}_full1_p117_nbz.parquet'))
    L['molecule_id'] = L.molecule_id.astype(str)
    Li = L.set_index(['molecule_id', 'key'])
    M = A.merge(L, on=['molecule_id', 'key'], suffixes=('_nb', '_l'))
    pa, pl = M.pop_nb.values.astype(np.float32), M.pop_l.values.astype(np.float32)
    bad = ~((np.isnan(pa) & np.isnan(pl)) | (pa == pl))
    mis = set(zip(M.molecule_id[bad], M.key[bad]))

    def eqf(x, y):
        x, y = np.float32(x), np.float32(y)
        return bool((np.isnan(x) and np.isnan(y)) or x == y)
    det, explained, nb_rule_ok, local_ok = [], 0, 0, 0
    for d in rows:
        kk = (d['m'], d['key'])
        if kk not in Ai.index:
            continue
        ar = Ai.loc[kk]
        d['pop_nb_A'] = float(ar['pop']); d['from_pc_nb_A'] = bool(ar['from_pc'])
        d['nbrule_eq_A'] = eqf(d['pop_nbrule'], ar['pop']); nb_rule_ok += d['nbrule_eq_A']
        d['local_eq_L'] = eqf(d['pop_local'], Li.loc[kk, 'pop']) if kk in Li.index else None
        d['pop_differs'] = not eqf(d['pop_local'], d['pop_nbrule'])
        d['in_mismatch'] = kk in mis
        d['from_pc_differs'] = d['pc_local'] != bool(ar['from_pc'])
        d['f_pconly_would_change'] = bool(d['from_pc_differs'] and not ar['f_pool'] and not ar['f_e2'] and not ar['f_lib'])
        d['A_a_inB'] = bool(ar['A_a_inB'])
        # 型: NaN で上書き (NaN を飛ばす最大なら両経路で同じ) か、読む entry の集合の違いそのものか
        d['kind'] = ('same' if not d['pop_differs'] else
                     'nan_overwrite' if eqf(d['nanmax_local'], d['nanmax_nbrule']) else 'set_diff')
        det.append(d)
    pred = set((d['m'], d['key']) for d in det if d['pop_differs'])
    out = dict(prop='PROP-147', lane=a.lane, what='ap の nb_assert の pop の不一致の原因 (手元の経路の kpop の更新の記録、判定に使わない)',
               n_tasks=len(tasks), n_none=n_none, secs=round(time.time() - t0, 1), log_order_fz_desc_all=mono_bad == 0,
               mols_with_extra_visits=n_extra_mols, keys_in_korder_with_extra=len(det),
               mismatch_rows=len(mis), predicted_pop_diff_rows=len(pred), predicted_eq_mismatch=pred == mis,
               mismatch_not_predicted=sorted(map(list, mis - pred)), predicted_not_mismatch=sorted(map(list, pred - mis)),
               nbrule_reproduces_A_pop=f'{nb_rule_ok}/{len(det)}',
               kinds={k: sum(d['kind'] == k for d in det) for k in ('same', 'nan_overwrite', 'set_diff')},
               mismatch_truth_key=sum(d['truth'] for d in det if d['in_mismatch']),
               from_pc_differs=sum(d['from_pc_differs'] for d in det),
               f_pconly_would_change=sum(d['f_pconly_would_change'] for d in det),
               mismatch_in_window_A_a_inB=sum(d['A_a_inB'] for d in det if d['in_mismatch']),
               detail=[{k: v for k, v in d.items() if k not in ('key',)} | dict(key=d['key'])
                       for d in det if d['pop_differs'] or d['from_pc_differs']])
    p = os.path.join(EV, f'nb_assert_cause_{a.lane}.json')
    json.dump(out, open(p, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p147 apnb cause]', json.dumps({k: v for k, v in out.items() if k != 'detail'}, ensure_ascii=False, default=float), flush=True)


if __name__ == '__main__':
    main()
