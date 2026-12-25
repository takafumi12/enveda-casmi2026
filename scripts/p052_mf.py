"""PROP-052 案 1: [M+H]+ を持たない分子で、PubChem の窓全体を MetFrag-lite の点だけで並べたときの正解の順位を F100 と比べる。CPU のみ。

窓・z・行は PROP-048 と同じ (`p048_np.build_tasks` の J-np の task をそのまま使う):
  main    MH 無し 40 分子 (先頭 16 本に MH が無い)。var = all (np-examples の先頭 16 本)
  paired  MH と posnon の両方を持つ 76 分子。var = mh / non (それぞれの adduct の行だけの先頭 16 本)
  pos     (案 2 用の z だけ) MH 無しで posnon を持つ分子の、all の中の posnon の行
点 (候補ごと、spectrum の説明割合の有限値の平均):
  MFA (主)  断片 + adduct ごとの電荷キャリア (H+ と並べて NH4+/Na+/K+/HCOO−/Cl−、罰なし) ± kH
  MF0 (副)  提出経路と同じ `ion_masses(frag, positive)` (H+ / −H+ だけ)
  F100      6,930 bit FP の Bernoulli 対数尤度 ll (PROP-048 と同じ)
  comb      窓の中で標準化した ll + 標準化した MFA (1:1、記述)
順位 (PROP-052 §2.1、memory candidate-window-rank-ties): 正解と casmi.metric の key が同じ行は数えない。
  悲観 = 1 + #(key 違いで上) + #(key 違いで同点)、期待 = 同点を 0.5。同点 = MF は |Δ| ≤ 1e-9、F100 は FP が同一、comb は両方。
  key は「上 + 同点」の行が 500 以下のときだけ計算 (超えたら 1 + 行数 / 期待は key なし)。
  F100 は R0 用に p051 の定義 (`p051_rerank.ranks_all` の pess) も出す。
出力: data/processed/p052/{tasks.pkl, z.npz, mf_ranks.parquet}、experiments/evidence/p052/{mf_per_molecule.parquet, mf_run_meta.json}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_gpu/bin/python scripts/p052_mf.py --stage z
       CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_gpu/bin/python scripts/p052_mf.py --stage mf [--smoke N]
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402
from casmi.channels import metfrag as mfm  # noqa: E402

OUTD = os.path.join(ROOT, 'data/processed/p052')
EV = os.path.join(ROOT, 'experiments/evidence/p052')
POSN = {'[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M+Na]+', '[M+K]+'}
EPS = 1e-9
KEY_MAX = 500
E = 0.000548579909
# キャリアのイオン質量 (中性断片 + これ = イオンの m/z)
SHIFT = {'H': mfm.PROTON, 'NH4': 14.0030740048 + 4 * mfm.H - E, 'Na': 22.9897692820 - E, 'K': 38.9637064864 - E,
         '-H': -mfm.PROTON, 'HCOO': 12.0 + mfm.H + 2 * 15.9949146196 + E, 'Cl': 34.968852682 + E}
CARRIER = {'[M+H]+': ('H',), '[M-H2O+H]+': ('H',), '[M-2H2O+H]+': ('H',), '[M+NH4]+': ('H', 'NH4'), '[M+Na]+': ('H', 'Na'),
           '[M+K]+': ('H', 'K'), '[M-H]-': ('-H',), '[M-H2O-H]-': ('-H',), '[M+CH2O2-H]-': ('-H', 'HCOO'), '[M+Cl]-': ('-H', 'Cl')}


def ion_masses_carriers(frag, carriers):
    ks = np.arange(-2, 3) * mfm.H
    base = (frag[:, None] + ks[None, :]).ravel()
    return np.sort(np.concatenate([base + SHIFT[c] for c in carriers]))


# ---------------------------------------------------------------- task と z
def stage_z():
    import torch
    import p048_np as p48
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    torch.set_num_threads(int(os.environ.get('P052_TORCH_THREADS', '8')))
    t0 = time.time(); os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    tasks = [t for t in p48.build_tasks() if t['panel'] == 'J-np']
    out = []
    for t in tasks:
        g = t['groups']
        role = 'main' if t['group'] != 'MH' else ('paired' if 'mh' in g and 'non' in g else 'mh_only')
        if role == 'mh_only':
            continue
        keep = {'all': g['all']} if role == 'main' else {'mh': g['mh'], 'non': g['non']}
        if role == 'main':
            pos = g['all'][g['all'].adduct.isin(POSN)].reset_index(drop=True)
            if len(pos):
                keep['pos'] = pos
        out.append(dict(molecule_id=t['molecule_id'], tsmi=t['tsmi'], target=t['target'], group=t['group'], role=role,
                        rows=t['rows'], groups=keep))
    n_main = sum(t['role'] == 'main' for t in out); n_pair = sum(t['role'] == 'paired' for t in out)
    assert n_main == 40 and n_pair == 76, (n_main, n_pair)
    for t in out:
        for v, df in t['groups'].items():
            assert len(df) > 0, (t['molecule_id'], v)
            for a, m in zip(df.adduct, df.ionization_mode):
                assert a in CARRIER, a
                assert (m == 'positive') == a.endswith('+'), (a, m)
    Z, st = p48.molecule_z(out, g2.F100)
    np.savez_compressed(os.path.join(OUTD, 'z.npz'), **{f'{t["molecule_id"]}__{v}': Z[i][v].astype(np.float32)
                                                         for i, t in enumerate(out) for v in t['groups']})
    pickle.dump(out, open(os.path.join(OUTD, 'tasks.pkl'), 'wb'))
    print(f'[p052 z] main {n_main} paired {n_pair} pos {sum("pos" in t["groups"] for t in out)} {st} {time.time()-t0:.0f}s', flush=True)


# ---------------------------------------------------------------- 順位
_K = {}


def _keys(S, idx):
    from casmi.metric import metric_key
    out = []
    for j in idx:
        j = int(j)
        if j not in _K:
            _K[j] = metric_key(S[j])
        out.append(_K[j])
    return np.array(out, dtype=object)


def rank_generic(above, tie, S, tkey):
    """→ dict(pess, exp, n_above, n_tie, keyed, n_tkey)。上 + 同点の行が KEY_MAX 以下なら正解と同じ key の行を除く。"""
    idx = np.where(above | tie)[0]
    na, nt = int(above.sum()), int(tie.sum())
    if len(idx) <= KEY_MAX:
        other = _keys(S, idx) != tkey
        a = int((other & above[idx]).sum()); t = int((other & tie[idx]).sum())
        return dict(pess=1 + a + t, exp=1 + a + 0.5 * t, n_above=na, n_tie=nt, keyed=True, n_tkey=int((~other).sum()))
    return dict(pess=1 + na + nt, exp=1 + na + 0.5 * nt, n_above=na, n_tie=nt, keyed=False, n_tkey=-1)


def mf_scores(frags, tfrag, specs, mode):
    """frags: 候補の断片質量の list。→ (候補の点 [n], 正解の点, 有効な spectrum 数)。"""
    cols, tcol = [], []
    for mz, it, prec, add in specs:
        if mode == 'A':
            fn = lambda f: ion_masses_carriers(f, CARRIER[add])  # noqa: E731
        else:
            pos = add.endswith('+')
            fn = lambda f: mfm.ion_masses(f, pos)  # noqa: E731
        tv, _ = mfm.explained(mz, it, prec, fn(tfrag))
        if not np.isfinite(tv):
            continue
        cols.append(np.array([mfm.explained(mz, it, prec, fn(f))[0] for f in frags]))
        tcol.append(tv)
    if not cols:
        return None, np.nan, 0
    M = np.vstack(cols)
    assert np.isfinite(M).all(), '有効な spectrum で候補の点が NaN'
    return M.mean(0), float(np.mean(tcol)), len(cols)


def work(job):
    from casmi.channels import pubfp
    from casmi.metric import metric_key
    _K.clear()
    mid, role, target, tsmi, specs, zs = job
    t0 = time.time()
    bits = g2._W['bits']
    smis = g2.window(float(target))
    F, S, frags = [], [], []
    for s_ in smis:
        f = pubfp._fp_one(s_)
        if f is not None:
            F.append(f[bits]); S.append(s_); frags.append(mfm.fragment_masses(s_))
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    tf0 = pubfp._fp_one(tsmi)
    assert tf0 is not None, tsmi
    tf = tf0[bits].astype(np.float32)
    tfrag = mfm.fragment_masses(tsmi)
    assert len(tfrag) > 0, tsmi
    tkey = metric_key(tsmi)
    same = (F == tf[None, :]).all(1) if len(F) else np.zeros(0, bool)
    n_other51 = int(sum(1 for j in np.where(same)[0] if metric_key(S[j]) != tkey))
    rows = []
    for var, sp in specs.items():
        r = dict(molecule_id=mid, role=role, var=var, n_window=len(smis), n_fp=len(F), n_spec=len(sp),
                 n_peaks_med=float(np.median([len(x[0]) for x in sp])), adducts=';'.join(x[3] for x in sp),
                 n_same_fp=int(same.sum()), n_same_fp_other=n_other51)
        if len(F) == 0:
            rows.append(r); continue
        z = zs[var].astype(np.float32)
        lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        ll = F @ (lp - ln) + ln.sum(); tll = float(tf @ (lp - ln) + ln.sum())
        ab = (ll > tll) & ~same
        r['f100_rank51'] = int(1 + ab.sum() + n_other51)
        for k_, v_ in rank_generic(ab, same, S, tkey).items():
            r[f'f100_{k_}'] = v_
        mfa, tmfa, nva = mf_scores(frags, tfrag, sp, 'A')
        mf0, tmf0, nv0 = mf_scores(frags, tfrag, sp, '0')
        r['n_valid_spec'] = nva
        if mfa is None:
            rows.append(r); continue
        assert (mfa >= mf0 - 1e-12).all() and tmfa >= tmf0 - 1e-12, 'MFA < MF0 (キャリアは ion を足すだけのはず)'
        r['mfa_gt_mf0'] = int((mfa > mf0 + EPS).sum()); r['mfa_nonzero'] = float((mfa > 0).mean())
        r['t_mfa'], r['t_mf0'] = tmfa, tmf0
        r['w_mfa_med'] = float(np.median(mfa)); r['t_mfa_q'] = float((mfa < tmfa - EPS).mean())
        for name, s, ts in (('mfa', mfa, tmfa), ('mf0', mf0, tmf0)):
            for k_, v_ in rank_generic(s > ts + EPS, np.abs(s - ts) <= EPS, S, tkey).items():
                r[f'{name}_{k_}'] = v_
        sl, sm = ll.std(), mfa.std()
        c = (ll - ll.mean()) / (sl if sl > 0 else 1.0) + (mfa - mfa.mean()) / (sm if sm > 0 else 1.0)
        tc = (tll - ll.mean()) / (sl if sl > 0 else 1.0) + (tmfa - mfa.mean()) / (sm if sm > 0 else 1.0)
        tie = same & (np.abs(mfa - tmfa) <= EPS)
        for k_, v_ in rank_generic((c > tc) & ~tie, tie, S, tkey).items():
            r[f'comb_{k_}'] = v_
        rows.append(r)
    for r in rows:
        r['secs'] = round(time.time() - t0, 1)
    return rows


def stage_mf(smoke):
    from casmi.spectra import preprocess
    t0 = time.time(); os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tasks = pickle.load(open(os.path.join(OUTD, 'tasks.pkl'), 'rb'))
    Z = np.load(os.path.join(OUTD, 'z.npz'))
    jobs = []
    for t in tasks:
        vs = ['all'] if t['role'] == 'main' else ['mh', 'non']
        specs = {}
        for v in vs:
            df = t['groups'][v]
            sp = []
            for m, i, p, a in zip(df.ms2_mzs, df.ms2_normalized_intensities, df.precursor_mz, df.adduct):
                mz, it = preprocess(np.asarray(m), np.asarray(i), float(p))
                sp.append((mz.astype(np.float64), it.astype(np.float64), float(p), a))
            specs[v] = sp
        jobs.append((t['molecule_id'], t['role'], t['target'], t['tsmi'], specs, {v: Z[f'{t["molecule_id"]}__{v}'] for v in vs}))
    if smoke:
        jobs = [j for j in jobs if j[1] == 'main'][:smoke]
    order = np.argsort([-len(j[4]) * j[2] for j in jobs], kind='stable')   # 重い (質量・var が多い) 順に
    rows = []
    with get_context('fork').Pool(workers, initializer=g2.init) as P:
        for n, rs in enumerate(P.imap_unordered(work, [jobs[i] for i in order], chunksize=1)):
            rows += rs
            print(f'  {n+1}/{len(jobs)} {rs[0]["molecule_id"]} n_window {rs[0]["n_window"]} {rs[0]["secs"]}s (経過 {time.time()-t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows).sort_values(['role', 'molecule_id', 'var']).reset_index(drop=True)
    empty = int((df.drop_duplicates('molecule_id').n_window == 0).sum())
    assert empty <= 2, f'窓が空の分子 {empty} > 2'
    ok = (df.n_window > 0) & (df.n_valid_spec.fillna(0) > 0)
    assert df.loc[ok, ['mfa_pess', 'mf0_pess', 'f100_pess', 'comb_pess']].notna().all().all(), '点が欠けた行がある'
    assert (df.mfa_gt_mf0.fillna(0) > 0).any(), 'MFA と MF0 が全分子で同じ (キャリアの配線切れ)'
    meta = dict(n_rows=len(df), n_mol=int(df.molecule_id.nunique()), empty_window=empty,
                no_valid_spec=int((df.n_valid_spec == 0).sum()), secs=round(time.time() - t0), smoke=smoke,
                total_window=int(df.drop_duplicates('molecule_id').n_window.sum()))
    tag = '_smoke' if smoke else ''
    df.to_parquet(os.path.join(OUTD, f'mf_ranks{tag}.parquet'), index=False)
    if not smoke:
        df.to_parquet(os.path.join(EV, 'mf_per_molecule.parquet'), index=False)
        json.dump(meta, open(os.path.join(EV, 'mf_run_meta.json'), 'w'), indent=1)
    print(f'[p052 mf] DONE {meta}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['z', 'mf'], required=True)
    ap.add_argument('--smoke', type=int, default=0)
    a = ap.parse_args()
    stage_z() if a.stage == 'z' else stage_mf(a.smoke)
