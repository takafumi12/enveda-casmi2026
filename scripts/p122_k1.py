"""PROP-122 段 0a (K1、.venv_fwd・CPU): h_c1 の戻す参照の候補ごとに照合の点と peak の突き合わせを数え、写し (R_copy・R95) を決める。

h_c1 の作り (`p117_feat.lane_tasks` の h_c1 分岐) と同じ候補 = 正解の構造 (own の key) の library の行のうち、問いの library と別・
同じ極性・library の窓 (target ± ppm_win) の中。旧の抽出 (≤ 10 本、種 = crc32(molecule_id)) を lane_tasks で作り直して照合する (identity)。
候補の行ごと:
  score  = 問いの spectrum (同じ極性、先頭 16 本) との照合の点の最大 (p117_feat.probe の lib と同じ関数: L.prep → spectra.search kind 0)
  peak   = 両向きの peak の一致の割合 (0.01 Da 以内に相手がある peak の割合、問い → 参照・参照 → 問い の小さい方) の最大
           と、そのときの前駆体 m/z の差 (問いの precursor_mz − 参照の precursor_mz)
  copy_pk = peak ≥ 0.90 かつ |前駆体の差| ≤ 0.01 (同じ問いの spectrum で両方)
  R_copy = copy_pk ∪ score ≥ 0.99 / R95 = R_copy ∪ score ≥ 0.95 (論点 1)
新しい抽出 (論点 1、旧の抽出を保つ): 旧の ≤ 10 本から写しを除き、min(10, 写しでない候補の数) に足りない分を写しでない残りから
  種 crc32(molecule_id + '#p122') で補う。写しでない候補が 0 本の問いは h_c1′ から外す。
正解の lib (新) = 新しく戻す行の score の最大 (probe の正解の lib と同じ: own の他の行は抜かれ、戻した行だけが窓に残る)。
非正解の lib は抽出に依らない → 旧の p117/feat/h_c1 の表の非正解の最大で lib_rank 1 (正解の lib ≥ 非正解の最大) を数える。
目標 (判定の C1) = p120/feat の mm2a_0〜2 (C1 層) と jnp_c1 (C1 層) の正解の lib (集合に正解のある分子)。
出力: data/processed/p122/k1/rows.parquet・draws.pkl (git 外)、experiments/evidence/p122-s0/k1.json
usage: scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p122_k1.py
"""
import json, os, pickle, sys, time, zlib

os.environ.setdefault('NUMBA_NUM_THREADS', '8')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p116_r0 as R  # noqa: E402
import p117_feat as F  # noqa: E402

PR = R.PR
OUT = os.path.join(PR, 'p122/k1')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s0')
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']
T0 = time.time()


def log(*a):
    print(f'[p122 k1 {time.time()-T0:.0f}s]', *a, flush=True)


def peak_frac(a, b, tol=0.01):
    """a の peak のうち b に 0.01 Da 以内の相手がある割合 (a・b は昇順)"""
    if len(a) == 0:
        return 0.0
    if len(b) == 0:
        return 0.0
    j = np.searchsorted(b, a)
    lo = np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)])
    hi = np.abs(b[np.clip(j, 0, len(b) - 1)] - a)
    return float((np.minimum(lo, hi) <= tol + 1e-9).mean())


def shape(v, w=None):
    v = np.asarray(v, float)
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    o = np.argsort(v); v, w = v[o], w[o]
    cw = np.cumsum(w) / w.sum()

    def q(p):
        return float(v[np.searchsorted(cw, p)])
    b = pd.cut(v, BINS, labels=LBL)
    fr = {l: float(w[b == l].sum() / w.sum()) for l in LBL}
    return dict(n=int(len(v)), n_eff=float(w.sum() ** 2 / (w ** 2).sum()), q25=q(0.25), q50=q(0.5), q75=q(0.75),
                f_095_099=float(w[(v >= 0.95) & (v < 0.99)].sum() / w.sum()), f_lt05=float(w[v < 0.5].sum() / w.sum()),
                f_ge099=float(w[v >= 0.99].sum() / w.sum()), bands=fr)


def g0a(s):
    ok = dict(q25=0.67 <= s['q25'] <= 0.86, q50=0.76 <= s['q50'] <= 0.91, q75=0.84 <= s['q75'] <= 0.95,
              f_095_099=s['f_095_099'] <= 0.10, f_lt05=s['f_lt05'] <= 0.10)
    return dict(ok=ok, pass_=all(ok.values()))


def main():
    sys.path.insert(0, R.V3CODE)
    from casmi.library import Library, SearchCfg
    from casmi import spectra as spmod, chem
    assert os.path.realpath(chem.__file__).startswith(os.path.realpath(R.V3CODE)), chem.__file__
    L = Library(R.WORK, verbose=False)
    W = F._W
    W['L'] = L; W['cfg'] = SearchCfg(); W['spmod'] = spmod
    W['lib_key'] = L.struct_key[L.sid]
    lk = pd.Series(W['lib_key'])
    W['rows_of'] = {k: np.asarray(ix) for k, ix in lk.groupby(lk.values).indices.items()}
    c = W['cfg']
    log('library', len(L.sid))
    tasks = F.lane_tasks('h_c1', 0)
    old_keep = {t[1]: np.asarray(t[7]['readd_rows']) for t in tasks}
    log('h_c1 tasks', len(tasks))
    # 候補 (lane_tasks の h_c1 分岐の写し) を作り直し、旧の抽出を同じ種で再現 (identity)
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/h/test.parquet'))
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    truth = {str(m): [s] for m, s in zip(tr.molecule_id, tr.smiles)}
    tkey = {str(m): k for m, k in zip(tr.molecule_id, tr.key)}
    libc = L.lib; modes = L.mode
    rows_out, draws = [], {}
    nid_ne = 0
    for t in tasks:
        mid, target, queries = t[1], t[2], t[5]
        sub = te[te.molecule_id.astype(str) == mid]
        own = {tkey[mid]} | set(k for k in (chem.score_key(s) for s in truth[mid]) if k)
        qrows = sub.spectrum_id.values.astype(np.int64)
        qlibs = set(libc[qrows].tolist())
        qmodes = set(1 if x == 'positive' else -1 for x in sub.ionization_mode)
        rows = np.unique(np.concatenate([W['rows_of'][k] for k in own if k in W['rows_of']] or [np.zeros(0, np.int64)]))
        cand = rows[(~np.isin(libc[rows], list(qlibs))) & np.isin(modes[rows], list(qmodes))]
        nms_ = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
        nms_ = nms_[np.isfinite(nms_)]
        tgt = float(np.median(nms_)); tol = tgt * c.ppm_win * 1e-6
        cand = cand[np.abs(L.smass[cand] - tgt) <= tol]
        rng = np.random.default_rng(F._seed(mid))
        keep = np.sort(rng.choice(cand, min(F.C1_CAP, len(cand)), replace=False))
        if not np.array_equal(keep, old_keep[mid]):
            nid_ne += 1
        # 問いの spectrum (probe と同じ先頭 16 本・同じ prep)
        qs = []
        for (mz, it, mode), r in zip(queries, sub.itertuples()):
            qm, qp = L.prep(mz, it, c)
            o = np.argsort(mz)
            qs.append((qm, qp, mode, np.asarray(mz)[o], float(r.precursor_mz)))
        assert len(qs) == len(queries)
        sc = np.zeros(len(cand), np.float32); pk = np.zeros(len(cand)); dp = np.full(len(cand), np.inf); cpk = np.zeros(len(cand), bool)
        for qm, qp, mode, qmz_raw, qprec in qs:
            mm = modes[cand] == mode
            if not mm.any():
                continue
            cc = cand[mm]
            if len(qm):
                s_ = spmod.search(qm, qp, cc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
                sc[mm] = np.maximum(sc[mm], s_)
            for j, r in zip(np.where(mm)[0], cc):
                rm = np.sort(np.asarray(L.mz[L.off[r]:L.off[r + 1]], np.float64))
                f = min(peak_frac(qmz_raw, rm), peak_frac(rm, qmz_raw))
                d = abs(qprec - float(L.prec[r]))
                if f > pk[j]:
                    pk[j] = f
                if d < dp[j]:
                    dp[j] = d
                if f >= 0.90 and d <= 0.01:
                    cpk[j] = True
        rc = cpk | (sc >= 0.99)
        r95 = rc | (sc >= 0.95)
        ok_set = set(keep.tolist())
        for j, r in enumerate(cand):
            rows_out.append(dict(molecule_id=mid, row=int(r), lib=int(libc[r]), mode=int(modes[r]), score=float(sc[j]), peak=float(pk[j]),
                                 dprec=float(dp[j]), copy_pk=bool(cpk[j]), r_copy=bool(rc[j]), r95=bool(r95[j]), old_keep=int(r) in ok_set))
        dd = dict(cand=cand, old=keep, t_lib_old=float(sc[np.isin(cand, keep)].max()) if len(keep) else 0.0)
        for nm, cp in (('rc', rc), ('r95', r95)):
            nc = cand[~cp]
            need = min(F.C1_CAP, len(nc))
            k0 = keep[np.isin(keep, nc)]
            rest = nc[~np.isin(nc, k0)]
            add = np.zeros(0, np.int64)
            if need > len(k0):
                rng2 = np.random.default_rng(zlib.crc32((mid + '#p122').encode()) & 0xffffffff)
                add = rng2.choice(rest, need - len(k0), replace=False)
            new = np.sort(np.concatenate([k0, add]).astype(np.int64))
            dd[nm] = new
            dd[f'{nm}_nadd'] = int(len(add))
            dd[f't_lib_{nm}'] = float(sc[np.isin(cand, new)].max()) if len(new) else None
        draws[mid] = dd
    log('identity (旧の抽出の再現) 不一致', nid_ne)
    assert nid_ne == 0, nid_ne
    D = pd.DataFrame(rows_out)
    os.makedirs(OUT, exist_ok=True)
    D.to_parquet(os.path.join(OUT, 'rows.parquet'), index=False)
    pickle.dump(draws, open(os.path.join(OUT, 'draws.pkl'), 'wb'))
    # 旧の h_c1 の表と照合 (旧の正解の lib が K1 の旧の抽出の最大と一致するか)
    T = pd.read_parquet(os.path.join(PR, 'p117/feat/h_c1.parquet')); T['molecule_id'] = T.molecule_id.astype(str)
    tl = T[T.y].groupby('molecule_id').lib.max()
    oth = T[~T.y].groupby('molecule_id').lib.max()
    chk = pd.Series({m: d['t_lib_old'] for m, d in draws.items()})
    common = tl.index.intersection(chk.index)
    diff = (tl.reindex(common) - chk.reindex(common)).abs()
    log('旧の正解の lib の再現: n', len(common), 'max|diff|', float(diff.max()))
    out = dict(n_task=len(tasks), n_cand_rows=int(len(D)), identity_old_draw_mismatch=nid_ne,
               old_truth_lib_reproduce=dict(n=int(len(common)), max_abs_diff=float(diff.max()), n_gt_1e4=int((diff > 1e-4).sum())))
    # 行の数え
    for nm in ('copy_pk', 'r_copy', 'r95'):
        out[f'rows_{nm}'] = int(D[nm].sum())
        out[f'rows_{nm}_in_old'] = int((D[nm] & D.old_keep).sum())
    out['rows_score_ge099'] = int((D.score >= 0.99).sum()); out['rows_pk_only'] = int((D.copy_pk & (D.score < 0.99)).sum())
    out['rows_score099_not_pk'] = int((~D.copy_pk & (D.score >= 0.99)).sum())
    out['old_keep_rows'] = int(D.old_keep.sum())
    out['score_q_old_keep'] = [float(x) for x in np.percentile(D[D.old_keep].score, [10, 25, 50, 75, 90])]
    out['peak_q_old_keep'] = [float(x) for x in np.percentile(D[D.old_keep].peak, [10, 25, 50, 75, 90])]
    # 問いの数え
    q = {}
    for nm in ('rc', 'r95'):
        dropped = [m for m, d in draws.items() if len(d[nm]) == 0]
        changed = [m for m, d in draws.items() if len(d[nm]) and not np.array_equal(d[nm], d['old'])]
        q[nm] = dict(n_kept=len(draws) - len(dropped), n_dropped=len(dropped), n_changed=len(changed),
                     n_with_add=int(sum(d[f'{nm}_nadd'] > 0 for d in draws.values())),
                     nref_q=[float(x) for x in np.percentile([len(d[nm]) for d in draws.values() if len(d[nm])], [10, 25, 50, 75, 90])])
    q['old'] = dict(n=len(draws), nref_q=[float(x) for x in np.percentile([len(d['old']) for d in draws.values()], [10, 25, 50, 75, 90])])
    out['queries'] = q
    # 正解の lib の形 (h_c1 の全問い、学習の問いの絞りは gate 0 の本番で) と lib_rank 1 率
    shp = {}
    for nm, col in (('old', 't_lib_old'), ('rc', 't_lib_rc'), ('r95', 't_lib_r95')):
        v = pd.Series({m: d[col] for m, d in draws.items() if d[col] is not None}).astype(float)
        s = shape(v.values)
        o = oth.reindex(v.index).fillna(0.0)
        s['lib_rank1'] = float(((v >= o) & (v > 0)).mean())
        s['G0a'] = g0a(s)
        shp[nm] = s
    out['h_c1_truth_lib'] = shp
    # 目標 = 判定の C1 (p120/feat、集合に正解のある分子)
    P = pd.read_parquet(os.path.join(PR, 'p120/pred/per_mol.parquet'))
    tg = {}
    vals = {}
    for grp, lanes in (('mm2a_C1', ['mm2a_0', 'mm2a_1', 'mm2a_2']), ('jnp_c1', ['jnp_c1'])):
        v, r1, nr = [], [], []
        for l in lanes:
            Fe = pd.read_parquet(os.path.join(PR, 'p120/feat', f'{l}.parquet'))
            c1m = set(P[(P.lane == l) & (P.layer == 'C1')].molecule_id.astype(str))
            Fe = Fe[Fe.molecule_id.astype(str).isin(c1m)]
            t = Fe[Fe.y].sort_values('lib', ascending=False).drop_duplicates('molecule_id')
            v += t.lib.tolist(); r1 += (t.lib_rank == 1).tolist(); nr += t.nref.tolist()
        s = shape(v); s['lib_rank1'] = float(np.mean(r1)); s['truth_nref_med'] = float(np.median(nr))
        tg[grp] = s; vals[grp] = np.asarray(v)
    # 帯の重みの目標 (論点 1、事前に固定: mm2a_C1 と jnp_c1 の帯の割合の等しい重みの平均)
    tg['band_target'] = {l: 0.5 * (tg['mm2a_C1']['bands'][l] + tg['jnp_c1']['bands'][l]) for l in LBL}
    out['target'] = tg
    # 予備の順の 3 段目 (帯の重み、w = 目標の帯の割合 / 自分の帯の割合、上限 5) の下見 (h_c1′ の全問い。本番の G0 は主の学習の問いで)
    bw = {}
    for nm, col in (('rc', 't_lib_rc'), ('r95', 't_lib_r95')):
        v = pd.Series({m: d[col] for m, d in draws.items() if d[col] is not None}).astype(float)
        b = pd.cut(v.values, BINS, labels=LBL)
        own_f = {l: float((b == l).mean()) for l in LBL}
        wt = {l: (min(5.0, tg['band_target'][l] / own_f[l]) if own_f[l] > 0 else 0.0) for l in LBL}
        w = np.array([wt[l] for l in b])
        s = shape(v.values, w)
        o = oth.reindex(v.index).fillna(0.0).values
        r1 = (v.values >= o) & (v.values > 0)
        s.update(own_bands=own_f, w_by_band=wt, lib_rank1_w=float((w * r1).sum() / w.sum()), lib_rank1_unw=float(r1.mean()),
                 lib_rank1_by_band={l: (float(r1[b == l].mean()) if (b == l).any() else None) for l in LBL}, G0a=g0a(s))
        bw[nm] = s
    out['band_weight_preview'] = bw
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'k1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log(json.dumps(dict(queries=q, shape={k: {kk: v[kk] for kk in ('n', 'q25', 'q50', 'q75', 'f_095_099', 'f_lt05', 'lib_rank1')} for k, v in shp.items()},
                        target={k: {kk: tg[k][kk] for kk in ('n', 'q25', 'q50', 'q75', 'f_095_099', 'f_lt05', 'lib_rank1')} for k in ('mm2a_C1', 'jnp_c1')}),
                   ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
