"""PROP-142 設計レビュー 1 巡目の反映 (B1・B2・B3・M2、.venv・CPU)。gate 0 の判定 (g0.json) は替えない (記述の読み直し)。
  B3: 土台を今の本番の作り方 (NPX@R = engine 1 R_m・155 列・np を学ぶ交差の C、PROP-136 S3-4、守りなし) に替えて、決定の対と上限を数え直す。
      C の点 = 10 本 (割り r1〜r4・r6 × 半分) × seed の確率の平均。np の分子 (EV1.C1) は使わない (S_C2・S_MM2 は np を含まない、assert)
  B2: 上限 (2〜25 位の正解を全部 1 位に) を EV1 (NPX@R の守りなし = p136/s3_4 の R_off、δ@up1 も併記) と S_C2・S_MM2 で計算して保存
  B1: 後段の融合 (δ の logit + w·M の分子内の z、w の格子 0〜2 を半分で選び残り半分で読む) を分子ごとの差にして塊の bootstrap の CI、
      U(0) = M の点を分子の中で並べ替え (欠けは並べ替えない) を 200 回 → null の分布。層ごとの取り返し率 r = (M − null の中央) / 上限
  M2: 相手が既知 / 未知の差の CI、既知 ∧ fz が外す対での M の正答率
出力: experiments/evidence/p142-g0/rev1.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p142/gate0_rev1.py
"""
import glob, hashlib, json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gate0_judge as GJ  # noqa: E402

PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
OUT = os.path.join(PR, 'p142/g0')
EVR = os.path.join(ROOT, 'experiments/evidence/p142-g0')
ARMS = sorted(glob.glob(os.path.join(PR, 'p136/fit_xr/R/arms/NPX_r*_h*')))
W_GRID = GJ.W_GRID
NPERM, BSEED = 200, 20261113
W = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}


def cross_scores(lane):
    v = []
    for a in ARMS:
        p = pickle.load(open(os.path.join(a, 'pred.pkl'), 'rb'))['pred'][lane]
        v += [p[s][0] for s in sorted(p)]
    return np.mean(v, axis=0)


def half(m):
    return int(hashlib.sha256(('p142-g0#' + m).encode()).hexdigest()[0], 16) % 2


def prep_arrays(C):
    """分子ごとに (logit, M, A_a_rank, k, y) の配列"""
    out = {}
    for m, g in C.groupby('molecule_id', sort=False):
        out[m] = (g.dl.values, g.mval.values.astype(float), g.A_a_rank.values, g.k.values, g.y.values)
    return out


def rr_of(dl, mz, a, k, y, w):
    s = dl + w * mz
    o = np.lexsort((a, -s))
    seen, pos = set(), 0
    for i in o:
        if k[i] in seen:
            continue
        seen.add(k[i]); pos += 1
        if y[i]:
            return 1.0 / pos if pos <= 25 else 0.0
        if pos >= 25:
            return 0.0
    return 0.0


def zscore(x):
    ok = np.isfinite(x)
    z = np.full(len(x), -3.0)
    if ok.sum() > 1 and np.std(x[ok]) > 0:
        z[ok] = (x[ok] - x[ok].mean()) / x[ok].std(ddof=1)
    elif ok.any():
        z[ok] = 0.0
    return z


def fusion_diffs(A, perm_seed=None):
    """分子ごとの差 (読む側の w − w=0) と、両半分で選んだ w"""
    rng = np.random.default_rng(perm_seed) if perm_seed is not None else None
    Z = {}
    for m, (dl, mv, a, k, y) in A.items():
        x = mv.copy()
        if rng is not None:
            ok = np.isfinite(x); x[ok] = rng.permutation(x[ok])
        Z[m] = zscore(x)
    R = {m: {w: rr_of(A[m][0], Z[m], A[m][2], A[m][3], A[m][4], w) for w in W_GRID} for m in A}
    mids = np.array(list(A)); hv = np.array([half(m) for m in mids])
    diff, wsel = {}, {}
    for h in (0, 1):
        sel, rd = mids[hv == h], mids[hv != h]
        gain = {w: np.mean([R[m][w] - R[m][0.0] for m in sel]) for w in W_GRID}
        wb = max(W_GRID, key=lambda w: (gain[w], -w))
        wsel[h] = wb
        for m in rd:
            diff[m] = R[m][wb] - R[m][0.0]
    return diff, wsel


def _perm(args):
    A, sd = args
    d, _ = fusion_diffs(A, sd)
    return d


def boot_mean(vals, cls, nb=2000, seed=BSEED):
    df = pd.DataFrame(dict(v=vals, cl=cls)).groupby('cl').v.agg(['sum', 'count'])
    s, c = df['sum'].values, df['count'].values
    idx = np.random.default_rng(seed).integers(0, len(df), size=(nb, len(df)))
    est = s[idx].sum(1) / c[idx].sum(1)
    return dict(n=int(c.sum()), pt=float(s.sum() / c.sum()), lo=float(np.quantile(est, 0.025)), hi=float(np.quantile(est, 0.975)))


def cap25(rr):
    rr = np.asarray(rr, float)
    return float(np.where((rr > 0) & (rr < 1), 1 - rr, 0).sum() / len(rr))


def main():
    assert len(ARMS) == 10, ARMS
    M = pd.read_parquet(os.path.join(OUT, 'mols.parquet'))
    S = pd.read_parquet(os.path.join(OUT, 'mscore.parquet'))
    S = S[S.model == 'ahmed'].assign(mval=lambda d: d.ctr + d.fph)[['lane', 'molecule_id', 'smiles', 'mval']]
    res = dict(prop='PROP-142', stage='rev1', base='NPX@R (PROP-136 S3-4、10 本の交差の C の確率の平均、守りなし)', arms=[os.path.basename(a) for a in ARMS])
    # ---- B2: EV1 の上限 (層ごと、D_EV1 の重みつき)
    E = pd.read_parquet(os.path.join(PR, 'p136/s3_4/ev1_s3_4.parquet'))
    capE = {}
    for col in ('R_off', 'R'):
        capE[col] = {ly: dict(n=int((E.layer == ly).sum()), mrr=float(E.loc[E.layer == ly, col].mean()), cap25=cap25(E.loc[E.layer == ly, col]))
                     for ly in W}
        capE[col]['D_EV1_cap25'] = sum(W[ly] * capE[col][ly]['cap25'] for ly in W)
    Md = M[M.lane == 'ev1']
    rrd = np.where((Md.rank_delta > 0) & (Md.rank_delta <= 25), 1 / Md.rank_delta.clip(lower=1), 0)
    capE['delta_up1'] = {ly: dict(cap25=float(np.where((rrd > 0) & (rrd < 1), 1 - rrd, 0)[Md.layer.values == ly].sum() / {'C1': 491, 'C2a': 593, 'C2b': 487}[ly])) for ly in W}
    capE['delta_up1']['D_EV1_cap25'] = sum(W[ly] * capE['delta_up1'][ly]['cap25'] for ly in W)
    res['cap_ev1'] = capE
    # ---- B3: NPX@R の上で決定の対を作り直す
    pairs, sets_rows = [], []
    fus_in = {}
    for st in ('S_C2', 'S_MM2'):
        Ms = M[M.set == st]
        if st == 'S_C2':
            assert not Ms[Ms.lane == 'ev1'].layer.eq('C1').any()
        rows = []
        for ln in sorted(Ms.lane.unique()):
            F = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{ln}.parquet'),
                                columns=['molecule_id', 'smiles', 'key', 'mkey', 'y', 'A_a_rank', 'fz'])
            sc = cross_scores(ln)
            assert len(sc) == len(F), (ln, len(sc), len(F))
            F = F.assign(molecule_id=F.molecule_id.astype(str), dscore=sc, lane=ln)
            rows.append(F[F.molecule_id.isin(set(Ms[Ms.lane == ln].molecule_id))])
        C = pd.concat(rows, ignore_index=True)
        C['k'] = C.mkey.fillna('#' + C.key)
        C = C.merge(S, on=['lane', 'molecule_id', 'smiles'], how='left', validate='many_to_one')
        p = C.dscore.clip(1e-6, 1 - 1e-6); C['dl'] = np.log(p / (1 - p))
        C['mid'] = C.lane + '|' + C.molecule_id
        D = C.sort_values(['mid', 'dscore', 'A_a_rank'], ascending=[True, False, True], kind='stable').drop_duplicates(['mid', 'k'])
        D['r'] = D.groupby('mid').cumcount() + 1
        info = Ms.assign(mid=Ms.lane + '|' + Ms.molecule_id).set_index('mid')
        for mid, g in D.groupby('mid', sort=False):
            t = g[g.y]
            rr = 1 / t.r.iloc[0] if len(t) and t.r.iloc[0] <= 25 else 0.0
            sets_rows.append(dict(set=st, mid=mid, layer=info.at[mid, 'layer'], cl=info.at[mid, 'cl'], rr=rr))
            if not len(t):
                continue
            t = t.iloc[0]; o = g[g.r == (2 if t.r == 1 else 1)]
            if not len(o):
                continue
            o = o.iloc[0]
            pairs.append(dict(set=st, mid=mid, side='Dplus' if t.r == 1 else 'Dminus', rank=int(t.r), layer=info.at[mid, 'layer'],
                              cl=info.at[mid, 'cl'], weights=info.at[mid, 'weights'], o_mkey=o.mkey,
                              c_m=GJ.correct([t.mval], [o.mval])[0], c_fz=GJ.correct([t.fz], [o.fz])[0]))
        fus_in[st] = (prep_arrays(C.rename(columns={'mid': 'molecule_id_'}).assign(molecule_id=C.mid)), info)
    P = pd.DataFrame(pairs); SR = pd.DataFrame(sets_rows)
    MO = pd.read_parquet(os.path.join(os.path.realpath(os.path.join(ROOT, 'data/external/p142_pairscore')), 'sanpier_v1/casmi_spectrum_model_v1/molecules.parquet'), columns=['key', 'split'])
    sp = dict(zip(MO.key, MO.split))
    P['o_seen'] = [(sp.get(k) == 'train') or (sp.get(k) == 'validation' and w == 'final') for k, w in zip(P.o_mkey, P.weights)]
    P['fz_wrong'] = P.c_fz == 0.0
    B = {}
    for st, g in P.groupby('set'):
        dm, dp = g[g.side == 'Dminus'], g[g.side == 'Dplus']
        b = dict(n_Dminus=len(dm), n_Dplus=len(dp),
                 acc_m_Dminus=GJ.boot(dm, 'c_m'), acc_fz_Dminus=GJ.boot(dm, 'c_fz'), acc_m_Dplus=GJ.boot(dp, 'c_m'),
                 comp=GJ.boot(dm, 'c_m', 'fz_wrong'),
                 rank_band={bd: GJ.boot(dm[(dm['rank'] >= lo) & (dm['rank'] <= hi)], 'c_m') for bd, (lo, hi) in
                            {'2': (2, 2), '3-5': (3, 5), '6-25': (6, 25), '26+': (26, 10 ** 6)}.items()},
                 by_layer={ly: GJ.boot(h, 'c_m') for ly, h in dm.groupby('layer')})
        # M2: 既知 / 未知の差の CI (塊の bootstrap、同じ引きで)
        cl = dm.cl.astype(str).values; u = np.unique(cl)
        idx = np.random.default_rng(BSEED).integers(0, len(u), size=(2000, len(u)))
        pos = {c: np.where(cl == c)[0] for c in u}
        sv, cm = dm.o_seen.values, dm.c_m.values.astype(float)
        diffs = []
        for row in idx:
            ii = np.concatenate([pos[u[j]] for j in row])
            a, bb = cm[ii][sv[ii]], cm[ii][~sv[ii]]
            diffs.append(np.nanmean(a) - np.nanmean(bb))
        b['seen_minus_unseen'] = dict(pt=float(np.nanmean(cm[sv]) - np.nanmean(cm[~sv])), lo=float(np.quantile(diffs, 0.025)),
                                      hi=float(np.quantile(diffs, 0.975)), n_seen=int(sv.sum()), n_unseen=int((~sv).sum()))
        b['m_seen'] = GJ.boot(dm.assign(s=dm.o_seen), 'c_m', 's')
        b['m_unseen'] = GJ.boot(dm.assign(s=~dm.o_seen), 'c_m', 's')
        b['fz_seen'] = GJ.boot(dm.assign(s=dm.o_seen), 'c_fz', 's')
        b['fz_unseen'] = GJ.boot(dm.assign(s=~dm.o_seen), 'c_fz', 's')
        b['m_seen_fzwrong'] = GJ.boot(dm.assign(s=dm.o_seen & dm.fz_wrong), 'c_m', 's')
        b['m_unseen_fzwrong'] = GJ.boot(dm.assign(s=~dm.o_seen & dm.fz_wrong), 'c_m', 's')
        B[st] = b
    res['pairs_on_R'] = B
    # ---- B1: 融合の CI と U(0) の null
    FU = {}
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for st, (A, info) in fus_in.items():
        d, wsel = fusion_diffs(A)
        mids = list(d)
        lay = np.array([info.at[m, 'layer'] for m in mids]); cl = np.array([str(info.at[m, 'cl']) for m in mids])
        v = np.array([d[m] for m in mids])
        with ProcessPoolExecutor(nw) as ex:
            nulls = list(ex.map(_perm, [(A, BSEED + i) for i in range(NPERM)]))
        nv = np.array([[n[m] for m in mids] for n in nulls])   # NPERM × 分子
        rr = SR[SR.set == st].set_index('mid').rr.reindex(mids).values
        f = dict(w_selected=wsel, all=boot_mean(v, cl), null_mean=dict(median=float(np.median(nv.mean(1))), q975=float(np.quantile(nv.mean(1), 0.975)),
                                                                     q025=float(np.quantile(nv.mean(1), 0.025))),
                 p_null_ge=float((nv.mean(1) >= v.mean()).mean()), cap25=cap25(rr), n=len(mids))
        f['r_all'] = (f['all']['pt'] - f['null_mean']['median']) / f['cap25']
        f['by_layer'] = {}
        for ly in np.unique(lay):
            s = lay == ly
            bl = boot_mean(v[s], cl[s]); nm = float(np.median(nv[:, s].mean(1))); cp = cap25(rr[s])
            f['by_layer'][ly] = dict(diff=bl, null_median=nm, null_q975=float(np.quantile(nv[:, s].mean(1), 0.975)), cap25=cp,
                                     r_pt=(bl['pt'] - nm) / cp if cp else None, r_lo=(bl['lo'] - nm) / cp if cp else None,
                                     r_hi=(bl['hi'] - nm) / cp if cp else None, n=int(s.sum()))
        FU[st] = f
    res['fusion_on_R'] = FU
    # 期待 Δ の帯 (層ごとの r × EV1 の上限 (NPX@R の守りなし)、C1 は S_MM2、C2a・C2b は S_C2 の層)
    cE = capE['R_off']
    band = {}
    for nm_, key in (('pt', 'r_pt'), ('lo', 'r_lo'), ('hi', 'r_hi')):
        tot = 0.0
        for ly in W:
            src = FU['S_MM2']['by_layer'].get('C1') if ly == 'C1' else FU['S_C2']['by_layer'].get(ly)
            r = src[key] if src and src[key] is not None else 0.0
            tot += W[ly] * cE[ly]['cap25'] * r
        band[nm_] = tot
    res['forecast_D_EV1'] = band
    json.dump(res, open(os.path.join(EVR, 'rev1.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(dict(cap=capE['R_off']['D_EV1_cap25'], cap_d=capE['delta_up1']['D_EV1_cap25'],
                          pairs={k: (v['n_Dminus'], v['acc_m_Dminus']['pt'], v['acc_m_Dminus']['lo'], v['comp']['pt']) for k, v in B.items()},
                          fus={k: (v['all'], v['null_mean'], v['p_null_ge'], v['r_all']) for k, v in FU.items()}, band=band), default=str))


if __name__ == '__main__':
    main()
