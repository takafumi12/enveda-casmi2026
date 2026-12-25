"""PROP-136 の後の info (§8 の 2、ledger p136-post-c2a): C の学習の側 (H の OOF) の C2a でも NPX@R が 137 の NPX に負けるか。

読みの規則は値の前に experiments/evidence/p136-post-c2a/rule.json に固定した。
  主 = 守りなし (θ = 0) の問いごとの RR (8 seed 平均) の R − O を割り 5 × 半分 2 の 10 本で平均し、層ごとに平均。
  記述 = 守りつき (腕ごとの規則の θ、相手は R → R_m の窓・O → p134 の窓)・H と EV1 の engine 1 の 1 位の正答率。
器は scripts/p136/fit_xr.py (P136XR_VAR=R で import すると fit_x の P133 が fit_xr/R/p133 に向く。H の行と y_mk は O と同じ)。
usage: PYTHONHASHSEED=0 PYTHONPATH=src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p136post/c2a_oof.py
"""
import json, os, pickle, sys, time

os.environ['P136XR_VAR'] = 'R'
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import fit_xr as XR  # noqa: E402

FX, GD, S2 = XR.FX, XR.GD, XR.S2
MAIN = XR.MAIN
ARMS_O = os.path.join(MAIN, 'processed/p137/fit/arms')
ARMS_R = os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')
EVD = os.path.join(ROOT, 'experiments/evidence/p136-post-c2a')
PJ = os.path.join(EVD, 'c2a_oof.json')
LAY = ('C1', 'C2a', 'C2b')
W = GD.W
SPL = list(XR.SPL)
NB, BSEED = 2000, 20261112
T0 = time.time()


def log(*a):
    print(f'[p136post c2a {time.time()-T0:.0f}s]', *a, flush=True)


def per_query(arms_dir, nm, partner):
    """1 本の C の H の OOF → 問いごとの RR (守りなし・規則の θ、8 seed 平均)・発火率"""
    S2.set_partner(partner)
    X, inT = FX.h_x_y()
    assert (X.index.values == np.arange(len(X))).all()
    path = os.path.join(arms_dir, nm, 'oof.pkl')
    o = pickle.load(open(path, 'rb'))
    ix = {(q, k): i for i, (q, k) in enumerate(zip(X.qid, X.key)) if inT[i]}
    pos_ = np.array([ix[(q, k)] for q, k in zip(o['qid'], o['key'])])
    assert len(set(pos_)) == len(pos_) == len(o['qid'])
    rows = np.zeros(len(X), bool); rows[pos_] = True
    th = FX.theta_of(path)
    F = X[rows]
    ids = F.qid.values
    rr_off, rr_on, fire = [], [], []
    for sd, (p_, r_) in o['oof'].items():
        pp = np.full(len(X), np.nan); rw = np.full(len(X), np.nan)
        pp[pos_] = p_; rw[pos_] = r_
        assert np.isfinite(pp[F.index]).all()
        mids, pos, fi = GD.guard_pos_ids(ids, F, pp[F.index], rw[F.index], [0.0, th['theta_value']])
        rr_off.append(GD.FT.rr(pos[0])); rr_on.append(GD.FT.rr(pos[1])); fire.append(fi[1])
        assert not fi[0].any()
    q = F.drop_duplicates('qid').set_index('qid')
    df = pd.DataFrame(dict(qid=mids, layer=q.layer.reindex(mids).values, lane=q.lane.reindex(mids).values,
                           molecule_id=q.molecule_id.reindex(mids).values,
                           rr_off=np.mean(rr_off, 0), rr_on=np.mean(rr_on, 0), fire=np.mean(fire, 0)))
    assert df.rr_off.sum() > 0 and df.layer.isin(LAY).all()
    return df, dict(theta_sel=th['theta_sel'], theta_value=th['theta_value'], n_seeds=len(o['oof']))


def e1_top1_rate(partner):
    """H の層ごとの engine 1 の 1 位の正答率 (相手の窓ごと、記述)"""
    S2.set_partner(partner)
    X, inT = FX.h_x_y()
    q = X.drop_duplicates('qid').set_index('qid')
    ok = X[(X.e1_rank == 1).values & X.y.astype(bool).values].qid.unique()
    q = q.assign(ok=q.index.isin(ok))
    return {ly: dict(n=int((q.layer == ly).sum()), top1=round(float(q.ok[q.layer == ly].mean()), 4)) for ly in LAY}


def boot_se(d, lay, rng):
    out = {}
    for ly in LAY:
        v = d[lay == ly]
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]
        out[ly] = float(np.std(bs, ddof=1))
    # D_H は層ごとの独立な bootstrap の重み付き和
    out['D_H'] = float(np.sqrt(sum((W[ly] * out[ly]) ** 2 for ly in LAY)))
    return out


def summarize(DO, DR, var, tau):
    key = f'rr_{var}'
    base = DO[SPL[0], 0][['qid', 'layer']].reset_index(drop=True)
    diffs, by_split = [], {}
    for r in SPL:
        ds = []
        for h in (0, 1):
            a, b = DR[r, h], DO[r, h]
            assert (a.qid.values == base.qid.values).all() and (b.qid.values == base.qid.values).all()
            ds.append(a[key].values - b[key].values)
        by_split[r] = np.mean(ds, 0)
        diffs += ds
    d = np.mean(diffs, 0)
    lay = base.layer.values
    se = boot_se(d, lay, np.random.default_rng(BSEED))
    res = {}
    for ly in LAY + ('D_H',):
        if ly == 'D_H':
            pt = float(sum(W[c] * d[lay == c].mean() for c in LAY))
            sp = [float(sum(W[c] * by_split[r][lay == c].mean() for c in LAY)) for r in SPL]
            t = tau.get('D_H', 0.0)
        else:
            pt = float(d[lay == ly].mean())
            sp = [float(by_split[r][lay == ly].mean()) for r in SPL]
            t = tau.get(ly, 0.0)
        sds = float(np.std(sp, ddof=1))
        s = float(np.sqrt(se[ly] ** 2 + t ** 2 + sds ** 2 / len(SPL)))
        res[ly] = dict(pt=round(pt, 5), se=round(se[ly], 6), tau=t, sd_split=round(sds, 6), s=round(s, 6),
                       lo=round(pt - 1.96 * s, 5), hi=round(pt + 1.96 * s, 5),
                       n=int((lay == ly).sum()) if ly != 'D_H' else int(len(lay)),
                       by_split=dict(zip(SPL, [round(x, 5) for x in sp])))
        if ly != 'D_H':
            res[ly]['O_mean'] = round(float(np.mean([DO[r, h][key].values[lay == ly].mean() for r in SPL for h in (0, 1)])), 5)
            res[ly]['R_mean'] = round(float(np.mean([DR[r, h][key].values[lay == ly].mean() for r in SPL for h in (0, 1)])), 5)
    return res


def main():
    assert not os.path.exists(PJ), f'{PJ} は書き済み (上書きしない)'
    rule = json.load(open(os.path.join(EVD, 'rule.json')))
    KG = json.load(open(os.path.join(ROOT, 'experiments/evidence/p137-s0/kagg.json')))
    tau = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in LAY}
    tau['D_H'] = float(np.sqrt(sum((W[c] * tau[c]) ** 2 for c in LAY)))
    DO, DR, TH = {}, {}, {}
    for r in SPL:
        for h in (0, 1):
            nm = f'NPX_{r}_h{h}'
            DO[r, h], TH[nm, 'O'] = per_query(ARMS_O, nm, XR.E1W_O)
            DR[r, h], TH[nm, 'R'] = per_query(ARMS_R, nm, XR.E1W_R)
            log(nm, 'O θ', TH[nm, 'O']['theta_sel'], 'R θ', TH[nm, 'R']['theta_sel'])
    # 137 の s3_4 の θ と同じ選びかを確かめる (器の配線)
    s34 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))['theta']
    for nm in s34:
        assert s34[nm]['base']['sel'] == TH[nm, 'O']['theta_sel'] and s34[nm]['R']['sel'] == TH[nm, 'R']['theta_sel'], nm
    off = summarize(DO, DR, 'off', tau)
    on = summarize(DO, DR, 'on', tau)
    c = off['C2a']
    if c['hi'] < 0:
        verdict = 'R_loses_train_side'
    elif c['lo'] > 0:
        verdict = 'R_wins_train_side'
    else:
        verdict = 'tie'
    rep = dict(prop='PROP-136', id='p136-post-c2a', rule=rule['reading'][verdict], verdict_key=verdict,
               arms=dict(O=os.path.relpath(ARMS_O, MAIN), R=os.path.relpath(ARMS_R, MAIN)),
               n_h_queries=int(len(DO[SPL[0], 0])), tau_src='p137-s0/kagg.json tau.on (EV1 から借りた上側)',
               main_off=off, guard_on=on,
               theta={f'{nm}|{v}': dict(sel=t['theta_sel'], value=round(t['theta_value'], 4)) for (nm, v), t in TH.items()},
               e1_top1_H=dict(O=e1_top1_rate(XR.E1W_O), R_m=e1_top1_rate(XR.E1W_R)),
               ev1_ref=dict(off_C2a=json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))['off']['C2a'],
                            on_C2a=json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4.json')))['main']['C2a'],
                            e1_top1_C2a_ev1=dict(O=0.543, R_m=0.521, src='p136-s3-e1alone')),
               secs=round(time.time() - T0, 1))
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=float)
    log('verdict', verdict, 'off C2a', c, 'on C2a', on['C2a'])


if __name__ == '__main__':
    main()
