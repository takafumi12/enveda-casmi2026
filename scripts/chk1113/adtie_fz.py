"""c1112-ADTIE の fz の揺れ (ledger c1112-adtie-count の後段)。読みの線は experiments/evidence/c1112-adtie-count/rule.json に固定済み。

EV1 の付加イオンが実効で同点 (tie_eff) の問いだけの jobs を作り、R_m の engine 1 の窓 (scripts/p136/hinj_m.py --stage run --mode window の器を
JOBS・OUT だけ束縛し直して呼ぶ) を PYTHONHASHSEED ごとに回す。比べは --stage cmp。
  --stage jobs            (.venv)      : data/processed/chk1113/adtie/jobs/ev1.pkl (p136 の jobs の部分集合、meta・up1・full はそのまま)
  --stage run --hseed S   (.venv_fwd、GPU、PYTHONHASHSEED=S を外で渡す) : data/processed/chk1113/adtie/hfeat/ev1_up1_e1w_h<S>/c0of1.pkl
  --stage cmp --hseeds 0,a,b (.venv)   : seed 0 と他の seed の fz の列を候補の key でそろえて比べる → evidence fz.json
usage (chain): scripts/chk1113/adtie_fz_chain.sh
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
AD = os.path.join(PR, 'chk1113/adtie')
EV = os.path.join(ROOT, 'experiments/evidence/c1112-adtie-count')


def stage_jobs():
    import pandas as pd
    D = pd.read_pickle(os.path.join(AD, 'groups.pkl'))
    qs = set(D.q[(D.panel == 'EV1') & D.tie_eff].astype(str))
    J = pickle.load(open(os.path.join(PR, 'p136/hfeat_m/jobs/ev1.pkl'), 'rb'))
    jobs = [jb for jb in J['jobs'] if str(jb['q']) in qs]
    assert len(jobs) == len(qs) > 0, (len(jobs), len(qs))
    J2 = dict(J, jobs=jobs, meta=dict(J['meta'], n=len(jobs), subset='chk1113 adtie: EV1 の tie_eff の問い'))
    os.makedirs(os.path.join(AD, 'jobs'), exist_ok=True)
    p = os.path.join(AD, 'jobs', 'ev1.pkl')
    assert not os.path.exists(p), p
    pickle.dump(J2, open(p, 'wb'), protocol=5)
    # seed の選び: seed 0 と選びが違う tie_eff の群が多い seed を 2 つ
    E = D[(D.panel == 'EV1') & D.tie_eff]
    ne = {sd: int((E[f'h{sd}'] != E.h0).sum()) for sd in range(1, 10)}
    pick = sorted(ne, key=lambda s: (-ne[s], s))[:2]
    json.dump(dict(n_jobs=len(jobs), ne_vs_h0=ne, pick=pick), open(os.path.join(AD, 'jobs', 'pick.json'), 'w'))
    print('jobs', len(jobs), 'seed の選び', pick, ne)


def stage_run(hs):
    assert os.environ.get('PYTHONHASHSEED') == str(hs), ('PYTHONHASHSEED を外で渡す', os.environ.get('PYTHONHASHSEED'), hs)
    sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
    import hinj_m as HM
    HM.JOBS = os.path.join(AD, 'jobs')
    HM.OUT = os.path.join(AD, 'hfeat')
    os.makedirs(HM.OUT, exist_ok=True)
    a = argparse.Namespace(stage='run', set='ev1', chunk='0/1', bank='a', limit=0, tag=f'h{hs}', ident='', mode='window')
    HM.stage_run(a)


def stage_cmp(hss):
    import numpy as np, pandas as pd
    pj = os.path.join(EV, 'fz.json')
    assert not os.path.exists(pj), pj
    R = {h: pickle.load(open(os.path.join(AD, 'hfeat', f'ev1_up1_e1w_h{h}', 'c0of1.pkl'), 'rb')) for h in hss}
    cols = R[hss[0]]['meta']['cols']
    assert all(R[h]['meta']['cols'] == cols for h in hss)
    fz = cols.index('fz')
    D = pd.read_pickle(os.path.join(AD, 'groups.pkl'))
    E = D[(D.panel == 'EV1') & D.tie_eff].copy(); E['q'] = E.q.astype(str)
    M = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
    src = dict(zip(M.molecule_id, M.source)); lay = dict(zip(M.molecule_id, M.layer))
    h0 = hss[0]
    out = dict(id='c1112-adtie-count', stage='fz の揺れ (EV1 の tie_eff の問い)', hash_seeds=hss, col='fz (engine 1 の FEATURES の fz)',
               n_q=len(R[h0]['rec']), pairs={})
    for h in hss[1:]:
        per = []
        for q, r0 in R[h0]['rec'].items():
            r1 = R[h]['rec'].get(q)
            if r1 is None:
                continue
            # 候補を (key, pid の pool か生成か) でそろえる。生成の候補は seed で集合が変わりうる
            k0 = {(k, p >= 0): i for i, (k, p) in enumerate(zip(r0['key'], r0['pid']))}
            k1 = {(k, p >= 0): i for i, (k, p) in enumerate(zip(r1['key'], r1['pid']))}
            com = sorted(set(k0) & set(k1))
            a0 = r0['M'][[k0[c] for c in com], fz].astype(float); a1 = r1['M'][[k1[c] for c in com], fz].astype(float)
            d = np.abs(a0 - a1)
            g = E[E.q == q]
            chose_diff = bool((g[f'h{h}'] != g[f'h{h0}']).any())
            top0 = com[int(np.argmax(a0))] if len(com) else None; top1 = com[int(np.argmax(a1))] if len(com) else None
            per.append(dict(q=q, chose_diff=chose_diff, n_com=len(com), n0=len(k0), n1=len(k1), maxd=float(d.max()) if len(d) else 0.0,
                            frac_changed=float((d > 1e-5 * np.maximum(1, np.abs(a0))).mean()) if len(d) else 0.0,
                            top_changed=top0 != top1, sd_fz=float(a0.std()) if len(a0) else 0.0,
                            source=src.get(q), layer=lay.get(q)))
        P = pd.DataFrame(per)
        assert len(P) > 0

        def sm(x):
            return dict(n=int(len(x)), fz_changed=float((x.maxd > 1e-5).mean()) if len(x) else None,
                        maxd_median=float(x.maxd.median()) if len(x) else None, maxd_over_sd_median=float((x.maxd / x.sd_fz.replace(0, np.nan)).median()) if len(x) else None,
                        frac_rows_changed_mean=float(x.frac_changed.mean()) if len(x) else None,
                        top_changed=float(x.top_changed.mean()) if len(x) else None)
        out['pairs'][f'h{h0}_vs_h{h}'] = dict(chose_diff=sm(P[P.chose_diff]), chose_same=sm(P[~P.chose_diff]),
                                             chose_diff_by_source={s: sm(g) for s, g in P[P.chose_diff].groupby('source')},
                                             chose_diff_by_layer={s: sm(g) for s, g in P[P.chose_diff].groupby('layer')})
        print(h, json.dumps(out['pairs'][f'h{h0}_vs_h{h}']['chose_diff'], ensure_ascii=False), 'same', json.dumps(out['pairs'][f'h{h0}_vs_h{h}']['chose_same']))
    out['meta'] = {h: {k: v for k, v in R[h]['meta'].items() if k not in ('cols',)} for h in hss}
    json.dump(out, open(pj, 'w'), indent=1, ensure_ascii=False, default=str)
    print('書いた', pj)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['jobs', 'run', 'cmp'])
    ap.add_argument('--hseed', type=int)
    ap.add_argument('--hseeds')
    a = ap.parse_args()
    if a.stage == 'jobs':
        stage_jobs()
    elif a.stage == 'run':
        stage_run(a.hseed)
    else:
        stage_cmp([int(x) for x in a.hseeds.split(',')])
