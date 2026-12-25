"""PROP-142 考察レビュー 1 巡目の反映 (B1・B2・M1・M2・M3、.venv・CPU、保存物の再集計だけ)。gate 0 の判定 (g0.json) と
rev1.json の値は替えない (記述の読み直し)。土台・対・融合の作り方は gate0_rev1.py と同じ (同じ関数を import)。
  B1: D− で fz が当てる対 / 外す対に分けた M の正答率 (P(M 正 | fz 正) と P(M 正 | fz 誤))
  B2: 融合で上がった・下がった分子の数と 1 分子あたりの差 (lane × 層)
  M1: lane × 層の融合の差 (塊の bootstrap)・U(0) の null の中央・上限・取り返し率 r、EV1 の lane だけで置き直した期待 D_EV1
  M2 (d): 融合の相方を fz に替えた対照 (同じ w の格子・同じ半分の割り)
  M3: 期待 D_EV1 の帯 (rev1 は層の端を同時に取った帯) を層を独立とみた正規近似で読み直し、真の効き目 ≥ tie の線の確率
出力: experiments/evidence/p142-g0/review1.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p142/review1.py
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from math import erf, sqrt

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate0_rev1 as R  # noqa: E402
import gate0_judge as GJ  # noqa: E402

TIE = 0.0022


def build(st, M, S):
    """gate0_rev1.main の B3 の塊と同じ作り (組 st の全候補に NPX@R の点・M・fz)"""
    Ms = M[M.set == st]
    rows = []
    for ln in sorted(Ms.lane.unique()):
        F = pd.read_parquet(os.path.join(R.PR, 'p136/feat_r', f'{ln}.parquet'),
                            columns=['molecule_id', 'smiles', 'key', 'mkey', 'y', 'A_a_rank', 'fz'])
        sc = R.cross_scores(ln)
        assert len(sc) == len(F), (ln, len(sc), len(F))
        F = F.assign(molecule_id=F.molecule_id.astype(str), dscore=sc, lane=ln)
        rows.append(F[F.molecule_id.isin(set(Ms[Ms.lane == ln].molecule_id))])
    C = pd.concat(rows, ignore_index=True)
    C['k'] = C.mkey.fillna('#' + C.key)
    C = C.merge(S, on=['lane', 'molecule_id', 'smiles'], how='left', validate='many_to_one')
    p = C.dscore.clip(1e-6, 1 - 1e-6); C['dl'] = np.log(p / (1 - p))
    C['mid'] = C.lane + '|' + C.molecule_id
    info = Ms.assign(mid=Ms.lane + '|' + Ms.molecule_id).set_index('mid')
    D = C.sort_values(['mid', 'dscore', 'A_a_rank'], ascending=[True, False, True], kind='stable').drop_duplicates(['mid', 'k'])
    D['r'] = D.groupby('mid').cumcount() + 1
    pairs, rr = [], {}
    for mid, g in D.groupby('mid', sort=False):
        t = g[g.y]
        rr[mid] = 1 / t.r.iloc[0] if len(t) and t.r.iloc[0] <= 25 else 0.0
        if not len(t):
            continue
        t = t.iloc[0]; o = g[g.r == (2 if t.r == 1 else 1)]
        if not len(o):
            continue
        o = o.iloc[0]
        pairs.append(dict(mid=mid, side='Dplus' if t.r == 1 else 'Dminus', layer=info.at[mid, 'layer'], cl=info.at[mid, 'cl'],
                          c_m=GJ.correct([t.mval], [o.mval])[0], c_fz=GJ.correct([t.fz], [o.fz])[0]))
    Cm = C.assign(molecule_id=C.mid)
    return Cm, info, pd.DataFrame(pairs), rr


def cell(v, cl, nv, rr):
    bl = R.boot_mean(v, cl); nm = float(np.median(nv.mean(1))) if nv is not None else None
    cp = R.cap25(rr)
    out = dict(diff=bl, cap25=cp, n_up=int((v > 0).sum()), n_down=int((v < 0).sum()),
               mean_up=float(v[v > 0].mean()) if (v > 0).any() else None, mean_down=float(v[v < 0].mean()) if (v < 0).any() else None)
    if nm is not None:
        out.update(null_median=nm, r_pt=(bl['pt'] - nm) / cp if cp else None, r_lo=(bl['lo'] - nm) / cp if cp else None,
                   r_hi=(bl['hi'] - nm) / cp if cp else None)
    return out


def phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def main():
    assert len(R.ARMS) == 10, R.ARMS
    M = pd.read_parquet(os.path.join(R.OUT, 'mols.parquet'))
    S = pd.read_parquet(os.path.join(R.OUT, 'mscore.parquet'))
    S = S[S.model == 'ahmed'].assign(mval=lambda d: d.ctr + d.fph)[['lane', 'molecule_id', 'smiles', 'mval']]
    rev1 = json.load(open(os.path.join(R.EVR, 'rev1.json')))
    res = dict(prop='PROP-142', stage='review1', base='NPX@R (gate0_rev1 と同じ)', note='考察レビュー 1 巡目の反映、記述')
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for st in ('S_C2', 'S_MM2'):
        C, info, P, rr = build(st, M, S)
        dm = P[P.side == 'Dminus']
        # rev1 と同じ対を作れたか (配線の対照)
        assert len(dm) == rev1['pairs_on_R'][st]['n_Dminus'], (st, len(dm))
        assert abs(dm.c_m.mean() - rev1['pairs_on_R'][st]['acc_m_Dminus']['pt']) < 1e-9
        b = dict(m_given_fz_right=GJ.boot(dm.assign(s=dm.c_fz == 1.0), 'c_m', 's'),
                 m_given_fz_wrong=GJ.boot(dm.assign(s=dm.c_fz == 0.0), 'c_m', 's'),
                 n_fz_tie=int((dm.c_fz == 0.5).sum()), n_Dminus=len(dm), n_Dplus=int((P.side == 'Dplus').sum()),
                 m_wrong_Dplus=float(1 - P[P.side == 'Dplus'].c_m.mean()))
        A = R.prep_arrays(C)
        d, wsel = R.fusion_diffs(A)
        assert wsel == {int(k): v for k, v in rev1['fusion_on_R'][st]['w_selected'].items()}, (wsel, rev1['fusion_on_R'][st]['w_selected'])
        with ProcessPoolExecutor(nw) as ex:
            nulls = list(ex.map(R._perm, [(A, R.BSEED + i) for i in range(R.NPERM)]))
        mids = list(d)
        v = np.array([d[m] for m in mids]); nv = np.array([[n[m] for m in mids] for n in nulls])
        assert abs(v.mean() - rev1['fusion_on_R'][st]['all']['pt']) < 1e-9
        lay = np.array([info.at[m, 'layer'] for m in mids]); cl = np.array([str(info.at[m, 'cl']) for m in mids])
        lane = np.array([m.split('|')[0] for m in mids]); lane = np.where(np.char.startswith(lane.astype(str), 'e180'), 'e180', lane)
        rrv = np.array([rr[m] for m in mids])
        cells = {}
        for ln in np.unique(lane):
            for ly in np.unique(lay[lane == ln]):
                s = (lane == ln) & (lay == ly)
                cells[f'{ln}.{ly}'] = cell(v[s], cl[s], nv[:, s], rrv[s])
        for ly in np.unique(lay):
            s = lay == ly
            cells[f'all.{ly}'] = cell(v[s], cl[s], nv[:, s], rrv[s])
        # fz の対照 (同じ融合で相方を fz に)
        Af = R.prep_arrays(C.assign(mval=C.fz))
        df_, wsf = R.fusion_diffs(Af)
        vf = np.array([df_[m] for m in mids])
        fz = dict(w_selected=wsf, all=R.boot_mean(vf, cl), n_up=int((vf > 0).sum()), n_down=int((vf < 0).sum()),
                  by_layer={ly: R.boot_mean(vf[lay == ly], cl[lay == ly]) for ly in np.unique(lay)})
        res[st] = dict(pairs=b, fusion_M=dict(w_selected=wsel, n_up=int((v > 0).sum()), n_down=int((v < 0).sum()), cells=cells),
                       fusion_fz=fz)
    # M1: EV1 の lane だけで置き直した期待 D_EV1 (C1 は S_MM2 のまま)
    capE = rev1['cap_ev1']['R_off']
    src = {'C1': res['S_MM2']['fusion_M']['cells']['all.C1'], 'C2a': res['S_C2']['fusion_M']['cells']['ev1.C2a'],
           'C2b': res['S_C2']['fusion_M']['cells']['ev1.C2b']}
    res['forecast_D_EV1_ev1only'] = {k: sum(R.W[ly] * capE[ly]['cap25'] * src[ly][k] for ly in R.W) for k in ('r_pt', 'r_lo', 'r_hi')}
    # 層で使い分けた上限 (EV1.C2b の r だけ取る、C1・C2a は 0)
    res['upper_C2b_only_ev1'] = R.W['C2b'] * capE['C2b']['cap25'] * src['C2b']['r_pt']
    # M3: rev1 の帯を層を独立とみた正規近似で
    se2, pt = 0.0, 0.0
    for ly in R.W:
        c = rev1['fusion_on_R']['S_MM2' if ly == 'C1' else 'S_C2']['by_layer'][ly]
        k = R.W[ly] * capE[ly]['cap25']
        pt += k * c['r_pt']; se2 += (k * (c['r_hi'] - c['r_lo']) / (2 * 1.96)) ** 2
    se = sqrt(se2)
    hw_joint = (rev1['forecast_D_EV1']['hi'] - rev1['forecast_D_EV1']['lo']) / 2
    res['false_close'] = dict(pt=pt, se_indep=se, band_indep=[pt - 1.96 * se, pt + 1.96 * se],
                              p_ge_tie_indep=1 - phi((TIE - pt) / se), p_ge_0008_indep=1 - phi((0.008 - pt) / se),
                              se_joint=hw_joint / 1.96, p_ge_tie_joint=1 - phi((TIE - pt) / (hw_joint / 1.96)),
                              p_ge_0008_joint=1 - phi((0.008 - pt) / (hw_joint / 1.96)))
    json.dump(res, open(os.path.join(R.EVR, 'review1.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(dict(pairs={k: (res[k]['pairs']['m_given_fz_right']['pt'], res[k]['pairs']['m_given_fz_wrong']['pt']) for k in ('S_C2', 'S_MM2')},
                          cells={k: (c['diff']['pt'], c['diff']['lo'], c['diff']['hi'], c.get('r_pt'), c['n_up'], c['n_down'])
                                 for st in ('S_C2', 'S_MM2') for k, c in res[st]['fusion_M']['cells'].items()},
                          fz={st: (res[st]['fusion_fz']['w_selected'], res[st]['fusion_fz']['all']['pt']) for st in ('S_C2', 'S_MM2')},
                          ev1only=res['forecast_D_EV1_ev1only'], upper=res['upper_C2b_only_ev1'], fc=res['false_close']), default=str))


if __name__ == '__main__':
    main()
