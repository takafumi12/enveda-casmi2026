"""PROP-117 の考察用の分析 (段階 ③、判定に使わない、ledger p117-an)。

主の H′ を p117_score.py と同じ規則・同じ seed で学び直し (deterministic、在否が s1_per_mol と一致することを identity に)、
層ごとに「量 (分子の数) × 1 分子あたりの影響 (在否・正解の順位)」で得と損を分ける:
  (a) J-e180 (C2b): R0 が持ち H′ が落とした分子の数・R0 での正解の順位・H′ での順位、上位 n の中身 (旗つきの候補が占める枠)
  (b) J-alt の C2a・J-np: U_J に対する得の分子の出どころ (pool の 20 の外の pool 候補か)
  (c) 補正の行の b の損益分岐 (D3 中心 = 0・下端 = 0 になる b)
出力: experiments/evidence/p117-an/an.json (分子ごとの表は書かない = コンペデータ由来)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p117_an.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p117_score as S  # noqa: E402

EV = os.path.join(S.ROOT, 'experiments/evidence/p117-an')


def ranks(T, B, mols, sv):
    """分子ごとの正解の順位 (同点は悲観) と上位 n の候補の旗の数"""
    yv = T.y.values
    out = {}
    for m in mols:
        if m not in B:
            out[m] = np.inf; continue
        a, b = B[m]
        s = sv[a:b]; y = yv[a:b]
        if not y.any():
            out[m] = np.inf; continue
        o = np.lexsort((y, -s))
        out[m] = int(np.where(y[o])[0][0]) + 1
    return out


def topn_flags(T, B, mols, ns, sv):
    """上位 n の中の旗つきの候補の数 (pool・e2・lib・PC だけ)"""
    rows = []
    fp, fe, fl, fc = (T[c].values for c in ('f_pool', 'f_e2', 'f_lib', 'f_pconly'))
    yv = T.y.values
    for m, n in zip(mols, ns):
        if m not in B:
            continue
        a, b = B[m]
        o = np.lexsort((yv[a:b], -sv[a:b]))[:int(n)] + a
        rows.append(dict(molecule_id=m, pool=int(fp[o].sum()), e2=int(fe[o].sum()), lib=int(fl[o].sum()),
                         pconly=int(fc[o].sum()), flagged=int((fp[o] | fe[o] | fl[o]).sum())))
    return pd.DataFrame(rows)


def wmean(v, lay):
    """MH・neg の平均を WMN で (G と同じ尺度)"""
    v = np.asarray(v, float); lay = np.asarray(lay, object)
    num = 0.0; den = 0.0
    for a, w in S.WMN.items():
        mk = lay == a
        if mk.any():
            num += w * v[mk].mean(); den += w
    return num / den


def bins(r, edges=(20, 50, 79, 100, 200, 1000)):
    r = np.asarray(r, float); out = {}; lo = 0
    for e in edges:
        out[f'{lo + 1}-{e}'] = int(((r > lo) & (r <= e)).sum()); lo = e
    out[f'>{edges[-1]}'] = int((r > edges[-1]).sum())
    return out


def main():
    gate = json.load(open(os.path.join(S.ROOT, 'experiments/evidence/p117-g0/gate.json')))
    branch = bool(gate.get('g3', {}).get('branch', False))
    Q, _ = S.h_queries()
    base = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
    ntr = Q[Q.use & ~Q.valid].layer.value_counts().to_dict()
    lw, _ = S.layer_weights(ntr, base)
    X, _ = S.build_train(Q, lw)
    D = S.load_judge(['j_e180', 'j_alt', 'j_np'])
    S.jalt_layers(D['j_alt'])
    feats = S.feats_for('Hp', branch)
    preds = {k: [] for k in D}
    for sd in S.RULES['train']['lgbm']['seeds']:
        bst = S.fit(X, feats, sd)
        for k, d in D.items():
            preds[k].append(bst.predict(d['T'][feats], num_iteration=bst.best_iteration))
    res = {}
    for k, d in D.items():
        T, P, B = d['T'], d['P'], d['B']
        T['Hp'] = np.mean(preds[k], 0)
        mols = P.molecule_id.values
        P['Hp'] = S.armset(d, 'Hp'); P['R0'] = S.armset(d, 's_R0'); P['Hmix'] = S.armset(d, 's_R0', 'mix')
        P['Hp_sd'] = S.armset(d, 'Hp', 'top', 'n_sd')
        ref = pd.read_parquet(os.path.join(S.PR, f'p117/s1_per_mol_{k}.parquet')).set_index('molecule_id').loc[mols]
        ident = dict(Hp=int((ref.Hp.values != P.Hp.values).sum()), Hp_sd=int((ref.Hp_sd.values != P.Hp_sd.values).sum()),
                     R0=int((ref.R0.values != P.R0.values).sum()))
        assert ident['Hp'] == 0 and ident['R0'] == 0, (k, 'identity: 学び直しの在否が s1 と食い違う', ident)
        rH = ranks(T, B, mols, T.Hp.values); rR = ranks(T, B, mols, T.s_R0.values)
        P['rHp'] = [rH[m] for m in mols]; P['rR0'] = [rR[m] for m in mols]
        fH = topn_flags(T, B, mols, P.n.values, T.Hp.values).set_index('molecule_id')
        fR = topn_flags(T, B, mols, P.n.values, T.s_R0.values).set_index('molecule_id')
        mk = np.isin(P.lay.values, list(S.WMN))
        if k == 'j_alt':
            mk &= (P.jlay == 'C2a').values
        Pm = P[mk]
        lay = Pm.lay.values
        o = dict(identity_mismatch=ident, n=int(mk.sum()))
        # 量 × 影響: 分子の数と在否 (重み付きの割合)
        for a, c in (('Hp', 'ctrl'), ('R0', 'ctrl'), ('Hp', 'R0'), ('Hp', 'Hmix')):
            g = Pm[a].values & ~Pm[c].values; l_ = ~Pm[a].values & Pm[c].values
            o[f'{a}_vs_{c}'] = dict(gain_n=int(g.sum()), loss_n=int(l_.sum()), gain_w=wmean(g, lay), loss_w=wmean(l_, lay),
                                    net_w=wmean(g, lay) - wmean(l_, lay))
        lost = Pm.R0.values & ~Pm.Hp.values
        o['lost_vs_R0'] = dict(n=int(lost.sum()), rR0_bins=bins(Pm.rR0.values[lost]), rHp_bins=bins(Pm.rHp.values[lost]),
                               ctrl_has=int((lost & Pm.ctrl.values).sum()))
        gainU = Pm.Hp.values & ~Pm.ctrl.values
        o['gain_vs_ctrl'] = dict(n=int(gainU.sum()), rHp_bins=bins(Pm.rHp.values[gainU]), rR0_bins=bins(Pm.rR0.values[gainU]))
        lossU = ~Pm.Hp.values & Pm.ctrl.values
        o['loss_vs_ctrl'] = dict(n=int(lossU.sum()), rHp_bins=bins(Pm.rHp.values[lossU]), rR0_bins=bins(Pm.rR0.values[lossU]))
        # 正解の出どころ (旗) を得の分子で
        tf = d['M'].set_index('molecule_id').loc[Pm.molecule_id.values]
        if 'truth_flags' in tf:
            fl = pd.DataFrame([x if isinstance(x, dict) else {} for x in tf.truth_flags.values])
            for nm, mm in (('gain_vs_ctrl', gainU), ('lost_vs_R0', lost)):
                if mm.any() and len(fl):
                    o[nm]['truth_flags'] = {c: int(fl[c].values[mm].astype(bool).sum()) for c in fl.columns if fl[c].dtype != object}
        # 上位 n の中身 (旗つきの候補の枠)
        o['topn_mean'] = dict(Hp=fH.loc[Pm.molecule_id].mean().round(2).to_dict(), R0=fR.loc[Pm.molecule_id].mean().round(2).to_dict())
        o['rank_median'] = dict(Hp=float(np.median(Pm.rHp.values[np.isfinite(Pm.rHp.values)])),
                                R0=float(np.median(Pm.rR0.values[np.isfinite(Pm.rR0.values)])))
        res[k] = o
    # (c) 補正の行の b の損益分岐 (score.json の H′ の D3 中心と s から)
    sc = json.load(open(os.path.join(S.ROOT, 'experiments/evidence/p117-s1/score.json')))
    nb = sc['D3']['Hp']['nB']; fC2r = (1 - 0.2 - 0.2) * 0.5
    res['b_breakeven'] = dict(D3_pt=nb['pt'], s=nb['s'], weight_on_G_C2a=fC2r,
                              b_for_pt0=nb['pt'] / fC2r, b_for_lo0=(nb['pt'] - 1.96 * nb['s']) / fC2r,
                              b_for_noninf=(nb['pt'] + 1.96 * nb['s'] + 0.02) / fC2r,
                              b_used=gate['g6'].get('b_used'), b_mm2a=gate['g6']['b']['mm2a']['mhneg']['pt'])
    S.jdump(res, os.path.join(EV, 'an.json'))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
