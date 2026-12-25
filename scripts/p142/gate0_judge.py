"""PROP-142 gate 0 の判定 (gate0.py --stage judge から呼ぶ、.venv)。規則は experiments/evidence/p142-g0/rule.json (値の前に固定、PROP §3)。

決定の対: D− = δ の 1 位が正解でない分子の (正解, δ の 1 位)、D+ = δ の 1 位が正解の分子の (正解, δ の 2 位)。
点 X の正答 = X(正解) > X(相手)、同点は 0.5、どちらかが欠けた対は数えない (点ごとに n を記録)。
CI は塊の bootstrap 2,000 回 (塊 = EV1 は roles_v1 の cluster、守りは p119 の cl)、95% の両端。
"""
import hashlib, json, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
OUT = os.path.join(PR, 'p142/g0')
EVR = os.path.join(ROOT, 'experiments/evidence/p142-g0')
NB, BSEED = 2000, 20261113
W_GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def correct(t, o):
    t = np.asarray(t, float); o = np.asarray(o, float)
    ok = np.isfinite(t) & np.isfinite(o)
    v = np.where(t > o, 1.0, np.where(t == o, 0.5, 0.0))
    return np.where(ok, v, np.nan)


def boot(df, col, cond=None):
    """塊の bootstrap の平均と 95% CI。cond は行の絞り (bool の列名)"""
    d = df[[col, 'cl'] + ([cond] if cond else [])].copy()
    if cond:
        d = d[d[cond]]
    d = d[d[col].notna()]
    n = len(d)
    if n == 0:
        return dict(n=0, pt=None, lo=None, hi=None)
    g = d.groupby('cl')[col].agg(['sum', 'count'])
    s, c = g['sum'].values, g['count'].values
    rng = np.random.default_rng(BSEED)
    idx = rng.integers(0, len(g), size=(NB, len(g)))
    est = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return dict(n=int(n), n_cl=int(len(g)), pt=float(s.sum() / c.sum()), lo=float(np.quantile(est, 0.025)), hi=float(np.quantile(est, 0.975)))


def half(m):
    return int(hashlib.sha256(('p142-g0#' + m).encode()).hexdigest()[0], 16) % 2


def fusion(C, mcol, rng=None):
    """記述: δ の logit + w × 模型の点の分子内の z で並べ直す。半分で w を選び (格子に 0 を含む) 残り半分で読む、入れ替えて平均"""
    C = C.copy()
    p = C.dscore.clip(1e-6, 1 - 1e-6)
    C['dl'] = np.log(p / (1 - p))
    x = C[mcol].astype(float)
    if rng is not None:   # U(0): 分子の中で模型の点を並べ替える (無作為の点)
        x = C.groupby('molecule_id')[mcol].transform(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
    g = x.groupby(C.molecule_id)
    C['mz'] = ((x - g.transform('mean')) / g.transform('std').replace(0, np.nan)).fillna(0.0)
    C.loc[x.isna(), 'mz'] = -3.0

    def mrr(w, mids):
        D = C[C.molecule_id.isin(mids)].assign(s=lambda d: d.dl + w * d.mz)
        D = D.sort_values(['molecule_id', 's', 'A_a_rank'], ascending=[True, False, True], kind='stable')
        D = D.drop_duplicates(['molecule_id', 'k'], keep='first')
        D['pos'] = D.groupby('molecule_id').cumcount() + 1
        r = D[D.y & (D.pos <= 25)].groupby('molecule_id').pos.min()
        return float((1.0 / r).reindex(list(mids)).fillna(0).mean())
    mids = C.molecule_id.unique()
    hv = np.array([half(m) for m in mids])
    out = {}
    for h in (0, 1):
        sel, rd = mids[hv == h], mids[hv != h]
        gain = {w: mrr(w, sel) - mrr(0.0, sel) for w in W_GRID}
        wb = max(W_GRID, key=lambda w: (gain[w], -w))
        out[f'choose_{h}'] = dict(w=wb, gain_choose=gain[wb], read=mrr(wb, rd) - mrr(0.0, rd), n_read=int(len(rd)))
    out['delta_mrr_read_mean'] = float(np.mean([out['choose_0']['read'], out['choose_1']['read']]))
    return out


def main():
    R = json.load(open(os.path.join(EVR, 'rule.json')))
    P = pd.read_parquet(os.path.join(OUT, 'pairs.parquet'))
    S = pd.read_parquet(os.path.join(OUT, 'mscore.parquet'))
    S['m'] = S.ctr + S.fph
    piv = S.pivot_table(index=['lane', 'molecule_id', 'smiles'], columns='model', values=['m', 'ctr', 'fph'])
    piv.columns = [f'{a}_{b}' for a, b in piv.columns]
    piv = piv.reset_index()
    for side in ('t', 'o'):
        P = P.merge(piv.rename(columns={'smiles': f'{side}_smiles', **{c: f'{side}_{c}' for c in piv.columns if c not in ('lane', 'molecule_id', 'smiles')}}),
                    on=['lane', 'molecule_id', f'{side}_smiles'], how='left', validate='many_to_one')
    pts = ['m_ahmed', 'ctr_ahmed', 'fph_ahmed', 'm_sanpier', 'fz', 'gl', 'ice', 'frag', 'd']
    for x in pts:
        P[f'c_{x}'] = correct(P[f't_{x}'], P[f'o_{x}'])
    P['fz_wrong'] = P.c_fz == 0.0
    P['m_wrong'] = P.c_m_ahmed == 0.0
    P['o_seen'] = P.o_in_model.eq('train') | (P.o_in_model.eq('validation') & P.weights.eq('final'))
    P['o_unseen'] = ~P.o_seen
    res = {}
    for st, g in P.groupby('set'):
        if st == 'none':
            continue
        r = {}
        for side in ('Dminus', 'Dplus'):
            h = g[g.side == side]
            r[side] = {x: boot(h, f'c_{x}') for x in pts}
            if side == 'Dminus':
                r[side]['comp_m_given_fz_wrong'] = boot(h, 'c_m_ahmed', 'fz_wrong')
                h2 = h.assign(c_fz_on_mw=h.c_fz)
                r[side]['comp_fz_given_m_wrong'] = boot(h2, 'c_fz_on_mw', 'm_wrong')
                r[side]['m_by_lane'] = {ln: boot(hh, 'c_m_ahmed') for ln, hh in h.groupby('lane')}
                r[side]['m_by_layer'] = {ly: boot(hh, 'c_m_ahmed') for ly, hh in h.groupby('layer')}
                r[side]['m_o_seen'] = boot(h, 'c_m_ahmed', 'o_seen')
                r[side]['m_o_unseen'] = boot(h, 'c_m_ahmed', 'o_unseen')
                r[side]['crosstab_fz_m'] = pd.crosstab(h.c_fz, h.c_m_ahmed).to_dict()
        res[st] = r
    # gate (S_C2、主の重み = ahmed)
    g = res['S_C2']; L = R['lines']
    a, c, ap = g['Dminus']['m_ahmed'], g['Dminus']['comp_m_given_fz_wrong'], g['Dplus']['m_ahmed']
    checks = {'G0-1': a['lo'] > L['G0-1_acc_Dminus_lo'], 'G0-2': c['pt'] >= L['G0-2_comp_pt'], 'G0-3': ap['pt'] >= L['G0-3_acc_Dplus_pt']}
    verdict = 'pass' if all(checks.values()) else 'fail'
    # 記述: 後段の融合 (半分で選び半分で読む) と U(0)
    fus = {}
    for st in ('S_C2', 'S_MM2'):
        M = pd.read_parquet(os.path.join(OUT, 'mols.parquet'))
        mids = set(M[(M.set == st)].molecule_id)
        C = []
        for ln in sorted(P[P.set == st].lane.unique()):
            F = pd.read_parquet(os.path.join(PR, 'p134/feat', f'{ln}.parquet'), columns=list(dict.fromkeys(['molecule_id', 'smiles', 'mkey', 'key', 'y', 'A_a_rank'] + R['delta_feats'])))
            F['molecule_id'] = F.molecule_id.astype(str)
            F = F[F.molecule_id.isin(mids)]
            C.append(F.assign(lane=ln))
        C = pd.concat(C, ignore_index=True)
        import lightgbm as lgb
        bs = [lgb.Booster(model_file=os.path.join(PR, 'p134/fit/models', f'delta_up1_s{s}.txt')) for s in R['delta_seeds']]
        C['dscore'] = np.mean([b.predict(C[R['delta_feats']]) for b in bs], axis=0)
        C['k'] = C.mkey.fillna('#' + C.key)
        C = C.merge(piv[['lane', 'molecule_id', 'smiles', 'm_ahmed']], on=['lane', 'molecule_id', 'smiles'], how='left')
        C['molecule_id'] = C.lane + '|' + C.molecule_id
        fus[st] = dict(model=fusion(C, 'm_ahmed'), U0=fusion(C, 'm_ahmed', rng=np.random.default_rng(BSEED)))
    out = dict(prop='PROP-142', stage='gate0', rule=R, verdict=verdict, checks=checks,
               gate_values={'G0-1': a, 'G0-2': c, 'G0-3': ap}, sets=res, fusion_desc=fus)
    json.dump(out, open(os.path.join(EVR, 'g0.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(dict(verdict=verdict, checks=checks, G01=a, G02=c, G03=ap,
                          fz=g['Dminus']['fz'], fusion={k: (v['model']['delta_mrr_read_mean'], v['U0']['delta_mrr_read_mean']) for k, v in fus.items()}),
                     ensure_ascii=False, default=str))
