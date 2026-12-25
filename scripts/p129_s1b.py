"""PROP-129 第 2 段の材料の残り (p129-s1b、記述、.venv・CPU 数分)。行・判定・θ・帯は変えない (p129-rule・submission-p129-rule 凍結、LB の後)。
LB に出した実物どうし (まとめた C) の分子ごとの RR を scripts/p129_band.py と同じ作りで組み、PROP-128 の p128_s1b の (1)(2) を当てる:
  (1) 4 群 (正解が e1 の 1 位か × lib の 1 位か、p126_s0.mol_info) の分子相当 (損・得・正味・1 位の損)
      対 = 束+守り − δ+守り (LB の対)・束+守り − v5・δ+守り − v5・束 − δ。cell = J-c1np・J-c1x・C2a (mb32)・C2b (e180_400 + rest_0〜2)
  (2) f* (腕が v5 と並ぶ C1 の割合、p127_r1.fstar): 2 層 (C1 = J-c1np か J の平均、C2 = C2b) と test の格子 (f3 × r)。束+守り・δ+守り
  基準 v5: J = v5_J−′ (p124_s0.bases の v5jp)、9 lane = p129/s1_per_mol の base (= p119/s1_per_mol_final の base、全分子一致を assert)
  C2 = smoke の NB の list (p129/lists.json の on・off、p128/lists.json の on・off)、C1 = J の手元の再生 (束 = p129_band.lr_j、δ = p128_band.delta_j)
  塊: C2 は s1_per_mol の cl、J は分子 (J に塊の列が無い。p128-s1b の clJ と違う = CI はやや狭い側、記述)
出力: experiments/evidence/p129-s1b/s1b.json (集計だけ、分子 id は書かない)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129_s1b.py
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p129_band as BD  # noqa: E402
import p128_band as PB  # noqa: E402
import p128_fit as Q  # noqa: E402
import p124_s0 as S4  # noqa: E402
import p126_s0 as S6  # noqa: E402
import p127_r1 as R1  # noqa: E402

PR = BD.PR
EV = os.path.join(ROOT, 'experiments/evidence/p129-s1b')
BSEED = 129


def log(*a):
    print('[p129 s1b]', *a, flush=True)


def tables():
    S1 = pd.read_parquet(os.path.join(PR, 'p129/s1_per_mol.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    S9 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'base']); S9['molecule_id'] = S9.molecule_id.astype(str)
    m = S1.merge(S9, on=['lane', 'molecule_id'], suffixes=('', '_119'))
    assert len(m) == len(S1) and float((m.base - m.base_119).abs().max()) == 0.0, 's1_per_mol の base が v5 でない'
    half = {}
    for l in ['mb32'] + BD.C2B_LANES:
        F = pd.read_parquet(os.path.join(BD.FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        half[l] = Q.half_of(F)
    DJ, hJ = PB.delta_j(BD.TH_D)
    LJ = BD.lr_j()
    B = S4.bases()
    J = {}
    for l in DJ:
        x = DJ[l].rename(columns={'dA': 'D', 'dAg': 'Dg', 'fire': 'fire_D'}).join(LJ[l], how='inner')
        assert len(x) == len(DJ[l]) == len(LJ[l]), l
        x['v5'] = B[(l, 'v5jp')].reindex(x.index).values
        assert x.v5.notna().all(), (l, 'v5_J−′ の欠け')
        x['cl'] = x.index.astype(str)
        J[l] = x
    pm = {}
    for l in ['mb32'] + BD.C2B_LANES:
        pm[l], dsub, _ = BD.nb_lane(l, S1, half)
        assert dsub < 1e-12, (l, 'submission ≠ 束+守り')
        pm[l]['v5'] = pm[l]['base']
    c2a = pm['mb32']; assert (c2a.layer == 'C2a').all() and len(c2a) == 32
    c2b = pd.concat([pm[l] for l in BD.C2B_LANES]); c2b = c2b[c2b.layer == 'C2b']
    assert len(c2b) > 1000 and not c2b.duplicated(['molecule_id']).any()
    return J, c2a, c2b


def g4_of(lanes):
    out = {}
    for l in lanes:
        F = pd.read_parquet(os.path.join(BD.FEAT9, f'{l}.parquet')); F['molecule_id'] = F.molecule_id.astype(str)
        out[l] = S6.mol_info(F).g4
    return out


def four(d, rb, g):
    """d = 腕 − 相手の RR (分子ごと、まとめた C = 1 行)、rb = 相手の RR、g = 4 群"""
    D = pd.DataFrame(dict(d=np.asarray(d, float), rb=np.asarray(rb, float), g=np.asarray(g)))
    assert D.g.notna().all()
    L, G = D[D.d < 0], D[D.d > 0]
    o = dict(n_mol=int(len(D)), net=float(D.d.sum()), loss=float(L.d.sum()), gain=float(G.d.sum()), top1_loss=float(L[L.rb == 1.0].d.sum()),
             n_top1_lost=int(((D.rb == 1.0) & (D.d < 0)).sum()), n_top1_gained=int(((D.rb < 1.0) & (D.d > 0) & (D.rb + D.d == 1.0)).sum()), groups={})
    for k in S6.G4:
        x = D[D.g == k]; lo = x[x.d < 0]
        o['groups'][k] = dict(n_mol=int(len(x)), net=float(x.d.sum()), loss=float(lo.d.sum()), gain=float(x[x.d > 0].d.sum()),
                              top1_loss=float(lo[lo.rb == 1.0].d.sum()), loss_share=float(lo.d.sum() / L.d.sum()) if len(L) else None)
    assert abs(sum(v['net'] for v in o['groups'].values()) - o['net']) < 1e-9
    return o


def main():
    os.makedirs(EV, exist_ok=True)
    J, c2a, c2b = tables()
    G = g4_of(['j_c1np', 'j_c1x', 'mb32'] + BD.C2B_LANES)
    cells = {'j_c1np': J['j_c1np'].assign(g4=[G['j_c1np'][m] for m in J['j_c1np'].index]),
             'j_c1x': J['j_c1x'].assign(g4=[G['j_c1x'][m] for m in J['j_c1x'].index]),
             'C2a': c2a.assign(g4=[G['mb32'][m] for m in c2a.molecule_id]),
             'C2b': c2b.assign(g4=[G[l][m] for l, m in zip(c2b.lane, c2b.molecule_id)])}
    PAIRS = {'LRg-Dg': ('LRg', 'Dg'), 'LRg-v5': ('LRg', 'v5'), 'Dg-v5': ('Dg', 'v5'), 'LR-D': ('LR', 'D')}
    fourres = {pk: {c: four(X[a] - X[b], X[b], X.g4) for c, X in cells.items()} for pk, (a, b) in PAIRS.items()}
    # ---- f* (腕 − v5)
    fst = {}
    for arm in ('LRg', 'Dg'):
        L = {c: ((X[arm] - X.v5).values, X.cl.astype(str).values) for c, X in cells.items()}
        pt = {k: float(v[0].mean()) for k, v in L.items()}
        bd = {k: R1.Boot(v[1], BSEED + i).mean(v[0]) for i, (k, v) in enumerate(L.items())}
        o = dict(layer={k: dict(d=pt[k], ci=R1.ci(bd[k]), n=int(len(L[k][0]))) for k in L})
        c1 = {'c1np': (pt['j_c1np'], bd['j_c1np']), 'jmean': ((pt['j_c1np'] + pt['j_c1x']) / 2, (bd['j_c1np'] + bd['j_c1x']) / 2)}
        for cn, (p1, b1) in c1.items():
            o[f'two_layer|{cn}|c2b'] = dict(pt=float(R1.fstar(p1, pt['C2b'])), ci=R1.ci(R1.fstar(b1, bd['C2b'])))
            for f3 in R1.F3S:
                for r in R1.RS:
                    p2 = r * pt['C2a'] + (1 - r) * pt['C2b']; b2 = r * bd['C2a'] + (1 - r) * bd['C2b']
                    o[f'test|{cn}|f3={f3}|r={r}'] = dict(pt=float(R1.fstar(p1, p2, 1 - f3)), ci=R1.ci(R1.fstar(b1, b2, 1 - f3)))
        fst[arm] = o
    # ---- D3_tt の対 (記述): 腕 − v5_J−′ (C1 = J の平均)・腕どうし
    def d3tt(a, b):
        p = dict(C1_np=float(np.mean([(J[l][a] - J[l][b]).mean() for l in J])), C2a=float((c2a[a] - c2a[b]).mean()), C2b=float((c2b[a] - c2b[b]).mean()))
        p['D3_tt'] = 0.2 * p['C1_np'] + 0.3 * p['C2a'] + 0.3 * p['C2b']
        return p
    d3 = {pk: d3tt(a, b) for pk, (a, b) in PAIRS.items()}
    # ---- 帯の中心と直の差の食い違い (記述): 守りの効きの差 (束+守り − 束) − (δ+守り − δ) を半分ごとに。帯は読む半分 (h = 1) で取った
    def gterm(hs):
        def m(X):
            x = X[X.h.isin(hs)]
            return float(((x.LRg - x.LR) - (x.Dg - x.D)).mean())
        p = dict(C1_np=float(np.mean([m(J[l]) for l in J])), C2a=m(c2a), C2b=m(c2b))
        p['D3_tt'] = 0.2 * p['C1_np'] + 0.3 * p['C2a'] + 0.3 * p['C2b']
        p['n'] = dict(C2b=int(c2b.h.isin(hs).sum()), j=int(sum(J[l].h.isin(hs).sum() for l in J)))
        return p
    gsplit = {'read_h1': gterm((1,)), 'select_h0': gterm((0,)), 'all': gterm((0, 1))}
    fire = {c: dict(LR=float(X.fire_LR.mean()), D=float(X.fire_D.mean())) for c, X in (('j_c1np', J['j_c1np']), ('j_c1x', J['j_c1x']))}
    res = dict(prop='PROP-129', id='p129-s1b', stage='第 2 段の材料の残り (記述、LB の後、行・判定・帯は変えない)', pairs=PAIRS,
               n={c: int(len(X)) for c, X in cells.items()}, d3tt=d3, guard_term_split=gsplit, fire_J=fire, four=fourres, fstar=fst,
               note='まとめた C (LB の実物) の分子ごとの RR。C2 = smoke の NB の list、C1 = J の手元の再生。J の塊は分子 (p128-s1b の clJ と違う)')
    json.dump(res, open(os.path.join(EV, 's1b.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('d3tt', json.dumps({k: round(v['D3_tt'], 4) for k, v in d3.items()}))
    log('guard term', json.dumps({k: round(v['D3_tt'], 4) for k, v in gsplit.items()}), json.dumps({k: round(v['C2b'], 4) for k, v in gsplit.items()}))
    log('four LRg-Dg net', json.dumps({c: round(v['net'], 2) for c, v in fourres['LRg-Dg'].items()}))
    log('fstar two_layer c1np', json.dumps({a: (round(v['two_layer|c1np|c2b']['pt'], 3), [round(x, 3) for x in v['two_layer|c1np|c2b']['ci']]) for a, v in fst.items()}))


if __name__ == '__main__':
    main()
