"""PROP-105 §1.2 の見立ての検査 (1) (記述、線にしない。.venv = 公式 rdkit 2026.3.3、casmi.metric の key = p085_score.Ranker)。
線 D の a* 0.4 − base (0.6) で post の RR が上がった分子・下がった分子について、正解の居場所を数える:
  - v4 (枠の merge の後の 25 本) の正解の順位と、その出どころ (engine 1 の list = BASE / 枠の PubChem = PC / どちらでもない)
  - engine 2 の list (ENG、fuse2 で ALPHA を掛ける側) の正解の順位 (≤ 3 か)
見立て (§1.2): 上がった分子の正解は v4 で枠の出どころ、下がった分子の正解は engine 2 の上位 (≤ 3 位)。
あわせて格子の各点の panel ごとの Δ (in-sample の MB 32) と Pc 型の和を記述で出す (a* の LOO の Pc_read は judge.json が正)。
出力: experiments/evidence/p105-s1-judge/mech.json (集計だけ。分子ごとの表は出さない)
recall_c = 最終の 25 本に正解がいる分子の割合、mrr_given_c は base の被覆集合に固定。
usage: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p105_mech.py --dump-e1 && CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p105_mech.py
"""
import json, os, sys
from collections import Counter
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p104_replay import _U  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P105 = os.path.join(MAIN, 'processed/p105')
T0 = os.path.join(MAIN, 'processed/p104/t0')
PSM = os.path.join(MAIN, 'processed/p103/s3/psmoke')
# panel: (replay dir, kroot working (ENG・PC), engine 1 の BASE の cell10)
LANES = {
    'e180_400': ('replay_d/e180_400_r1', f'{T0}/e180_400/kroot/kaggle/working', f'{PSM}/e180_400/capture/cell10.pkl'),
    'mb32': ('replay_d/mb32_r1', f'{T0}/mb116/kroot/kaggle/working', f'{PSM}/mb116/capture/cell10.pkl'),
    'jnp_c1': ('replay_d/s1_jnp_c1_r1', f'{P105}/s1/nb/jnp_c1/kroot/kaggle/working', f'{P105}/s1/nb/jnp_c1/capture/cell10.pkl'),
}
for i in range(3):
    LANES[f'rest_{i}'] = (f'replay_d/s1_rest_{i}_r1', f'{P105}/s1/nb/rest_{i}/kroot/kaggle/working', f'{P105}/s1/nb/rest_{i}/capture/cell10.pkl')
GROUP = {'e180_400': 'e180_400', 'mb32': 'mb32', 'jnp_c1': 'jnp_c1', 'rest_0': 'rest1172', 'rest_1': 'rest1172', 'rest_2': 'rest1172'}
E1J = os.path.join(P105, 'mech_e1.json')   # engine 1 の list (BASE の smis)。torch の要る pickle なので .venv_fwd で --dump-e1 が先に書く
ARMS = ['alpha0.2', 'alpha0.3', 'alpha0.4', 'alpha0.5', 'base']
A_STAR = 'alpha0.4'


def load(lane):
    rd, kw, c10 = LANES[lane]
    X = pd.read_parquet(os.path.join(P105, rd, 'variants.parquet'))
    X['molecule_id'] = X.molecule_id.astype(str)
    import p105_score as SC
    keep = SC.pepfree() if lane == 'mb32' else None
    if keep is not None:
        X = X[X.molecule_id.isin(keep)]
    E = json.load(open(os.path.join(kw, 'eng_lists.json')))
    P = json.load(open(os.path.join(kw, 'pc_lists.json')))
    B = json.load(open(E1J))[lane]
    mids = sorted(set(X[(X.arm == 'base') & (X.variant == 'post')].molecule_id))
    assert mids, lane
    return X, E, P, B, mids


def dump_e1():
    o = {}
    for lane, (_, _, c10) in LANES.items():
        B = _U(open(c10, 'rb')).load()['names']['BASE']
        o[lane] = {str(m): [list(v[0])] for m, v in B.items()}
        assert o[lane], lane
    json.dump(o, open(E1J, 'w'))
    print('dump_e1', {k: len(v) for k, v in o.items()})


def main():
    global S85, SC
    import p085_score as S85
    import p105_score as SC
    T = SC.truth()
    out = {'note': '記述 (§1.2 の検査 (1))。正解の順位は公式 key で重複除去した list の中の順位 (n 制限なし)', 'lanes': {}}
    agg = {}
    grid = {}
    for lane in LANES:
        X, E, P, B, mids = load(lane)
        L = {}
        for (arm, st), g in X.groupby(['arm', 'variant']):
            L[(arm, st)] = dict(zip(g.molecule_id, g.smiles))
        lists = []
        for m in mids:
            for arm in ARMS:
                for st in ('v4', 'c19', 'post'):
                    lists.append((m, S85.toks(L[(arm, st)][m])))
            lists.append((m, [s for s in (E.get(m) or {}).get('smiles', [])]))
            lists.append((m, list((P.get(m) or {}).get('pc', []) or [])))
            lists.append((m, list(B[m][0]) if m in B else []))
        R = S85.Ranker(lists, T)

        def rk(m, l):
            return R.rank(m, l, n=10 ** 6)[0]
        # 推論時に見える量: base の v4 の 1 位の出どころ (engine 1 の list / 枠の PC)。派生 ① (分子ごとの ALPHA) の門の候補の記述
        top1 = {m: (S85.toks(L[('base', 'v4')][m]) or [None])[0] for m in mids}
        cm = S85.pmap(S85.comp, sorted({x for x in top1.values() if x} | {x for m in mids for x in (list(B[m][0]) if m in B else []) + list((P.get(m) or {}).get('pc', []) or [])}), 256)
        need = set()
        for m in mids:
            t = top1[m]
            if t is None or cm.get(t) is None:
                continue
            need.add(t)
            need.update(x for x in (list(B[m][0]) if m in B else []) + list((P.get(m) or {}).get('pc', []) or []) if cm.get(x) == cm[t])
        KK = S85.pmap(S85._mk, sorted(need), 16)

        def src(m):
            t = top1[m]
            k = KK.get(t) if t else None
            if k is None:
                return 'unk'
            e1 = any(KK.get(x) == k for x in (list(B[m][0]) if m in B else []) if x in KK)
            pc = any(KK.get(x) == k for x in list((P.get(m) or {}).get('pc', []) or []) if x in KK)
            return 'e1+pc' if e1 and pc else 'e1' if e1 else 'pc' if pc else 'other'
        rows = []
        for m in mids:
            r = {a: S85.rr(rk(m, S85.toks(L[(a, 'post')][m]))) for a in ARMS}
            rc = {a: S85.rr(rk(m, S85.toks(L[(a, 'c19')][m]))) for a in ('base', A_STAR)}
            rv4 = rk(m, S85.toks(L[('base', 'v4')][m]))
            re2 = rk(m, (E.get(m) or {}).get('smiles', []))
            rpc = rk(m, list((P.get(m) or {}).get('pc', []) or []))
            re1 = rk(m, list(B[m][0]) if m in B else [])
            rows.append(dict(m=m, top1_src=src(m), d=r[A_STAR] - r['base'], dc19=rc[A_STAR] - rc['base'], rv4=rv4, re2=re2, rpc=rpc, re1=re1,
                             **{f'rr_{a}': r[a] for a in ARMS}))
        D = pd.DataFrame(rows)
        g = GROUP[lane]
        agg.setdefault(g, []).append(D)
    for g, ds in agg.items():
        D = pd.concat(ds, ignore_index=True)
        up, dn = D[D.d > 1e-12], D[D.d < -1e-12]

        def origin(x):
            if x.rv4 is None or (isinstance(x.rv4, float) and np.isnan(x.rv4)):
                return 'not_in_v4'
            e1 = x.re1 is not None and not (isinstance(x.re1, float) and np.isnan(x.re1))
            pc = x.rpc is not None and not (isinstance(x.rpc, float) and np.isnan(x.rpc))
            return 'e1+pc' if e1 and pc else 'e1' if e1 else 'pc' if pc else 'other'

        def e2bin(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return 'absent'
            return '1' if v == 1 else '2-3' if v <= 3 else '4-25' if v <= 25 else '>25'

        def side(S):
            return dict(n=int(len(S)), sum_d=round(float(S.d.sum()), 4),
                        v4_origin=dict(Counter(origin(x) for x in S.itertuples())),
                        v4_rank=dict(Counter('1' if x.rv4 == 1 else '2-5' if (x.rv4 or 99) <= 5 else '6-25' if (x.rv4 or 99) <= 25 else 'none' for x in S.itertuples())),
                        e2_rank=dict(Counter(e2bin(x.re2) for x in S.itertuples())),
                        v4top1_src=dict(Counter(S.top1_src)),
                        c19_same_sign=int(((S.dc19 * S.d) > 0).sum()))
        o = dict(n_mol=int(len(D)), up=side(up), down=side(dn), all_v4top1_src=dict(Counter(D.top1_src)),
                 d_by_v4top1_src={k: dict(n=int(len(x)), mean=round(float(x.d.mean()), 5), up=int((x.d > 1e-12).sum()), down=int((x.d < -1e-12).sum()))
                                  for k, x in D.groupby('top1_src')})
        base = D['rr_base'].values
        # B2 (考察レビュー): 分母を全分子にした層別 = 正解の engine 2 の list の順位 × base の v4 の順位
        def v4bin(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return 'none'
            return '1' if v == 1 else '2-5' if v <= 5 else '6-25' if v <= 25 else '>25'
        D['e2b'] = [e2bin(v) for v in D.re2]
        D['v4b'] = [v4bin(v) for v in D.rv4]
        o['strata_e2_x_v4'] = {f'e2={a}|v4={b}': dict(n=int(len(x)), up=int((x.d > 1e-12).sum()), down=int((x.d < -1e-12).sum()),
                                                      mean=round(float(x.d.mean()), 5), contrib=round(float(x.d.sum() / len(D)), 5))
                               for (a, b), x in D.groupby(['e2b', 'v4b'])}
        o['strata_e2'] = {a: dict(n=int(len(x)), up=int((x.d > 1e-12).sum()), down=int((x.d < -1e-12).sum()),
                                  mean=round(float(x.d.mean()), 5), contrib=round(float(x.d.sum() / len(D)), 5)) for a, x in D.groupby('e2b')}
        o['strata_src_x_e2'] = {f'top1={a}|e2={b}': dict(n=int(len(x)), up=int((x.d > 1e-12).sum()), down=int((x.d < -1e-12).sum()),
                                                         contrib=round(float(x.d.sum() / len(D)), 5)) for (a, b), x in D.groupby(['top1_src', 'e2b'])}
        cov = D['rr_base'].values > 0   # 被覆 = 最終の 25 本に正解 (base の被覆集合に固定、eval-protocol)
        o['recall_mrrgc'] = {a: dict(mrr25=round(float(D[f'rr_{a}'].mean()), 5), recall_c=round(float((D[f'rr_{a}'] > 0).mean()), 5),
                                     mrr_given_c_basecov=round(float(D[f'rr_{a}'].values[cov].mean()), 5) if cov.any() else None)
                             for a in ('base', A_STAR)}
        o['grid_delta'] = {a: round(float((D[f'rr_{a}'].values - base).mean()), 5) for a in ARMS if a != 'base'}
        out['lanes'][g] = o
        grid[g] = o['grid_delta']
    # Pc 型の和 (記述): MB は in-sample (LOO は a* でしか定義しない)、重み 0.10 / 0.515 / 0.385
    out['pc_insample_by_alpha'] = {a: round(0.10 * grid['jnp_c1'][a] + 0.515 * grid['mb32'][a] + 0.385 * grid['rest1172'][a], 5)
                                   for a in grid['rest1172']}
    # D(f): rest1172 の得と、MB (LOO の項、judge.json) と c1 の損を f (E180 型の割合) で混ぜる
    J = json.load(open(os.path.join(ROOT, 'experiments/evidence/p105-s1-judge/judge.json')))['lines']['D']
    g_e, l_mb, l_c1 = J['a']['mean'], J['b']['mean'], J['c1']['mean']
    loss = (0.515 * l_mb + 0.10 * l_c1) / 0.615
    out['df'] = dict(gain_e180=g_e, loss_mb_loo=l_mb, loss_c1=l_c1, loss_mix=round(loss, 5),
                     f_breakeven=round(-loss / (g_e - loss), 3),
                     D={str(f): round(g_e * f + loss * (1 - f), 5) for f in (0.2, 0.3, 0.385, 0.5, 0.6, 0.7)},
                     note='D(f) = 得 × f + 損 × (1 − f)、損は MB の LOO と c1 を Pc の重み (0.515 : 0.10) で混ぜた値。LB の E180 の項の伝わり 0.25 は入れていない')
    od = os.path.join(ROOT, 'experiments/evidence/p105-s1-judge')
    json.dump(out, open(os.path.join(od, 'mech.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    dump_e1() if '--dump-e1' in sys.argv else main()
