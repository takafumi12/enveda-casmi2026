"""PROP-104 段 0 T1 (p104-rule の mu_prime_rule): cell 10 の知名度の並べ替えで top-1 が入れ替わる割合 r(μ) を、本線 (Ahmed の engine 1) と
δ′4 の engine 1 で数え、δ′4 で r(μ′) が本線の r(0.15) に最も近い μ′ を決める。正解は見ない。

知名度の前の点 z_ は list の scs (cell 10 の後 = z_ + 0.15·pop) から pop を引いて戻す。pop = pool_lsid + pool_lpmid を pool_meta の key → pid で引く。
生成の候補 (forms の末尾 '|gen') は pop 0 で枠を保つ。戻した z_ が list ごとに平均 0・sd 1 でない分子があれば配線の誤りとして止める。
identity: 戻した z_ から μ = 0.15 で並べ直した順が保存された list の順と全分子で一致すること (止める)。
入力:
  本線 = data/processed/p100/lists/base/<panel>.json (v2-pool = casmi26-p071-assets)
  δ4   = data/processed/p102/lists/s4i_revF/<panel>.json (v2-pool、記述)
  δ′4  = data/processed/p103/s3/lists_sub103/<panel>.json (pool_v1 = casmi26-p103-assets)、jnp_c1 は data/processed/p104/t0/jnp_c1/capture の cell 10 の BASE
出力: experiments/evidence/p104-s0/t1_mu.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p104_t1_mu.py
"""
import glob, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
KA = os.path.join(MAIN, 'processed/kaggle_assets')
POOLS = {'v2': os.path.join(KA, 'casmi26-p071-assets'), 'v1': os.path.join(KA, 'casmi26-p103-assets')}
ARMS = {'main': ('v2', os.path.join(MAIN, 'processed/p100/lists/base')),
        'delta4': ('v2', os.path.join(MAIN, 'processed/p102/lists/s4i_revF')),
        'dprime4': ('v1', os.path.join(MAIN, 'processed/p103/s3/lists_sub103'))}
PANELS = ('e180_400', 'mb116', 'jnp_c1')
MU0 = 0.15
GRID = np.round(np.arange(0, 0.6 + 1e-9, 0.005), 3)


def pool(tag):
    d = POOLS[tag]
    meta = pd.read_parquet(os.path.join(d, 'casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'pid'])
    pp = os.path.join(d, 'casmi26-pubchem-popularity-prior')
    pop = np.load(os.path.join(pp, 'pool_lsid.npy')).astype(np.float64) + np.load(os.path.join(pp, 'pool_lpmid.npy')).astype(np.float64)
    assert len(pop) == len(meta), (tag, len(pop), len(meta))
    return dict(zip(meta.key, meta.pid.astype(int))), pop


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__['_state'] = st


class _CapUnpickler(pickle.Unpickler):
    """capture の pkl は NB の casmi.engine (Kaggle Dataset のコード、repo の casmi と名前が衝突) の Cands を含む。BASE には要らないので stub で読む (BASE は dict・list・float だけ)"""
    def find_class(self, module, name):
        if module == 'casmi.engine':
            return _Stub
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:          # torch 等 (.venv に無い) も BASE には要らない
            return _Stub


def _load_cap(p):
    with open(p, 'rb') as f:
        return _CapUnpickler(f).load()


def load_lists(arm, panel):
    d = ARMS[arm][1]
    p = os.path.join(d, f'{panel}.json')
    if os.path.exists(p):
        return json.load(open(p)), p
    if arm == 'dprime4' and panel == 'jnp_c1':
        cs = glob.glob(os.path.join(MAIN, 'processed/p104/t0/jnp_c1/capture/*.pkl'))
        cs = [c for c in cs if 'BASE' in _load_cap(c)['names']]
        if len(cs) == 1:
            B = _load_cap(cs[0])['names']['BASE']
            return {str(m): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4]))
                    for m, v in B.items()}, cs[0]
    return None, None


def order_at(z, pop, gen, mu):
    """cell 10 と同じ並べ替え (知名度の前の順 = z の降順を stable の基準に、生成は枠を保つ)。戻り値は知名度の前の順の index の並び"""
    o0 = np.argsort(-z, kind='stable')           # 知名度の前の順 (ranker の点の降順)
    z0, p0, g0 = z[o0], pop[o0], gen[o0]
    f = z0 + mu * np.where(g0, 0.0, p0)
    pool_i = np.where(~g0)[0]
    o = np.empty(len(z0), np.int64)
    o[g0] = np.where(g0)[0]
    o[~g0] = pool_i[np.argsort(-f[pool_i], kind='stable')]
    return o0[o]


def main():
    PO = {t: pool(t) for t in POOLS}
    out = dict(rule='p104-rule mu_prime_rule', arms={}, note='正解は見ない。r(μ) = μ=0 と μ で top-1 の key が違う分子の割合 (list が 2 本以上の分子)')
    R = {}
    for arm, (pt, _) in ARMS.items():
        k2p, POP = PO[pt]
        out['arms'][arm] = {}
        for panel in PANELS:
            L, src = load_lists(arm, panel)
            if L is None:
                out['arms'][arm][panel] = dict(missing=True); continue
            mols, bad_z, bad_ord, gaps, libm, nmiss = [], 0, 0, [], [], 0
            for m, v in L.items():
                libm.append(float(v.get('lib_max', 0.0)))
                sc = np.asarray(v.get('scs') or [], np.float64)
                if len(sc) < 2:
                    continue
                gen = np.array([f.endswith('|gen') for f in v['forms']])
                pid = np.array([k2p.get(k, -1) for k in v['keys']])
                nmiss += int(((pid < 0) & ~gen).sum())
                pop = np.where(gen | (pid < 0), 0.0, POP[np.maximum(pid, 0)])
                z = sc - MU0 * pop
                if abs(z.mean()) > 1e-6 or abs(z.std() - 1.0) > 1e-3:
                    bad_z += 1
                # identity: μ = 0.15 で並べ直すと保存の順 (index 0..n-1) に戻る
                o = order_at(z, pop, gen, MU0)
                if not np.array_equal(o, np.arange(len(z))):
                    bad_ord += 1
                zs = np.sort(z)[::-1]; gaps.append(zs[0] - zs[1])
                mols.append((z, pop, gen))
            assert nmiss == 0, (arm, panel, '生成でない候補の key が pool に無い', nmiss)
            assert bad_z == 0, (arm, panel, '戻した z_ が平均 0・sd 1 でない分子', bad_z)
            assert bad_ord == 0, (arm, panel, 'μ 0.15 で並べ直した順が保存の順と違う分子', bad_ord)
            assert len(mols) > 0, (arm, panel)
            r = []
            for mu in GRID:
                ch = 0
                for z, pop, gen in mols:
                    ch += int(order_at(z, pop, gen, 0.0)[0] != order_at(z, pop, gen, mu)[0])
                r.append(ch / len(mols))
            R[(arm, panel)] = (np.array(r), len(mols))
            g = np.sort(gaps)
            out['arms'][arm][panel] = dict(src=os.path.relpath(src, MAIN), n=len(mols), r_at_0p15=round(r[list(GRID).index(MU0)], 4),
                                           z_gap12_prepop_median=round(float(np.median(g)), 3), lib_max_ge_0p9=int(sum(x >= 0.9 for x in libm)),
                                           lib_max_median=round(float(np.median(libm)), 4), lib_max_n=len(libm))
            print(arm, panel, json.dumps(out['arms'][arm][panel], ensure_ascii=False), flush=True)

    def pooled(arm, panels):
        num = sum(R[(arm, p)][0] * R[(arm, p)][1] for p in panels)
        den = sum(R[(arm, p)][1] for p in panels)
        return num / den

    def mu_prime(target, curve):
        d = np.abs(curve - target)
        return float(GRID[np.where(d == d.min())[0][0]])
    have = [p for p in PANELS if ('dprime4', p) in R and ('main', p) in R]
    i0 = list(GRID).index(MU0)
    rm = pooled('main', have); rd = pooled('dprime4', have)
    mp = mu_prime(rm[i0], rd)
    res = dict(panels=have, r_main_0p15=round(float(rm[i0]), 4), r_dprime4_0p15=round(float(rd[i0]), 4), mu_prime=mp,
               r_dprime4_at_mu_prime=round(float(rd[list(GRID).index(mp)]), 4),
               gate0_mu_same=bool(abs(rd[i0] - rm[i0]) < 0.005),
               per_panel={p: dict(r_main=round(float(R[('main', p)][0][i0]), 4), r_dprime4_0p15=round(float(R[('dprime4', p)][0][i0]), 4),
                                  mu_prime=mu_prime(R[('main', p)][0][i0], R[('dprime4', p)][0])) for p in have},
               curve_dprime4={str(GRID[i]): round(float(rd[i]), 4) for i in range(0, len(GRID), 4)},
               curve_main={str(GRID[i]): round(float(rm[i]), 4) for i in range(0, len(GRID), 4)})
    if ('delta4', 'e180_400') in R:
        hv4 = [p for p in have if ('delta4', p) in R]
        rq = pooled('delta4', hv4)
        res['delta4_desc'] = dict(panels=hv4, r_0p15=round(float(rq[i0]), 4), mu_prime=mu_prime(pooled('main', hv4)[i0], rq))
    pp = res['per_panel']
    res['panel_vs_pooled_over_2x'] = [p for p in pp if mp > 0 and pp[p]['mu_prime'] > 0 and max(pp[p]['mu_prime'] / mp, mp / pp[p]['mu_prime']) > 2]
    out['result'] = res
    print('[p104 t1 mu]', json.dumps(res, ensure_ascii=False), flush=True)
    od = os.path.join(ROOT, 'experiments/evidence/p104-s0'); os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, 't1_mu.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
