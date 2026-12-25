"""PROP-135 段 1 の検査と記録 (.venv、CPU 軽): I1・I2・I3・I8 → C_a+守り − A′+守り の線 (4)・手元の語彙・層・源・前駆体の 2 層・守りの数。

入力: data/processed/p135/fit/arms/C_a/ (作り直し)・experiments/evidence/p135-s1/guard.json と data/processed/p135/fit/guard_per.pkl (guard_ca.py)・
      133 の data/processed/p133/fit/arms/C_a/models・experiments/evidence/p133-s2/{guard,review1}.json (読むだけ)
出力: experiments/evidence/p135-s1/s1.json

usage: P133F_OUT=<abs>/data/processed/p135/fit P133F_EV=<abs>/experiments/evidence/p135-s1 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p135/check_s1.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P133F_OUT') and 'p135' in os.environ['P133F_OUT']
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import numpy as np  # noqa: E402
import judge_arms as JA  # noqa: E402

FA = JA.FA
OUT, EV = JA.OUT, JA.EV
P133 = os.path.realpath(os.path.join(ROOT, 'data/processed/p133/fit'))
EV133 = os.path.join(ROOT, 'experiments/evidence/p133-s2')
FLOOR = {'C1': 0.014, 'C2a': 0.008, 'C2b': 0.003, 'D_EV1': 0.0020}
TH_FALLBACK = 2.0115132073416913
TH_DR3 = 1.9388000071367213
LAY = JA.LAY


def leaves(a, b, path=''):
    """数の葉を並べて最大の差 (数でない葉は一致を要求)"""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, sorted(set(a) ^ set(b))[:5])
        return max([leaves(a[k], b[k], f'{path}.{k}') for k in a] + [0.0])
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        return max([leaves(x, y, f'{path}[{i}]') for i, (x, y) in enumerate(zip(a, b))] + [0.0])
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        if a == b or (np.isinf(a) and np.isinf(b)):
            return 0.0
        return float(abs(a - b))
    assert a == b, (path, a, b)
    return 0.0


def main():
    R = dict(prop='PROP-135', stage='段 1 の検査と記録')
    # ---- I1: 木の文字列
    i1 = {}
    for sd in FA.SEEDS8:
        a = open(os.path.join(OUT, 'arms/C_a/models', f's{sd}.txt'), 'rb').read()
        b = open(os.path.join(P133, 'arms/C_a/models', f's{sd}.txt'), 'rb').read()
        i1[sd] = a == b
    R['I1'] = dict(byte_equal=i1, ok=all(i1.values()))
    assert R['I1']['ok'], ('I1: 作り直しで木が変わった', i1)
    G = json.load(open(os.path.join(EV, 'guard.json')))
    G3 = json.load(open(os.path.join(EV133, 'guard.json')))
    R1 = json.load(open(os.path.join(EV133, 'review1.json')))
    # ---- I2: 守りなしの C_a − A′
    d2 = leaves(G['pairs']['C_a-A_prime'], R1['two_by_two']['pairs']['C_a|A_prime'])
    R['I2'] = dict(max_abs=d2, ok=d2 < 1e-12, D_EV1_pt=G['pairs']['C_a-A_prime']['D_EV1']['pt'])
    # ---- I3: A′+守り
    d3 = leaves(G['arms']['A_prime'], G3['arms']['A_prime'])
    d3p = leaves(G['pairs']['A_prime+g-A_prime'], G3['pairs']['A_prime+g-A_prime'])
    R['I3'] = dict(theta_equal=G['arms']['A_prime']['theta_value'] == G3['arms']['A_prime']['theta_value'] == TH_FALLBACK,
                   max_abs_arm=d3, max_abs_pair=d3p, ok=False)
    R['I3']['ok'] = R['I3']['theta_equal'] and d3 < 1e-12 and d3p < 1e-12
    # ---- I8: D_r3+守り − A′+守り
    d8 = leaves(G['pairs']['D_r3+g-A_prime+g'], G3['pairs']['D_r3+g-A_prime+g'])
    d8a = leaves(G['arms']['D_r3'], G3['arms']['D_r3'])
    R['I8'] = dict(theta_equal=G['arms']['D_r3']['theta_value'] == TH_DR3, max_abs_pair=d8, max_abs_arm=d8a, ok=False,
                   D_EV1_pt=G['pairs']['D_r3+g-A_prime+g']['D_EV1']['pt'])
    R['I8']['ok'] = R['I8']['theta_equal'] and d8 < 1e-12 and d8a < 1e-12
    for k in ('I2', 'I3', 'I8'):
        assert R[k]['ok'], (k, R[k])
    # ---- θ (論点 4)
    ca = G['arms']['C_a']
    fb = ca['theta_sel'] in ('0', 'inf') or not (ca['read_D_H'] > 0)
    R['theta'] = dict(theta_sel=ca['theta_sel'], theta_value=ca['theta_value'], read_D_H=ca['read_D_H'], choose_D_H=ca['choose_D_H'],
                      grid=ca['grid'], outcome=ca['outcome'], theta_fallback=bool(fb))
    if fb:
        raise SystemExit('θ の代わり (論点 4) が要る: θ = 2.0115 で守りを掛け直す段を足す (未実装)')
    # ---- 線 (4) と手元の語彙
    pr = G['pairs']['C_a+g-A_prime+g']
    d = pr['D_EV1']
    R['main'] = dict(pair='C_a+守り − A′+守り', D_EV1=d, layers={c: pr[c] for c in LAY},
                     line4_stop=bool(d['hi_s'] < 0), lb_stage1='stop(線 4)' if d['hi_s'] < 0 else 'go',
                     local_verdict=JA.verdict_of(d), post_hoc_pick=True,
                     floor_ratio={c: abs(pr[c]['pt']) / FLOOR[c] for c in LAY} | {'D_EV1': abs(d['pt']) / FLOOR['D_EV1']})
    R['noguard'] = dict(C_a_minus_A_prime={c: G['pairs']['C_a-A_prime'][c]['pt'] for c in LAY + ('D_EV1',)},
                        guard_effect_C_a={c: G['pairs']['C_a+g-C_a'][c]['pt'] for c in LAY + ('D_EV1',)},
                        guard_effect_A_prime={c: G['pairs']['A_prime+g-A_prime'][c]['pt'] for c in LAY + ('D_EV1',)})
    # ---- 守りの数 (F5)
    R['guard_counts'] = {a: {k: G['arms'][a][k] for k in ('theta_sel', 'theta_value', 'ev1_fire_rate', 'ev1_overwrite', 'ev1_rescue',
                                                          'guards3_fire_rate', 'guards3_overwrite', 'guards3_guard_minus_arm')}
                         for a in ('A_prime', 'C_a', 'D_r3')}
    # ---- 源・前駆体の 2 層・np-examples・守り 3 つ (guard_per.pkl)
    gp = pickle.load(open(os.path.join(OUT, 'guard_per.pkl'), 'rb'))
    E = JA.ev1_frame_ext()
    assert list(E.molecule_id) == list(gp['mol'])
    PP = {f'{a}+g': gp['PERg'][a] for a in gp['PERg']}
    lay = E.layer.values
    src = {}
    for (ly, s), _ in E.groupby(['layer', 'source']):
        mk = (lay == ly) & (E.source == s).values
        v = JA.pair(E, PP, 'C_a+g', 'A_prime+g', mask=mk, cells=(ly,))[ly]
        src[f'{ly}|{s}'] = {k: v[k] for k in ('n', 'pt', 'lo_s', 'hi_s')}
    R['by_source'] = src
    R['by_source_sign_split'] = sorted(k for k, v in src.items() if (v['lo_s'] > 0 or v['hi_s'] < 0))
    R['near'] = {}
    for nm, mk in (('near', E.near.values), ('measured', ~E.near.values)):
        v = JA.pair(E, PP, 'C_a+g', 'A_prime+g', mask=mk)
        R['near'][nm] = {c: dict(n=int((mk & (lay == c)).sum()), pt=v[c]['pt']) for c in LAY if c in v} | (
            {'D_EV1': v['D_EV1']['pt']} if 'D_EV1' in v else {})
    g3 = {}
    gl = np.array(['mm2a' if l.startswith('mm2a') else 'mb32' if l == 'mb32' else 'e180' for l in gp['gl']])
    for k in ('mm2a', 'mb32', 'e180'):
        dd = (gp['PG3']['C_a'][1] - gp['PG3']['A_prime'][1]).mean(0)[gl == k]
        g3[k] = dict(n=int((gl == k).sum()), pt=float(dd.mean()))
    R['guards3_C_a_g_minus_A_prime_g'] = g3
    json.dump(R, open(os.path.join(EV, 's1.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(I={k: R[k]['ok'] for k in ('I1', 'I2', 'I3', 'I8')}, theta=R['theta']['theta_value'],
                          main={c: round(R['main']['layers'][c]['pt'], 4) for c in LAY}, D_EV1=[round(d[k], 4) for k in ('pt', 'lo_s', 'hi_s')],
                          lb_stage1=R['main']['lb_stage1'], verdict=R['main']['local_verdict']), ensure_ascii=False))


if __name__ == '__main__':
    main()
