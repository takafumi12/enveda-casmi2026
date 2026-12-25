"""PROP-102 段 4 の I6 の切り分け (`submission-p102-s4-i6-rule`) の採点と選び方 (.venv、rdkit 2026.3.3、casmi.metric の key)。

再生 (scripts/p102_s4i_replay.py): data/processed/p102/replay_s4i/replay/<panel>/p102_variants.parquet
I6p(arm) = 0.515·Δ_MB(非ペプチド 32) + 0.385·Δ_E180(400)、Δ = 腕 − own3d_nodv_q (点推定、c1 の項は部品の腕では測らない)
identity: 再生の none・own_d_q_fix (p102_s3_replay の assert)、own3d_nodv_q と sub_q の全段 = replay_s4 の保存物 (全分子、
          replay_s4 と同じ GL/ICE で再生した replay_s4i/idt で見る。replay の腕は s4i の add も使い、その差は gl_add_effect に記述)、
          sub_q の I6p = p102-s4 の score.json の Pc_no_c1 (i6_sub_vs_measure)
d_c = I6p(rev_c) − I6p(sub) の大きい順 (同点 Q > D > F) に、上から k = 1, 2 個を戻した腕の I6p ≥ −0.005 になった最初の腕を選ぶ。
戻して悪化する部品 (d_c ≤ 0) は飛ばす。届かなければ 3 個とも戻す (revQDF)。Shapley 値と交互作用は記述
出力: experiments/evidence/p102-s4-i6/score.json
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4i_score.py
"""
import itertools, json, math, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p102_s3_score as S  # noqa: E402

MAIN = S.MAIN
PS = S.PS
COMP = ('Q', 'D', 'F')
REV = {'': 'sub_q', 'Q': 's4i_revQ_q', 'D': 's4i_revD_q', 'F': 's4i_revF_q', 'QD': 's4i_revQD_q', 'QF': 's4i_revQF_q',
       'DF': 's4i_revDF_q', 'QDF': 's4i_revQDF_q'}
S.RP = os.path.join(MAIN, 'processed/p102/replay_s4i/replay')
S.RARMS = ('none', 'own_d_q_fix', 'own3d_nodv_q') + tuple(REV.values())
EV = os.path.join(ROOT, 'experiments/evidence/p102-s4-i6')
LINE = -0.005
W_MB, W_E = 1 - PS.F1 - PS.F_OUT, PS.F_OUT


def i6p(R, a, b='own3d_nodv_q'):
    e, mb = R.panel == 'e180_400', (R.panel == 'mb116') & (R.pep == False)  # noqa: E712
    o, bs = {}, {}
    for ln, mk in (('E180_400', e), ('MB116_nonpep', mb)):
        o[ln], _, bs[ln] = PS.stat(R[mk], a, b)
    v = round(W_MB * o['MB116_nonpep']['d'] + W_E * o['E180_400']['d'], 5)
    return dict(arm=a, ref=b, I6p=v, I6p_ci=PS.ci(W_MB * bs['MB116_nonpep'] + W_E * bs['E180_400']),
                layers={k: dict(n=x['n'], d=x['d'], ci=x['ci'], touched=x['touched']) for k, x in o.items()})


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    R, meta = S.replay_rows()
    # identity: own3d_nodv_q・sub_q の最終 = replay_s4。replay_s4 と同じ入力 (GL/ICE = s3 + s4 の add) で再生した stage idt の出力で見る (全段・全分子)。
    # replay の腕は s4i の add (他の腕の候補の GL の点) も使うので、その差は gl_add_effect に記述する (10-25、1 回目の採点の assert で判明)
    idt, gl_eff = {}, {}
    for panel in ('e180_400', 'mb116'):
        V = pd.read_parquet(os.path.join(S.RP, panel, 'p102_variants.parquet'))
        Vi = pd.read_parquet(os.path.join(os.path.dirname(S.RP), 'idt', panel, 'p102_variants.parquet'))
        V0 = pd.read_parquet(os.path.join(MAIN, 'processed/p102/replay_s4/replay', panel, 'p102_variants.parquet'))
        for a in ('own3d_nodv_q', 'sub_q'):
            def ser(D, v):
                return D[(D.arm == a) & (D.variant == v)].set_index('molecule_id').smiles.sort_index()
            vs = sorted(V0[V0.arm == a].variant.unique())
            assert vs and sorted(Vi[Vi.arm == a].variant.unique()) == vs, (panel, a, 'idt の段が replay_s4 と違う')
            for v in vs:
                x, y = ser(Vi, v), ser(V0, v)
                assert list(x.index) == list(y.index) and len(x) > 0, (panel, a, v, '分子の集合')
                idt[f'{panel}_{a}_{v}'] = int((x != y).sum())
            x, y = ser(V, 'post'), ser(V0, 'post')
            gl_eff[f'{panel}_{a}'] = dict(n_post_diff=int((x != y).sum()), mols=sorted(x.index[(x != y).values]))
    s4 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p102-s4/score.json')))['cmp']['i6_sub_vs_measure']['Pc_no_c1']
    out = dict(rule='submission-p102-s4-i6-rule', meta=meta, identity_idt_vs_replay_s4=idt, gl_add_effect=gl_eff, arms={})
    for c, a in REV.items():
        out['arms'][c or 'sub'] = i6p(R, a)
    out['identity_sub_I6p_vs_p102_s4'] = (out['arms']['sub']['I6p'], s4)
    assert not any(idt.values()), f'own3d_nodv_q・sub_q の再生が replay_s4 と違う {idt}'
    assert abs(out['arms']['sub']['I6p'] - s4) < 1e-6, out['identity_sub_I6p_vs_p102_s4']
    I = {c: out['arms'][c or 'sub']['I6p'] for c in REV}
    d = {c: round(I[c] - I[''], 5) for c in COMP}
    # Shapley (I6p を「戻した部品の集合」の関数として、戻す利得の配分)
    def v(s):
        return I[''.join(x for x in COMP if x in s)] - I['']
    sh = {}
    for c in COMP:
        others = [x for x in COMP if x != c]
        t = 0.0
        for k in range(len(others) + 1):
            for sub in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(len(COMP) - k - 1) / math.factorial(len(COMP))
                t += w * (v(set(sub) | {c}) - v(set(sub)))
        sh[c] = round(t, 5)
    inter = {f'{a}{b}': round(I[''.join(x for x in COMP if x in (a, b))] - I[''] - d[a] - d[b], 5) for a, b in itertools.combinations(COMP, 2)}
    order = sorted(COMP, key=lambda c: (-d[c], COMP.index(c)))
    pos = [c for c in order if d[c] > 0]
    chosen, steps = None, []
    for k in (1, 2):
        if len(pos) < k:
            break
        s = ''.join(x for x in COMP if x in pos[:k])
        steps.append(dict(k=k, revert=s, I6p=I[s], ok=bool(I[s] >= LINE)))
        if I[s] >= LINE:
            chosen = s
            break
    if chosen is None:
        chosen = 'QDF'
        steps.append(dict(k=3, revert='QDF', I6p=I['QDF'], ok=None, note='k = 1, 2 で届かない → 3 個とも戻す'))
    out.update(I6p=I, d_single=d, shapley=sh, interaction_pair=inter, order=order, steps=steps, chosen_revert=chosen,
               chosen_arm=REV[chosen], line=LINE)
    print('[p102 s4i] I6p', json.dumps(I), flush=True)
    print('[p102 s4i] d', d, 'shapley', sh, 'inter', inter, flush=True)
    for c in REV:
        a = out['arms'][c or 'sub']
        print('  ', c or 'sub', a['I6p'], a['I6p_ci'], {k: (x['d'], x['touched']) for k, x in a['layers'].items()}, flush=True)
    print('[p102 s4i] 選んだ戻し', chosen, steps, flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
