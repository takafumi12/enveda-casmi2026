"""PROP-130 考察レビュー 2 巡目の反映 (p130-b1b、記述、.venv・CPU、学び直しなし)。p130_b1.py の rkv.pkl と ranks.pkl から。
  (1) B2′: cap_vs_base.json (01:44 に rkv.pkl から手で出した表) を作り直すコード。既存の値と一致を assert し、J-c1np の値と CI を足す
  (2) R3′: 回復率 (1 − δ_J−δ の介入後 / 介入前) の CI。分子の塊の bootstrap で base と介入の引きを共有する (paired)。
      点は b1.json の intervention.*.recovery と一致を assert。読みは b1_rule.json の点の線のまま (CI では読み替えない)
  (3) R4′: J-c1np の δ_J − δ の base・cap・drop と δ 自身の cap − base に CI
出力: experiments/evidence/p130-b1/b1b.json
usage: (cwd = worktree) scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p130_b1b.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_fit as J0  # noqa: E402
import p119_score as PS  # noqa: E402
import p127_r1 as R1  # noqa: E402

PR = J0.F8.P.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-b1')
rr = J0.FT_rr
CELLS5 = ('D3', 'C1', 'C2a', 'C2b', 'jnp_c1')


def main():
    K = pickle.load(open(os.path.join(PR, 'p130/pred/ranks.pkl'), 'rb'))
    rk, seeds = K['rk'], K['seeds']
    V = pickle.load(open(os.path.join(PR, 'p130/b1/rkv.pkl'), 'rb'))
    RKV = V['RKV']
    b1 = json.load(open(os.path.join(EV, 'b1.json')))
    cvb_old = json.load(open(os.path.join(EV, 'cap_vs_base.json')))
    S1 = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet')); S1['molecule_id'] = S1.molecule_id.astype(str)
    key9 = list(zip(S1.lane, S1.molecule_id))
    mids = K['mids']['j_c1np']
    assert len(mids) > 0 and len(RKV) > 0

    def getter(nm, a):
        if nm == 'base':
            return lambda sd, k: rk[(a, sd)].get(k, 0)
        return lambda sd, k: RKV[(nm, a, sd)].get(k, 0)

    JC = pd.DataFrame(dict(molecule_id=mids))
    for nm in ('base', 'cap', 'drop'):
        for a in ('delta', 'delta_J'):
            g = getter(nm, a)
            S1[f'{nm}_{a}'] = np.array([rr([g(sd, k) for k in key9]) for sd in seeds]).mean(0)
            JC[f'{nm}_{a}'] = np.array([rr([g(sd, ('j_c1np', m)) for m in mids]) for sd in seeds]).mean(0)
    assert S1[['base_delta', 'cap_delta', 'base_delta_J']].abs().sum().min() > 0, '順位が全部 0'
    clm = R1.j_clusters('j_c1np', mids)[0]
    JC['cl'] = JC.molecule_id.map(lambda m: clm[m])
    assert JC.cl.notna().all() and JC.cl.nunique() > 50, JC.cl.nunique()

    def cell(X, c, col):   # p119_score.contrast と同じ引き (塊・NB・SEED)
        return PS._J.boot_cell_v119(X, c, col, PS.CELLS, PS.NB, PS.SEED, PS.MP.Boot)

    res = dict(prop='PROP-130', stage='p130-b1b', note='rkv.pkl・ranks.pkl から (学び直しなし)。CI は分子の塊の bootstrap、τ なし')

    # ---- (1) cap_vs_base の作り直し + J-c1np
    pairs = {'cap_delta-base_delta': ('cap_delta', 'base_delta'), 'drop_delta-base_delta': ('drop_delta', 'base_delta'),
             'cap_delta_J-base_delta': ('cap_delta_J', 'base_delta'), 'cap_delta_J-base_delta_J': ('cap_delta_J', 'base_delta_J'),
             'drop_delta_J-base_delta_J': ('drop_delta_J', 'base_delta_J')}
    cvb = {}
    for nm, (a, b) in pairs.items():
        c = PS.contrast(S1, a, b)
        cvb[nm] = {k: [round(c[k]['d'], 4), round(c[k]['lo'], 4), round(c[k]['hi'], 4)] for k in CELLS5}
        if nm in cvb_old:
            for k in CELLS5:
                assert np.allclose(cvb[nm][k], cvb_old[nm][k], atol=1.5e-4), (nm, k, cvb[nm][k], cvb_old[nm][k])
        d = (JC[a] - JC[b]).values
        bci = R1.Boot(JC.cl.astype(str).values, 20261106).mean(d)
        cvb[nm]['j_c1np'] = [round(float(d.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bci, [2.5, 97.5])]
    res['cap_vs_base'] = cvb
    res['cap_vs_base_identity'] = 'cap_vs_base.json の 4 対 × 5 cell と ±1.5e-4 で一致 (丸めの分)'

    # ---- (2) 回復率の CI (paired)
    for nm in ('base', 'cap', 'drop'):
        S1[f'_d_{nm}'] = S1[f'{nm}_delta_J'] - S1[f'{nm}_delta']
    rec = {}
    for nm in ('cap', 'drop'):
        rec[nm] = {}
        for c in ('C1', 'jnp_c1'):
            bb, sb = cell(S1, c, '_d_base')
            bi, si = cell(S1, c, f'_d_{nm}')
            pt = 1 - si['d'] / sb['d']
            assert abs(pt - b1['intervention'][nm]['recovery'][c]) < 1e-9, (nm, c, pt)
            r = 1 - bi / bb
            rec[nm][c] = dict(point=float(pt), ci=[float(x) for x in np.percentile(r, [2.5, 97.5])],
                              p_ge_half=float((r >= 0.5).mean()), p_ge_third=float((r >= 1 / 3).mean()))
    res['recovery_ci'] = rec
    res['recovery_note'] = 'paired (base と介入で同じ塊の引き)。読みは b1_rule.json の点の線のまま (reading=partial)'

    # ---- (3) J-c1np の δ_J − δ
    jt = {}
    for nm in ('base', 'cap', 'drop'):
        d = (JC[f'{nm}_delta_J'] - JC[f'{nm}_delta']).values
        bci = R1.Boot(JC.cl.astype(str).values, 20261106).mean(d)
        jt[nm] = [round(float(d.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bci, [2.5, 97.5])]
        assert abs(d.mean() - b1['intervention'][nm]['j_c1np']) < 1e-9, (nm, d.mean())
    res['j_c1np_dJ_minus_d'] = jt
    res['n_j_c1np'] = int(len(mids)); res['n_cl_j_c1np'] = int(JC.cl.nunique())
    json.dump(res, open(os.path.join(EV, 'b1b.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(dict(rec=rec, jt=jt, jc1np_cvb={k: v['j_c1np'] for k, v in cvb.items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
