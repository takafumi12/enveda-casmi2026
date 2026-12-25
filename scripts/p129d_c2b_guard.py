"""PROP-129 段 4 の D の LB の考察 (記述、.venv・CPU 数分): C2b で守りが C の正しい 1 位を e1 の 1 位で上書きする回数を、D の LB の実物の list で
D+守り (θ 0.8507) − D と δ_J+守り (θ 1.890) − δ_J の両腕で数える ([[guard-overwrite-count-per-arm]]、p129_c2b_guard.py の型)。行・判定・θ・帯は変えない。

  list : D の smoke の NB の同じ run の 4 list (p129/lists.json の on = D+守り・off = D、p128/lists.json の on = δ_J+守り・off = δ_J)、
         e180_400・rest_0〜2 の layer = C2b の分子 (p129d_band.nb_lane と同じ作り、submission = D+守りを assert)
  発火 : on の 1 位 ≠ off の 1 位 (metric key)。数は p129_c2b_guard.count のまま
出力: experiments/evidence/p129d-web-check/c2b_guard.json (集計だけ、分子 id は書かない)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p129d_c2b_guard.py
"""
import json, os, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import pandas as pd  # noqa: E402
import p129d_band as BD  # noqa: E402
import p129_c2b_guard as G  # noqa: E402
import p128_fit as Q  # noqa: E402

PR = BD.PR
OUT = os.path.join(ROOT, 'experiments/evidence/p129d-web-check/c2b_guard.json')


def top1_keys(lane):
    Wd = os.path.join(BD.SM_D, lane, 'kroot/kaggle/working')
    L9 = json.load(open(os.path.join(Wd, 'p129/lists.json')))
    L8 = json.load(open(os.path.join(Wd, 'p128/lists.json')))
    BD.mk_fill([x[0] for v in (L9['on'], L9['off'], L8['on'], L8['off']) for x in v.values() if x])
    out = {}
    for nm, Lx in (('Dg', L9['on']), ('D', L9['off']), ('Cg', L8['on']), ('C', L8['off'])):
        k = {str(m): (BD.MK.get(x[0]) if x else None) for m, x in Lx.items()}
        assert all(v is not None for v in k.values()), (lane, nm, '1 位の metric key が無い')
        out[nm] = k
    return out, L8


def main():
    S2 = pd.read_parquet(os.path.join(PR, 'p129/s2/s2_per_mol.parquet')); S2['molecule_id'] = S2.molecule_id.astype(str)
    layer = {l: S2[S2.lane == l].set_index('molecule_id').layer.to_dict() for l in BD.C2B_LANES}
    reach = {l: S2[S2.lane == l].set_index('molecule_id').reach.to_dict() for l in BD.C2B_LANES}
    parts = []
    for l in BD.C2B_LANES:
        F = pd.read_parquet(os.path.join(BD.FEAT9, f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'y']); F['molecule_id'] = F.molecule_id.astype(str)
        pm, dsub = BD.nb_lane(l, BD.SM_D, BD.SM_129, layer, {l: Q.half_of(F)})
        assert dsub < 1e-12, (l, 'submission ≠ D+守り')
        tk, _ = top1_keys(l)
        pm['reach'] = pm.molecule_id.map(reach[l])
        for nm in ('Dg', 'D', 'Cg', 'C'):
            pm[f't1_{nm}'] = pm.molecule_id.map(tk[nm])
        assert pm[[f't1_{n}' for n in ('Dg', 'D', 'Cg', 'C')]].notna().all().all(), (l, '1 位の欠け')
        trp = pd.read_parquet(os.path.join(json.load(open(os.path.join(BD.SM_D, l, 'run.json')))['comp'], 'truth.parquet'))
        truth = {str(m): BD.MK.get(s) for m, s in zip(trp.molecule_id, trp.smiles)}
        pm['C'] = [1.0 if t1 == truth[m] else 0.0 for m, t1 in zip(pm.molecule_id, pm.t1_C)]
        parts.append(pm)
    c2b = pd.concat(parts); c2b = c2b[c2b.layer == 'C2b']
    assert len(c2b) == 1527 and not c2b.duplicated(['molecule_id']).any(), len(c2b)
    # count は off の列の値 == 1.0 を 1 位の正解と読む。D (off) の RR は nb_lane にあり、C (off) は 1 位の正誤 (1.0/0.0) を上で作った
    sets = {'all': c2b, 'reach': c2b[c2b.reach.astype(bool)], 'read_h1': c2b[c2b.h == 1], 'select_h0': c2b[c2b.h == 0]}
    res = dict(prop='PROP-129', id='p129d (段 4 の LB の考察、記述)', note='C2b の守りの上書きを D の LB の実物の list で数える。行・判定・帯は変えない',
               arms=dict(D='D+守り (θ 0.8507) − D', C='δ_J+守り (θ 1.890) − δ_J'), by_set={})
    for sn, X in sets.items():
        a, b = G.count(X, 'Dg', 'D'), G.count(X, 'Cg', 'C')
        res['by_set'][sn] = dict(D=a, C=b, diff_loss=a['overwrite_loss'] - b['overwrite_loss'], diff_gain=a['overwrite_gain'] - b['overwrite_gain'])
    a1, r1 = (c2b.Dg == 1.0), (c2b.Cg == 1.0)
    res['flips_Dg_vs_Cg'] = dict(gained_top1=int((a1 & ~r1).sum()), lost_top1=int((~a1 & r1).sum()))
    fl = json.load(open(os.path.join(ROOT, 'experiments/evidence/submission-p129d-rule/band.json')))['bands']['vs_Cg']['top1_flips']['C2b']
    assert fl['gained_top1'] == res['flips_Dg_vs_Cg']['gained_top1'] and fl['lost_top1'] == res['flips_Dg_vs_Cg']['lost_top1'], (fl, res['flips_Dg_vs_Cg'])
    c1, d1 = (c2b.D == 1.0), (c2b.C == 1.0)
    res['flips_D_vs_C_noguard'] = dict(gained_top1=int((c1 & ~d1).sum()), lost_top1=int((~c1 & d1).sum()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p129d c2b_guard]', json.dumps({k: dict(D=(v['D']['n_fire'], v['D']['overwrite_loss'], v['D']['overwrite_gain']),
                                                   C=(v['C']['n_fire'], v['C']['overwrite_loss'], v['C']['overwrite_gain'])) for k, v in res['by_set'].items()}),
          json.dumps(res['flips_Dg_vs_Cg']), json.dumps(res['flips_D_vs_C_noguard']), flush=True)


if __name__ == '__main__':
    main()
