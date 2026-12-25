"""PROP-060 の記述の集計 (判定に使わない): p060_parts.py の出力から、fraggap の対象分子数・最終 list が変わる分子数・ΔMRR@25 を panel 別・層別に出す。

採点は p059_desc.py と同じ (stereo 除去 + casmi.metric の key で重複除去・25 本、25 位の外は 0、ΔMRR の CI = paired_delta_ci)。
層: 対象 (GL なし ∧ 有限の ICE なし) / 非対象、対象の adduct の組 (負イオンだけ・[M-H2O+H]+ だけ・[M+NH4]+ を含む・その他)。
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p060_desc.py \
         --run e180_all1572=data/processed/p060/local/e180_400,data/processed/p060/local/e180_rest1172 \
         --run mb116=data/processed/p060/local/mb116 --out experiments/evidence/p060-local
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok

BASE, FG = 'base', 'fg'


def stratum(adducts):
    s = set(adducts.split('|'))
    if all(a.endswith('-') for a in s):
        return 'neg_only'
    if '[M+NH4]+' in s:
        return 'has_NH4'
    if s == {'[M-H2O+H]+'}:
        return 'H2O_only'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='panel=work[,work...]')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert rdkit_version_ok()
    os.makedirs(a.out, exist_ok=True)
    kc = {}

    def mk(g):
        if g not in kc:
            kc[g] = metric_key(g)
        return kc[g]

    def keys_of(s):
        return [mk(g) for g in dedupe_candidates([x for x in str(s).split(';') if x and x != 'CCO'], 25)]

    summ, per_mol = {}, []
    for spec in a.run:
        panel, works = spec.split('=')
        works = [os.path.join(ROOT, w) for w in works.split(',')]
        V = pd.concat([pd.read_parquet(os.path.join(w, 'p060_variants.parquet')) for w in works])
        D = pd.concat([pd.read_parquet(os.path.join(w, 'p060_diag.parquet')) for w in works]).set_index('molecule_id')
        metas = [json.load(open(os.path.join(w, 'p060_parts_meta.json'))) for w in works]
        assert all(v['n_mismatch'] == 0 for m in metas for v in m['identity_control'].values()), 'identity control 不一致の再生がある'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        V = V[V.molecule_id.isin(tk)]
        mids = sorted(tk)
        assert V.groupby('variant').molecule_id.nunique().eq(len(mids)).all(), '変種の分子数が正解と合わない'
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        L = {v: {m: keys_of(S[f'{v}:post'][m]) for m in mids} for v in (BASE, FG)}
        R = {v: np.array([(L[v][m].index(tk[m]) + 1) if tk[m] in L[v][m] else 26 for m in mids]) for v in L}
        rr = {v: np.where(R[v] <= 25, 1.0 / R[v], 0.0) for v in R}
        Dg = D.reindex(mids)
        tgt = Dg.target.values.astype(bool)
        strata = np.array([stratum(x) if t else 'non_target' for x, t in zip(Dg.adducts.values, tgt)])

        def block(mask):
            n = int(mask.sum())
            if n == 0:
                return dict(n_mol=0)
            d, (lo, hi) = paired_delta_ci(rr[BASE][mask], rr[FG][mask])
            return dict(n_mol=n, mrr25_base=float(rr[BASE][mask].mean()), mrr25_fg=float(rr[FG][mask].mean()),
                        delta=float(d), ci95=[float(lo), float(hi)], sum_drr=float((rr[FG][mask] - rr[BASE][mask]).sum()),
                        n_up=int((R[FG][mask] < R[BASE][mask]).sum()), n_down=int((R[FG][mask] > R[BASE][mask]).sum()),
                        n_truth_in25_base=int((R[BASE][mask] <= 25).sum()),
                        n_final_changed=int(sum(L[FG][m] != L[BASE][m] for m, k in zip(mids, mask) if k)),
                        n_top1_changed=int(sum(L[FG][m][:1] != L[BASE][m][:1] for m, k in zip(mids, mask) if k)))

        allm = np.ones(len(mids), bool)
        summ[panel] = dict(all=block(allm), target=block(tgt), non_target=block(~tgt),
                           strata={s: block(strata == s) for s in sorted(set(strata))},
                           target_with_group2=int((tgt & (Dg.base25_max_formula_group.values >= 2)).sum()),
                           health=[m.get('p060_health') for m in metas], identity_control=[m['identity_control'] for m in metas],
                           timing=[m['_run']['timing'] for m in metas])
        for i, m in enumerate(mids):
            per_mol.append(dict(panel=panel, molecule_id=m, stratum=strata[i], target=bool(tgt[i]),
                                rank_base=int(R[BASE][i]), rank_fg=int(R[FG][i]), final_changed=L[FG][m] != L[BASE][m]))
        print(panel, json.dumps({k: v for k, v in summ[panel].items() if k in ('all', 'target', 'non_target', 'strata')}), flush=True)
    json.dump(summ, open(os.path.join(a.out, 'desc_summary.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    pd.DataFrame(per_mol).to_csv(os.path.join(a.out, 'per_molecule.csv'), index=False)


if __name__ == '__main__':
    main()
