"""PROP-059 の記述の集計 (判定に使わない): p059_parts.py の出力から、key でまとまる候補の数・list が変わる分子の数・ΔMRR@25 を panel 別に出す。

採点は p042_score.py と同じ (stereo 除去 + casmi.metric の key で重複除去・25 本、25 位の外は 0、ΔMRR の CI = paired_delta_ci 2,000 回)。
主 rdkit (2025.3.6) の metric_identity と casmi.metric (2026.3.3) の key の食い違いも数える (PROP-059 論点 2)。
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p059_desc.py \
         --run e180_all1572=data/processed/p059/local/e180_400,data/processed/p059/local/e180_rest1172 \
         --run mb116=data/processed/p059/local/mb116 --out experiments/evidence/p059-local
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok

WK = 'kroot/kaggle/working'
BASE, MF = 'A+p4+q1q2', 'A+p4+q1q2+mf'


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
        works = [os.path.join(ROOT, w, WK) for w in works.split(',')]
        V = pd.concat([pd.read_parquet(os.path.join(w, 'p059_variants.parquet')) for w in works])
        D = pd.concat([pd.read_parquet(os.path.join(w, 'p059_diag.parquet')) for w in works])
        metas = [json.load(open(os.path.join(w, 'p059_parts_meta.json'))) for w in works]
        assert all(m['identity_control']['n_mismatch'] == 0 for m in metas), 'identity control 不一致の再生がある'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        V = V[V.molecule_id.isin(tk)]
        D = D[D.molecule_id.isin(tk)].set_index('molecule_id')
        mids = sorted(tk)
        assert V.groupby('variant').molecule_id.nunique().eq(len(mids)).all(), '変種の分子数が正解と合わない'
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        L = {v: {m: keys_of(S[v][m]) for m in mids} for v in (BASE, MF)}
        R = {v: np.array([(L[v][m].index(tk[m]) + 1) if tk[m] in L[v][m] else 26 for m in mids]) for v in L}
        rr = {v: np.where(R[v] <= 25, 1.0 / R[v], 0.0) for v in R}
        d, (lo, hi) = paired_delta_ci(rr[BASE], rr[MF])    # MF − BASE
        up, down = int((R[MF] < R[BASE]).sum()), int((R[MF] > R[BASE]).sum())
        changed_final = np.array([L[MF][m] != L[BASE][m] for m in mids])
        changed_post = np.array([S[f'{MF}:post'][m] != S[f'{BASE}:post'][m] for m in mids])
        # 主 rdkit の metric_identity (cand_mi) と casmi.metric (2026.3.3) の key の食い違い
        n_c = n_dis = n_none_new = 0
        for m in mids:
            cs = [x for x in str(D.at[m, 'cands']).split(';') if x]
            ks = str(D.at[m, 'cand_mi']).split(';') if cs else []
            assert len(cs) == len(ks), m
            for c, k in zip(cs, ks):
                n_c += 1
                k2 = mk(c)
                n_none_new += int(k2 is None)
                n_dis += int((k or None) != k2)
        Dg = D.reindex(mids)
        has_e = Dg.n_e > 0
        summ[panel] = dict(
            n_mol=len(mids), n_mol_with_engine2=int(has_e.sum()),
            mrr25={BASE: float(rr[BASE].mean()), MF: float(rr[MF].mean())},
            delta_mrr25=float(d), delta_ci95=[float(lo), float(hi)], n_up=up, n_down=down,
            n_mol_fused_list_changed=int(Dg.fused_changed.fillna(False).astype(bool).sum()),
            n_mol_fused_top25_changed=int(Dg.fused25_changed.fillna(False).astype(bool).sum()),
            n_mol_final_top25_changed=int(changed_final.sum()), n_mol_post_changed=int(changed_post.sum()),
            n_mol_top1_changed=int(sum(L[MF][m][:1] != L[BASE][m][:1] for m in mids)),
            collapse=dict(  # key でまとまる候補 (旧では別の票だったもの)
                v_dup_metric=int(Dg.v_dup_mi.sum()), v_dup_oldkey=int(Dg.v_dup_sk.sum()),
                e_dup_metric=int(Dg.e_dup_mi.sum()), e_dup_oldkey=int(Dg.e_dup_sk.sum()),
                ve_join_metric=int(Dg.ve_join_mi.sum()), ve_join_oldkey=int(Dg.ve_join_old.sum()),
                n_mol_any_new_collapse=int(((Dg.v_dup_mi > Dg.v_dup_sk) | (Dg.e_dup_mi > Dg.e_dup_sk) | (Dg.ve_join_mi > Dg.ve_join_old)).sum()),
                v_key_none=int(Dg.v_none.sum()), e_key_none=int(Dg.e_none.sum()),
                n_v=int(Dg.n_v.sum()), n_e=int(Dg.n_e.sum())),
            rdkit_key_check=dict(n_cand=n_c, n_disagree_main2025_vs_metric2026=n_dis, n_none_metric2026=n_none_new),
            health={k: metas[i].get(k) for i in range(len(metas)) for k in ('p042_health', 'p059_health')} if len(metas) == 1 else
                   [{k: m.get(k) for k in ('p042_health', 'p059_health')} for m in metas],
            identity_control=[m['identity_control'] for m in metas])
        for i, m in enumerate(mids):
            per_mol.append(dict(panel=panel, molecule_id=m, rank_base=int(R[BASE][i]), rank_mf=int(R[MF][i]),
                                final_changed=bool(changed_final[i])))
        print(panel, json.dumps({k: v for k, v in summ[panel].items() if k not in ('health',)}, ensure_ascii=False), flush=True)
    json.dump(summ, open(os.path.join(a.out, 'desc_summary.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    pd.DataFrame(per_mol).to_csv(os.path.join(a.out, 'per_molecule.csv'), index=False)


if __name__ == '__main__':
    main()
