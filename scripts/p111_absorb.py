"""PROP-111 §7 の材料 (記述、判定には使わない): A の伝わり 0.257 (Δpost / Δe1) の吸われ方を分子ごとに分ける。.venv (CPU)。
- 分子ごとに e1 (capture の RR@25、e1_per_molecule.parquet) と post (段 4' の submission.csv、p085_score.Ranker = casmi.metric の key) を両腕で
- Δe1 − Δpost (吸われた量) = Σ(基準の下流の上げ = post − e1 の base) − Σ(新の下流の上げ = post − e1 の new) に分ける
- 新の e1 で 1 位なのに post で 1 位でない分子について、engine 2 の list (eng_lists.json、ranker に依らない) と PubChem の枠 (pc_lists.json) の正解の順位を数える
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p111_absorb.py
- (考察レビュー B2 で追記、absorb2.json) 新の下流の正味 (mean lift_n)・上限 mean(max(0, e1_n − post_n))・e1 が同じ分子の下流の損・
  e1 の 1 位が両腕で同じで片方の腕だけ post で落ちた分子数。分子ごとの表を data/processed/p111/judge/absorb_per_molecule.parquet (git 外) に
出力: experiments/evidence/p111-judge/absorb.json (初版、p111-absorb)・absorb2.json (B2、p111-absorb2)
"""
import json, os, sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p085_score as S85  # noqa: E402
import p111_judge as J  # noqa: E402

LANES = ('mm2a_0', 'mm2a_1', 'mm2a_2')


def load(arm, fname):
    out = {}
    for ln in LANES:
        w = os.path.join(J.RUNS, arm, ln, 'kroot/kaggle/working')
        ok, info = J.usable(os.path.join(J.RUNS, arm, ln))
        assert ok, (arm, ln, info)
        if fname == 'submission.csv':
            out.update(J.read_sub(os.path.join(J.RUNS, arm, ln)))
        else:
            d = json.load(open(os.path.join(w, fname)))
            out.update({str(k): v for k, v in d.items()})
    return out


def main():
    T = J.truth_all()
    E = pd.read_parquet(os.path.join(J.JD, 'e1_per_molecule.parquet'))
    E = E[E.panel == 'mm2a'].set_index('molecule_id')
    assert len(E) == 1180
    sub = {a: load(a, 'submission.csv') for a in ('base', 'new')}
    eng = {a: load(a, 'eng_lists.json') for a in ('base', 'new')}
    pc = load('base', 'pc_lists.json')
    ids = sorted(E.index)
    assert set(ids) == set(sub['base']) == set(sub['new']), 'A の分子がそろわない'
    # engine 2 の list は ranker に依らないはず (同一性の確認)
    eng_same = sum(eng['base'].get(m, {}).get('smiles') == eng['new'].get(m, {}).get('smiles') for m in ids)
    lists = [(m, S85.toks(sub[a][m])) for a in sub for m in ids]
    lists += [(m, list(eng['base'].get(m, {}).get('smiles') or [])[:25]) for m in ids]
    lists += [(m, list(pc.get(m, {}).get('pc') or [])[:25]) for m in ids]
    R = S85.Ranker(lists, T)
    rk = lambda m, l: R.rank(m, l)[0]
    rows = []
    for m in ids:
        rb, rn = rk(m, S85.toks(sub['base'][m])), rk(m, S85.toks(sub['new'][m]))
        r2 = rk(m, list(eng['base'].get(m, {}).get('smiles') or [])[:25])
        rp = rk(m, list(pc.get(m, {}).get('pc') or [])[:25])
        rows.append(dict(molecule_id=m, e1_b=E.at[m, 'rr25_dprime'], e1_n=E.at[m, 'rr25_new'], post_b=S85.rr(rb), post_n=S85.rr(rn),
                         rank_e2=r2, rank_pc=rp, cos_layer=E.at[m, 'cos_layer'], elem=E.at[m, 'elem']))
    D = pd.DataFrame(rows)
    D['de1'] = D.e1_n - D.e1_b; D['dpost'] = D.post_n - D.post_b
    D['lift_b'] = D.post_b - D.e1_b; D['lift_n'] = D.post_n - D.e1_n
    n = len(D)
    res = dict(n=n, eng2_same_across_arms=int(eng_same),
               mean=dict(e1_b=D.e1_b.mean(), e1_n=D.e1_n.mean(), post_b=D.post_b.mean(), post_n=D.post_n.mean(),
                         de1_25=D.de1.mean(), dpost=D.dpost.mean(), lift_b=D.lift_b.mean(), lift_n=D.lift_n.mean()))
    res['note'] = 'e1 は RR@25 (post と同じ尺度)。Δe1 − Δpost = lift_b − lift_n (lift = post − e1 = 下流の上げ)'
    up = D[D.de1 > 1e-12]; dn = D[D.de1 < -1e-12]; same = D[np.abs(D.de1) <= 1e-12]
    def grp(X):
        return dict(n=len(X), sum_de1=round(X.de1.sum() / n, 4), sum_dpost=round(X.dpost.sum() / n, 4),
                    absorbed=round((X.de1 - X.dpost).sum() / n, 4), from_base_lift=round(X.lift_b.sum() / n, 4),
                    from_new_drop=round(-X.lift_n.sum() / n, 4),
                    post_up=int((X.dpost > 1e-12).sum()), post_same=int((np.abs(X.dpost) <= 1e-12).sum()), post_down=int((X.dpost < -1e-12).sum()))
    res['by_e1_move'] = dict(e1_up=grp(up), e1_down=grp(dn), e1_same=grp(same))
    # e1 で上がった分子の吸われ方の型 (排他的、上から順に)
    def kind(r):
        if r.dpost >= r.de1 - 1e-12:
            return 'kept'                              # 得がそのまま post に (以上)
        if r.post_b >= r.e1_n - 1e-12:
            return 'base_downstream_already'           # 基準の下流が既に新の e1 の水準まで上げていた (重なり)
        if r.post_n < r.e1_n - 1e-12:
            return 'new_downstream_demotes'            # 新の e1 の順位を下流が下げた
        return 'other'
    up = up.assign(kind=up.apply(kind, axis=1))
    res['e1_up_kinds'] = {k: dict(n=int(len(g)), absorbed=round(float((g.de1 - g.dpost).sum() / n), 4)) for k, g in up.groupby('kind')}
    # 新の e1 で 1 位なのに post で 1 位でない分子: 下流の何が上に来たか (engine 2・枠の正解の順位)
    lost1 = D[(D.e1_n > 1 - 1e-12) & (D.post_n < 1 - 1e-12)]
    kept1 = D[(D.e1_n > 1 - 1e-12) & (D.post_n > 1 - 1e-12)]
    def e2(X):
        r = X.rank_e2
        return dict(n=len(X), e2_rank1=int((r == 1).sum()), e2_in25_not1=int(((r > 1) & r.notna()).sum()), e2_absent=int(r.isna().sum()),
                    pc_in25=int(X.rank_pc.notna().sum()), post_n_mean=round(float(X.post_n.mean()), 3) if len(X) else None,
                    in_base_too=int((X.e1_b > 1 - 1e-12).sum()))
    res['new_e1_top1'] = dict(lost_in_post=e2(lost1), kept_in_post=e2(kept1))
    base_lost1 = D[(D.e1_b > 1 - 1e-12) & (D.post_b < 1 - 1e-12)]
    res['base_e1_top1_lost_in_post'] = e2(base_lost1)
    # 層 (cos) ごとの伝わり
    res['by_cos'] = {k: dict(n=len(g), de1=round(g.de1.mean(), 4), dpost=round(g.dpost.mean(), 4),
                             ratio=round(g.dpost.mean() / g.de1.mean(), 3) if abs(g.de1.mean()) > 1e-9 else None)
                     for k, g in D.groupby('cos_layer')}
    res['by_elem'] = {k: dict(n=len(g), de1=round(g.de1.mean(), 4), dpost=round(g.dpost.mean(), 4),
                              ratio=round(g.dpost.mean() / g.de1.mean(), 3) if abs(g.de1.mean()) > 1e-9 else None)
                      for k, g in D.groupby('elem')}
    assert res['by_e1_move']['e1_up']['n'] > 0 and D.post_n.sum() > 0, '採点が空'
    J._ev('absorb.json', res)
    D.to_parquet(os.path.join(J.JD, 'absorb_per_molecule.parquet'), index=False)
    # ---- B2 (考察レビュー) ----
    eps = 1e-12
    same = np.abs(D.de1) <= eps
    t1b, t1n = D.e1_b > 1 - eps, D.e1_n > 1 - eps
    p1b, p1n = D.post_b > 1 - eps, D.post_n > 1 - eps
    r2 = dict(n=n, note='e1 は RR@25。lift = post − e1 (下流の上げ)。上限 = 新の下流が e1 より下げた分を全部戻した時の得 (下流を e1 の順に従わせる oracle)')
    r2['lift'] = dict(base=round(float(D.lift_b.mean()), 4), new=round(float(D.lift_n.mean()), 4),
                      new_pos=round(float(D.lift_n.clip(lower=0).mean()), 4), new_neg=round(float(D.lift_n.clip(upper=0).mean()), 4))
    r2['oracle_upper'] = dict(all=round(float((D.e1_n - D.post_n).clip(lower=0).mean()), 4),
                              e1_up=round(float((D.e1_n - D.post_n).clip(lower=0)[D.de1 > eps].sum() / n), 4),
                              e1_same=round(float((D.e1_n - D.post_n).clip(lower=0)[same].sum() / n), 4),
                              e1_down=round(float((D.e1_n - D.post_n).clip(lower=0)[D.de1 < -eps].sum() / n), 4),
                              n_mol=int(((D.e1_n - D.post_n) > eps).sum()))
    S = D[same]
    r2['e1_same'] = dict(n=int(len(S)), dpost=round(float(S.dpost.sum() / n), 4), post_down=int((S.dpost < -eps).sum()), post_up=int((S.dpost > eps).sum()),
                         loss=round(float(S.dpost.clip(upper=0).sum() / n), 4), gain=round(float(S.dpost.clip(lower=0).sum() / n), 4))
    r2['top1_both_e1'] = dict(n=int((t1b & t1n).sum()), both_post1=int((t1b & t1n & p1b & p1n).sum()),
                              only_new_lost=int((t1b & t1n & p1b & ~p1n).sum()), only_base_lost=int((t1b & t1n & ~p1b & p1n).sum()),
                              both_lost=int((t1b & t1n & ~p1b & ~p1n).sum()))
    r2['new_e1_top1_lost_in_post'] = dict(n=int((t1n & ~p1n).sum()), base_e1_top1=int((t1n & ~p1n & t1b).sum()),
                                          of_which_base_post_top1=int((t1n & ~p1n & t1b & p1b).sum()))
    J._ev('absorb2.json', r2)
    print(json.dumps(r2, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
