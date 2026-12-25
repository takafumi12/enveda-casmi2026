"""PROP-107 考察: gate8 の損 (正解 = pc₀ の分子) の経路を段ごとに数える (記述、判定に使わない)。
c19 の rerank_multi は同じ式の群の中で z(融合の点) + 1.0·z(GL) [+ z(ICE)] で並べ替え、群の位置に戻す。
群の z は群の中の点の散らばりで決まるので、門が pc₀ の融合の点を 1/4 → 1/5 に下げたとき c19 で戻れるかは
「群の大きさ」と「pc₀ の z」で決まる (2 員の群なら z は ±0.707 で点の差に依らず、lam 1.0 の GL と同点 → 元の順)。
入力: data/processed/p107/replay_d/ (p107_replay_d.py の出力)、data/processed/p107/score/gate8_types.parquet (p107_score.py)
出力: experiments/evidence/p107-s0-judge/loss_mech.json (集計だけ)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p107_loss_mech.py
"""
import json, math, os, sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import p105_score as S105  # noqa: E402
import p107_score as S107  # noqa: E402

OUT = os.path.join(ROOT, 'experiments/evidence/p107-s0-judge/loss_mech.json')
TOPN = 60


def form(s, memo={}):
    if s not in memo:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        m = Chem.MolFromSmiles(s)
        memo[s] = CalcMolFormula(m) if m is not None else s
    return memo[s]


def zs(xs):
    n = len(xs)
    if n < 2:
        return [0.0] * n
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return [(x - mu) / sd if sd > 0 else 0.0 for x in xs]


def group_info(Rk, rrf_list, sc, tk):
    """融合の list (点の降順) の上位 TOPN で、正解 (= pc₀) の式の群: 大きさ・群の中の順・z・群の 1 位との点の差"""
    seen, rows = set(), []
    for s in rrf_list:
        k = Rk.K.get(s, '~' + s) if s in Rk.K else '~' + s
        if k is None or k in seen:
            continue
        seen.add(k); rows.append((k, s, sc[s]))
        if len(rows) == TOPN:
            break
    ti = next((i for i, (k, _, _) in enumerate(rows) if k == tk), None)
    if ti is None:
        return None
    f = form(rows[ti][1])
    g = [(i, r) for i, r in enumerate(rows) if form(r[1]) == f]
    z = zs([r[2] for _, r in g])
    j = [i for i, _ in g].index(ti)
    return dict(pos=ti + 1, gsize=len(g), gpos=j + 1, z=z[j], gap_top=g[0][1][2] - rows[ti][2])


def summarize(rows):
    df = pd.DataFrame(rows)
    out = dict(n=len(df))
    if not len(df):
        return out
    for a in ('base', 'gate8'):
        for st in ('rrf', 'c19', 'post'):
            out[f'{a}_{st}_rank'] = dict(sorted(Counter(df[f'{a}_{st}'].map(lambda r: 'none' if r is None or (isinstance(r, float) and math.isnan(r)) else (str(int(r)) if r <= 3 else '4+'))).items()))
    for a in ('base', 'gate8'):
        out[f'gsize_{a}'] = dict(sorted(Counter(df[f'gsize_{a}'].map(lambda g: str(int(g)) if g <= 4 else '5+')).items()))
    out['z_base_median'] = round(float(df.z_base.median()), 3)
    out['z_gate8_median'] = round(float(df.z_gate8.median()), 3)
    out['gpos_base'] = dict(sorted(Counter(df.gpos_base.astype(int).astype(str)).items()))
    out['gpos_gate8'] = dict(sorted(Counter(df.gpos_gate8.astype(int).astype(str)).items()))
    out['e1top_same_formula'] = int(df.e1top_same_formula.sum())
    out['sum_d_post'] = round(float(df.d_post.sum()), 3)
    return out


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = S105.truth()
    TY = pd.read_parquet(os.path.join(S107.MAIN, 'processed/p107/score/gate8_types.parquet'))
    res = {}
    for pn in ('rest1172', 'e180_400'):
        L, metas, eng, mids = S107.load_panel(pn)
        tgt = TY[(TY.panel == pn) & (TY.type == 'truth_pc0')]
        assert len(tgt) > 0, f'{pn}: truth_pc0 が 0 件'
        ms = list(tgt.molecule_id)
        import pickle
        FS = {}
        for r in S107.RUNS[pn]:
            for a in ('base', 'gate8'):
                FS.setdefault(a, {}).update({str(m): v for m, v in pickle.load(open(os.path.join(S107.RP, r, f'fsc_{a}.pkl'), 'rb')).items()})
        lists = [(m, L[(a, s)].get(m, [])) for a in ('base', 'gate8') for s in ('v4', 'rrf', 'c19', 'post') for m in ms]
        Rk = S85.Ranker(lists, T)
        rows = []
        for _, t in tgt.iterrows():
            m = t.molecule_id; tk = T[m][0]
            row = dict(molecule_id=m, d_post=float(t.d_post))
            for a in ('base', 'gate8'):
                for st in ('rrf', 'c19', 'post'):
                    row[f'{a}_{st}'] = Rk.rank(m, L[(a, st)].get(m, []))[0]
                gi = group_info(Rk, L[(a, 'rrf')][m], FS[a][m], tk)
                assert gi is not None, f'{pn} {m} {a}: 正解が融合の上位 {TOPN} に居ない (pc₀ のはず)'
                for k, v in gi.items():
                    row[f'{k}_{a}'] = v
            v4 = S107.keyed(Rk, L[('base', 'v4')][m], 2)
            row['e1top_same_formula'] = bool(len(v4) > 1 and form(v4[1][1]) == form(v4[0][1]))
            rows.append(row)
        df = pd.DataFrame(rows)
        loss, same = df[df.d_post < 0], df[df.d_post == 0]
        res[pn] = dict(loss=summarize(loss.to_dict('records')), unchanged=summarize(same.to_dict('records')),
                       loss_base_c19_restored=int(((loss.base_rrf != 1) & (loss.base_c19 == 1)).sum()),
                       loss_gate8_c19_restored=int(((loss.gate8_rrf != 1) & (loss.gate8_c19 == 1)).sum()),
                       loss_gsize2=int((loss.gsize_base == 2).sum()),
                       unchanged_base_post1=int((same.base_post == 1).sum()))
        print(pn, json.dumps(res[pn], ensure_ascii=False))
    # S7: 門を通った分子全体のうち pc₀ が engine 2 の list に居る数 (gate8_types の pc0_eng が非欠測)
    res['gated_pc0_in_eng'] = {pn: dict(gated=int((TY.panel == pn).sum()), pc0_in_eng=int(TY[TY.panel == pn].pc0_eng.notna().sum()),
                                        truth_pc0_pc0_in_eng=int(TY[(TY.panel == pn) & (TY.type == 'truth_pc0')].pc0_eng.notna().sum()))
                               for pn in sorted(TY.panel.unique())}
    print('gated_pc0_in_eng', json.dumps(res['gated_pc0_in_eng'], ensure_ascii=False))
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print('書いた', OUT)


if __name__ == '__main__':
    main()
