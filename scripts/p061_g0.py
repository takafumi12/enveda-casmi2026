"""PROP-061 gate 0: GLACIER の [M+Na]+ の扱い 3 案 (H = [M+H]+ だけ (今) / A = H と Na の等重み平均 / B = 落とし込み) を同じ物差しで比べる。

段 (どれも CPU、.venv):
  --stage j     自前 J (J-alt・J-np)。PROP-003 の保存済みの点 (sims_spec の main、自前 cosine 定義) を spectrum の adduct で分け、
                A v2 の上位 25 (cand_table の in_rerank、基準の点 a_score) を本線の cell 19 と同じ分岐で並べ替える:
                  GL の点が 1 つでもある → gl_fuse.rerank_multi(…, [{}, GL], [1, 1]) (CELL19_ICE False、ICE は消える)
                  無い → ice_fuse.rerank(…, ICE, lam 1.0) (q1)。ICE の点 = [M+H]+ と [M+Na]+ の spectrum の平均 (ICE は両方を受ける)
                arm の GL の点: H = [M+H]+ の spectrum の平均 / A = [M+H]+ と [M+Na]+ の spectrum の平均 / B = [M+H]+ があれば H、無ければ Na
                記述の arm: base (並べ替えなし)・Na専用分子で ICE+GL (B2、rerank_multi([ICE, GL]))・両方分子の H を隠した模擬 (H を隠すと ICE も Na だけ)
  --stage e180  攻めの再生 (scripts/p061_e180.py の出力) を casmi.metric の key で採点
  --stage judge p061-prereg の規則を当てて verdict を出す
RR は自然被覆 (正解が上位 25 に無ければ 0)。J の正解の同一性は cand_table の is_truth (key は pool の casmi.metric key)。
出力: experiments/evidence/p061-g0/
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p061_g0.py --stage j
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
A = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets')
sys.path.append(os.path.join(A, 'casmi26-iceberg'))
sys.path.append(os.path.join(A, 'casmi26-glacier'))
import fuse as ice_fuse  # noqa: E402  (本線の Dataset の関数そのもの)
import gl_fuse  # noqa: E402
from casmi.metric import paired_delta_ci  # noqa: E402

P3 = os.path.join(ROOT, 'data/processed/p003')
EV = os.path.join(ROOT, 'experiments/evidence/p061-g0')
H, NA = '[M+H]+', '[M+Na]+'
ARMS = ['H', 'A', 'B']
# test 型の層の重み: J-np (test 型の本数抽出、split_v2 panel_spectra) で 両方分子 33/250・Na 専用分子 9/250 (p061-prereg に記録)
W_TEST = {'both': 33 / 250, 'na_only': 9 / 250}


def cell19(smis, base, forms, ice, gl):
    """本線 cell 19 の分岐 (CELL19_ICE False、q1): 返り値は並べ替えた添字。"""
    keys = list(smis)
    if gl and any(v is not None for v in gl.values()):
        return gl_fuse.rerank_multi(smis, keys, base, forms, [{}, gl], [1.0, 1.0], top_n=len(smis))
    if ice:
        return ice_fuse.rerank(smis, keys, base, forms, ice, lam=1.0, top_n=len(smis))
    return list(range(len(smis)))


def mean_dict(sims, rows):
    """{smiles: 平均 (rows の spectrum で、NaN を除く) | None}。"""
    g = sims[sims.row.isin(rows)].groupby('smiles').sim.apply(lambda s: s[np.isfinite(s)].mean() if np.isfinite(s).any() else None)
    return {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in g.items()}


def stage_j():
    cand = pd.read_parquet(os.path.join(P3, 'cand_table.parquet'))
    st = pd.read_parquet(os.path.join(P3, 'spectra_table.parquet'))
    ss = pd.read_parquet(os.path.join(P3, 'sims_spec.parquet'))
    mm = pd.read_parquet(os.path.join(P3, 'mol_msg.parquet')).set_index('qid')
    ss = ss[ss.variant == 'main']
    st = st[st.covered & (st.ionization_mode == 'positive')]
    adq = st.groupby('qid').adduct.agg(set)
    qids = [q for q, s in adq.items() if NA in s]
    assert len(qids) > 100, f'Na を持つ分子が少なすぎる ({len(qids)}): 読み込みの誤り?'
    rows = []
    for q in qids:
        c = cand[(cand.qid == q) & cand.in_rerank].sort_values('a_pos')
        assert len(c) > 0, q
        smis, base, forms = c.smiles.tolist(), c.a_score.astype(float).tolist(), c.formula.tolist()
        truth_i = [i for i, t in enumerate(c.is_truth) if t]
        sq = ss[ss.qid == q].merge(c[['pidx', 'smiles']], on='pidx')
        rs = st[st.qid == q]
        rH, rN = rs[rs.adduct == H].row.tolist(), rs[rs.adduct == NA].row.tolist()
        gl_s, ice_s = sq[sq.model == 'gl'], sq[sq.model == 'ice']
        assert len(gl_s) and len(ice_s), f'{q}: 点が 0 件'
        glH, glN, glHN = mean_dict(gl_s, rH), mean_dict(gl_s, rN), mean_dict(gl_s, rH + rN)
        iceHN, iceN = mean_dict(ice_s, rH + rN), mean_dict(ice_s, rN)
        has_h = len(rH) > 0
        gls = {'H': glH if has_h else {}, 'A': glHN, 'B': glH if has_h else glN}
        rec = dict(qid=q, panel=q.split(':')[0], layer='both' if has_h else 'na_only', in_msg=bool(mm.at[q, 'in_msg']),
                   nn_band=str(mm.at[q, 'nn_band']), n_h=len(rH), n_na=len(rN), n_list=len(smis), truth_in25=bool(truth_i),
                   n_gl_na_finite=sum(v is not None for v in glN.values()))

        def rr(order):
            if not truth_i:
                return 0.0
            pos = order.index(truth_i[0]) + 1
            return 1.0 / pos if pos <= 25 else 0.0
        rec['rr_base'] = rr(list(range(len(smis))))
        for a in ARMS:
            rec[f'rr_{a}'] = rr(cell19(smis, base, forms, iceHN, gls[a]))
        # 記述: Na 専用で ICE+GL (B2)、両方分子の H を隠した模擬 (ICE も Na だけ) の q1 / GL-Na / ICE+GL
        rec['rr_B2'] = rr(gl_fuse.rerank_multi(smis, smis, base, forms, [iceHN, gls['B']], [1.0, 1.0], top_n=len(smis))) \
            if not has_h else rec['rr_B']
        if has_h:
            rec['rr_mask_q1'] = rr(cell19(smis, base, forms, iceN, {}))
            rec['rr_mask_gl'] = rr(cell19(smis, base, forms, iceN, glN))
            rec['rr_mask_b2'] = rr(gl_fuse.rerank_multi(smis, smis, base, forms, [iceN, glN], [1.0, 1.0], top_n=len(smis)))
        rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(EV, exist_ok=True)
    df.to_parquet(os.path.join(EV, 'j_per_molecule.parquet'), index=False)
    out = {}
    for name, sel in (('J-alt_msg_out', (df.panel == 'J-alt') & ~df.in_msg), ('J-alt_msg_in', (df.panel == 'J-alt') & df.in_msg),
                      ('J-np', df.panel == 'J-np'), ('J-alt_msg_out_nn_lt05', (df.panel == 'J-alt') & ~df.in_msg & (df.nn_band == '<0.5'))):
        out[name] = summarize(df[sel])
    json.dump(out, open(os.path.join(EV, 'j_summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: {l: v['layers'].get(l, {}).get('d', {}) for l in ('both', 'na_only')} | {'test': v['test']}
                      for k, v in out.items()}, ensure_ascii=False, indent=1), flush=True)


def block(d, a, b):
    if len(d) == 0:
        return dict(n=0)
    m, (lo, hi) = paired_delta_ci(d[f'rr_{a}'].to_numpy(), d[f'rr_{b}'].to_numpy())
    return dict(n=len(d), delta=m, ci95=[lo, hi], se=float((d[f'rr_{b}'] - d[f'rr_{a}']).std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                n_up=int((d[f'rr_{b}'] > d[f'rr_{a}']).sum()), n_down=int((d[f'rr_{b}'] < d[f'rr_{a}']).sum()))


def summarize(df):
    res = dict(n=len(df), layers={})
    for lay in ('both', 'na_only'):
        d = df[df.layer == lay]
        L = dict(n=len(d), mrr={a: float(d[f'rr_{a}'].mean()) if len(d) else None for a in ['base'] + ARMS if f'rr_{a}' in d},
                 d={'A-H': block(d, 'H', 'A'), 'B-H': block(d, 'H', 'B'), 'A-B': block(d, 'B', 'A')})
        if lay == 'na_only' and 'rr_B2' in d:      # 記述の arm は J だけ (E180 の再生には無い)
            L['d']['B2-H'] = block(d, 'H', 'B2')
        if lay == 'both' and len(d) and 'rr_mask_q1' in d:
            L['mask'] = {'gl-q1': block(d, 'mask_q1', 'mask_gl'), 'b2-q1': block(d, 'mask_q1', 'mask_b2')}
        res['layers'][lay] = L
    # test 型に換算 (分子 1 つあたり、全 test の平均への寄与): Σ_layer w_layer × d_layer
    t = {}
    for k in ('A-H', 'B-H', 'A-B'):
        parts = [(W_TEST[l], res['layers'][l]['d'][k]) for l in W_TEST if res['layers'][l]['d'][k].get('n')]
        t[k] = dict(delta_test=float(sum(w * x['delta'] for w, x in parts)),
                    se_test=float(np.sqrt(sum((w * (x['se'] or 0)) ** 2 for w, x in parts))))
    res['test'] = t
    return res


def stage_e180():
    from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    kc = {}

    def mk(g):
        if g not in kc:
            kc[g] = metric_key(g)
        return kc[g]
    rows = []
    for panel in ('e180_400', 'e180_rest1172'):
        wd = os.path.join(ROOT, 'data/processed/p061/e180', panel)
        V = pd.read_parquet(os.path.join(wd, 'p061_variants.parquet'))
        D = pd.read_parquet(os.path.join(wd, 'p061_diag.parquet')).set_index('molecule_id')
        meta = json.load(open(os.path.join(wd, 'p061_replay_meta.json')))
        assert meta['identity']['frac'] >= 0.95, f'{panel}: identity {meta["identity"]}'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'truth.parquet'))
        tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        S = {v: dict(zip(g.molecule_id.astype(str), g.smiles)) for v, g in V.groupby('variant')}
        for m in D.index:
            rec = dict(panel=panel, molecule_id=m, layer=D.at[m, 'layer'], truth_in_pc=bool(D.at[m, 'truth_in_pc']))
            for a in ARMS:
                ks = [mk(g) for g in dedupe_candidates([x for x in str(S[a][m]).split(';') if x and x != 'CCO'], 25)]
                rec[f'rr_{a}'] = 1.0 / (ks.index(tk[m]) + 1) if tk[m] in ks else 0.0
                rec[f'top1_{a}'] = ks[0] if ks else None
            rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(EV, exist_ok=True)
    df.to_parquet(os.path.join(EV, 'e180_per_molecule.parquet'), index=False)
    out = {'E180_na': summarize(df), 'E180_na_truth_in_pc': summarize(df[df.truth_in_pc]),
           'n_top1_changed': {k: int((df.top1_H != df[f'top1_{k}']).sum()) for k in ('A', 'B')}}
    json.dump(out, open(os.path.join(EV, 'e180_summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


def stage_judge():
    """p061-prereg の規則 (doc §3) を J-alt MSG 外の値に当て、E180 の向きを併記する。"""
    J = json.load(open(os.path.join(EV, 'j_summary.json')))['J-alt_msg_out']
    E = json.load(open(os.path.join(EV, 'e180_summary.json')))['E180_na'] if os.path.exists(os.path.join(EV, 'e180_summary.json')) else None
    t = J['test']
    both = J['layers']['both']['d']['A-H']
    dil = 'holds' if both.get('n') and both['ci95'][1] < 0 else ('weak' if both.get('n') and both['delta'] < 0 else 'not_supported')
    best = max(['H', 'A', 'B'], key=lambda a: (0.0 if a == 'H' else t[f'{a}-H']['delta_test'], {'H': 2, 'B': 1, 'A': 0}[a]))
    ok = True
    if best != 'H':
        lay = J['layers']
        harm = sum(lay[l]['d'][f'{best}-H'].get('n_down', 0) for l in lay) > sum(lay[l]['d'][f'{best}-H'].get('n_up', 0) for l in lay)
        e_opp = bool(E) and E['test'][f'{best}-H']['delta_test'] < 0 and \
            all((E['layers'][l]['d'][f'{best}-H'].get('ci95') or [0, 0])[1] < 0 for l in ('both', 'na_only') if E['layers'][l]['d'][f'{best}-H'].get('n'))
        ok = not harm and not e_opp
    pick = best if ok else 'H'
    lb = 'single' if pick != 'H' and t[f'{pick}-H']['delta_test'] >= 0.003 else ('bundle' if pick != 'H' else 'none')
    res = dict(pick=pick, best_by_point=best, lb_recommendation=lb, dilution=dil, test_delta=t,
               e180_test_delta=E['test'] if E else None)
    json.dump(res, open(os.path.join(EV, 'judge.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['j', 'e180', 'judge'])
    s = ap.parse_args().stage
    {'j': stage_j, 'e180': stage_e180, 'judge': stage_judge}[s]()
