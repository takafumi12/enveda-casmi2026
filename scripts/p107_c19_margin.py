"""PROP-107 考察 S1: c19 (rerank_multi) の群の中で、正解 = pc₀ が群の 1 位の相手 (主に e1₁) に勝つ余裕を、融合の z の差と
GL (+ICE) の z の差に分けて数える (記述、判定に使わない)。
c19 は同じ式の群の中で F = z(融合の点) + GL_LAM·z(GL) [+ ICE_LAM·z(ICE)] で並べ替える (lam 1.0、CELL19_ICE False で ICE は N1 の分子だけ)。
門は pc₀ の融合の点を下げ e1₁ を上げるので、融合の z の差 (pc₀ − 相手) が縮み、GL の z の差の余裕で戻せるかが変わる。
再現の確かめ: 保存の融合の点 (fsc_<arm>.pkl) と cell 12 の GL_SCORES・ICE_SCORES から c19 の順を作り直し、再生の c19 の 25 本と文字列で照合する。
rdkit の式は NB と同じ版で数える (.venv_fwd、rdkit 2025.3.6、_form2 = CalcMolFormula)。正解の key は gate8_types.parquet の型 (truth_pc0) を使う。
入力: data/processed/p107/replay_d/<run>/ (variants.parquet・fsc_<arm>.pkl・meta.json)、<root>/<panel>/capture/cell12.pkl、
      data/processed/p107/score/gate8_types.parquet
出力: experiments/evidence/p107-s0-judge/c19_margin.json (集計だけ)
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p107_c19_margin.py
"""
import json, math, os, pickle, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
import p104_replay as P  # noqa: E402

sys.path.insert(0, os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p103-assets/casmi26-glacier'))
import gl_fuse  # noqa: E402

RP = os.path.join(MAIN, 'processed/p107/replay_d')
RUNS = {'rest1172': ['rest_0_r1', 'rest_1_r1', 'rest_2_r1'], 'e180_400': ['e180_400']}
OUT = os.path.join(ROOT, 'experiments/evidence/p107-s0-judge/c19_margin.json')
ICE_LAM = 1.0


def form(s, memo={}):
    if s not in memo:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        try:
            memo[s] = CalcMolFormula(Chem.MolFromSmiles(s))
        except Exception:
            memo[s] = s
    return memo[s]


def toks(x):
    return [t for t in str(x).split(';') if t and t != 'CCO']


def c19_order(fsm, fsc, forms, ice, g, n1):
    """NB cell 19 の分岐 (fraggap の枝は 'nogl' で返す)。戻り値: (order, dicts, lams)"""
    if not g and not any(v is not None for v in ice.values()):
        return None, None, None
    if not ice:
        return list(range(len(fsm))), [], []
    if g:
        dicts, lams = [(ice if n1 else {}), g], [ICE_LAM, 1.0]
    else:
        dicts, lams = [ice], [ICE_LAM]
    return gl_fuse.rerank_multi(fsm, None, fsc, forms, dicts, lams, top_n=len(fsm)), dicts, lams


def group_terms(fsm, fsc, forms, dicts, lams, i):
    """候補 i の群の F の成分 (z 融合・z 補助の和) を群の全員について"""
    idx = [j for j in range(len(fsm)) if forms[j] == forms[i]]
    zf = gl_fuse._z([fsc[j] for j in idx])
    za = [0.0] * len(idx)
    for d, lam in zip(dicts, lams):
        if not d:
            continue
        v = [gl_fuse._clean(d.get(fsm[j])) for j in idx]
        if sum(x is not None for x in v) >= 2:
            za = [a + lam * b for a, b in zip(za, gl_fuse._z(v))]
    return {fsm[j]: (zf[k], za[k]) for k, j in enumerate(idx)}


def q(xs):
    s = pd.Series(xs, dtype=float)
    return dict(n=int(s.notna().sum()), median=round(float(s.median()), 3), q25=round(float(s.quantile(.25)), 3), q75=round(float(s.quantile(.75)), 3)) if s.notna().any() else dict(n=0)


def main():
    TY = pd.read_parquet(os.path.join(MAIN, 'processed/p107/score/gate8_types.parquet'))
    res = {}
    for pn, runs in RUNS.items():
        tgt = TY[(TY.panel == pn) & (TY.type == 'truth_pc0')].set_index('molecule_id')
        assert len(tgt) > 0, f'{pn}: truth_pc0 が 0 件'
        rows, n_check, n_match = [], 0, 0
        for r in runs:
            d = os.path.join(RP, r)
            mt = json.load(open(os.path.join(d, 'meta.json')))
            P.T0 = mt['root']
            C = P.cap(mt['panel'], 12)
            GL, ICE, N1 = C['GL_SCORES'], C['ICE_SCORES'], set(map(str, C.get('N1_GL_MIDS') or ()))
            X = pd.read_parquet(os.path.join(d, 'variants.parquet'))
            X['molecule_id'] = X.molecule_id.astype(str)
            LS = {(a, v): dict(zip(g.molecule_id, g.smiles)) for (a, v), g in X.groupby(['arm', 'variant'])}
            FS = {a: {str(m): v for m, v in pickle.load(open(os.path.join(d, f'fsc_{a}.pkl'), 'rb')).items()} for a in ('base', 'gate8')}
            for m in [m for m in tgt.index if m in LS[('base', 'post')]]:
                pc0 = toks(LS[('base', 'v4')][m])[0]
                e1 = toks(LS[('gate8', 'v4')][m])[0]
                g = GL.get(m, {}) if isinstance(GL, dict) else {}
                g = g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
                ice = ICE.get(m, {}) if isinstance(ICE, dict) else {}
                row = dict(molecule_id=m, d_post=float(tgt.loc[m, 'd_post']), has_gl=bool(g), e1_is_not_pc0=e1 != pc0)
                for a in ('base', 'gate8'):
                    it = sorted(FS[a][m].items(), key=lambda x: -x[1])
                    fsm, fsc = [s for s, _ in it], [v for _, v in it]
                    forms = [form(s) for s in fsm]
                    o, dicts, lams = c19_order(fsm, fsc, forms, ice, g, m in N1)
                    if o is None:
                        row[f'{a}_path'] = 'nogl'; continue
                    rec = [fsm[i] for i in o][:25]
                    n_check += 1; n_match += int(rec == toks(LS[(a, 'c19')][m])[:25])
                    row[f'{a}_match'] = rec == toks(LS[(a, 'c19')][m])[:25]
                    assert pc0 in fsm, f'{pn} {m} {a}: pc₀ が融合の list に居ない'
                    T = group_terms(fsm, fsc, forms, dicts, lams, fsm.index(pc0))
                    F = {s: zf + za for s, (zf, za) in T.items()}
                    oth = {s: v for s, v in F.items() if s != pc0}
                    row[f'{a}_gsize'] = len(T)
                    if not oth:
                        continue
                    js = max(oth, key=lambda s: oth[s])             # 群の中で pc₀ の最強の相手 (F の最大)
                    row[f'{a}_margin'] = F[pc0] - F[js]               # > 0 なら pc₀ が群の 1 位
                    row[f'{a}_rival_is_e1'] = js == e1
                    if e1 in T:                                       # 相手を e1₁ に固定した分解
                        row[f'{a}_dzf_e1'] = T[pc0][0] - T[e1][0]
                        row[f'{a}_dza_e1'] = T[pc0][1] - T[e1][1]
                rows.append(row)
        df = pd.DataFrame(rows)
        ok = df[df.base_match.fillna(False) & df.gate8_match.fillna(False)].copy()
        ok['change_dzf_e1'] = ok.gate8_dzf_e1 - ok.base_dzf_e1
        ok['change_dza_e1'] = ok.gate8_dza_e1 - ok.base_dza_e1
        out = dict(n_truth_pc0=len(tgt), n_rows=len(df), recon_check=n_check, recon_match=n_match, n_both_match=len(ok),
                   nogl=int((df.get('base_path') == 'nogl').sum()) if 'base_path' in df else 0,
                   nogl_loss=int(((df.get('base_path') == 'nogl') & (df.d_post < 0)).sum()) if 'base_path' in df else 0,
                   nomatch=int((~(df.base_match.fillna(False) & df.gate8_match.fillna(False)) & (df.get('base_path') != 'nogl')).sum()))
        for name, sub in (('loss', ok[ok.d_post < 0]), ('unchanged', ok[ok.d_post == 0])):
            w = sub[sub.base_margin > 0]                               # base の c19 で pc₀ が群の 1 位 (戻していた)
            out[name] = dict(n=len(sub), base_group_top=len(w), gate8_group_top=int((sub.gate8_margin > 0).sum()),
                             base_rival_is_e1=int(sub.base_rival_is_e1.fillna(False).sum()),
                             restored_lost=int((w.gate8_margin <= 0).sum()),
                             among_base_group_top=dict(
                                 base_dzf_e1=q(w.base_dzf_e1), base_dza_e1=q(w.base_dza_e1), base_margin=q(w.base_margin),
                                 change_dzf_e1=q(w.change_dzf_e1), change_dza_e1=q(w.change_dza_e1), gate8_margin=q(w.gate8_margin),
                                 margin_lt_drop=int((w.base_margin < -w.change_dzf_e1).sum())))
        res[pn] = out
        print(pn, json.dumps(out, ensure_ascii=False), flush=True)
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print('書いた', OUT)


if __name__ == '__main__':
    main()
