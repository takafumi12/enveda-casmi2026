"""PROP-086 起案時の前提の算術 (ledger p086-prep、記述)。.venv で回す (rdkit を使わない。key は p085 の保存物)。

PROP-085 の e2k25 の保存物 (engine 2 に PubChem の 25 本を混ぜて採点した blend の順位、data/processed/p085/e2/e2k25/<panel>/p085_inj.pkl)
から、PubChem の 25 本の中だけの engine 2 の順 (= 別枠の順) を作り、PubChem 枠の中の正解の順位と昇格の旗の変わり方を数える。
全段の再生はしない (それは gate 0 段 0、規則を固定してから)。

腕の定義 (結果を見る前にここで固定、2026-10-19):
  c15 : 本線の PubChem 枠 = cell 18 の GL/ICE の並べ替えの後の順 (p085 oracle の none 腕の pc_c15)
  e2  : 25 本を engine 2 の混ぜた採点の blend の順位で並べた順 (注入した行)。engine 2 の pool にあった (注入しなかった) PubChem の候補は
        順位が無いので、保守 = 全部を先頭に置く (正解の順位を下げる側)・楽観 = 末尾に置く、の 2 通り
  R   : RRF(c15, e2) = 1/(3 + r_c15) + 1/(3 + r_e2) (fuse2 の KRR 3 に合わせ、重みは等しく。格子は振らない)
  A   : 昇格の旗 ∧ 合意。合意 = 枠の 1 位 (c15[0]) の engine 2 の混ぜた blend の順位 ≤ 2 (PROP-085 §8 派生 ③、閾値 2 は事前)
  RA  : R の順 + 合意 (R の 1 位の blend の順位 ≤ 2)
出力: experiments/evidence/p086-prep/{prep.json,per_molecule.parquet}
usage: cd <worktree> && scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p086_prep.py
"""
import json, os, pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EV = os.path.join(ROOT, 'experiments/evidence/p086-prep')
P85 = os.path.join(ROOT, 'data/processed/p085')
PANELS = ('e180_400', 'e180_rest1172', 'mb116')
PCW = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
       'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
KRR = 3.0
AGREE_TH = 2


def rr(r):
    return 0.0 if r is None or (isinstance(r, float) and np.isnan(r)) else 1.0 / r


def pos(lst, s):
    return lst.index(s) + 1 if s is not None and s in lst else None


def rrf(a, b):
    sc = {}
    for lst in (a, b):
        for i, s in enumerate(lst):
            sc[s] = sc.get(s, 0.0) + 1.0 / (KRR + i + 1)
    return sorted(sc, key=lambda s: (-sc[s], a.index(s)))      # 同点は c15 の順


def main():
    P = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
    P['molecule_id'] = P.molecule_id.astype(str)
    P = P.set_index('molecule_id')
    rows = []
    for panel in PANELS:
        pc = json.load(open(os.path.join(ROOT, PCW[panel], 'kroot/kaggle/working/pc_lists.json')))
        KK = json.load(open(os.path.join(P85, 'keys', f'{panel}.json')))
        V = pd.read_parquet(os.path.join(P85, 'oracle', panel, 'p085_variants.parquet'))
        V = V[(V.arm == 'none') & (V.variant == 'pc_c15')]
        C15 = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(V.molecule_id, V.smiles)}
        X = pickle.load(open(os.path.join(P85, 'e2', 'e2k25', panel, 'p085_inj.pkl'), 'rb'))['rec']
        n_pc = 0
        for m, r in X.items():
            raw = list(pc.get(m, {}).get('pc') or [])
            if not raw:
                continue
            n_pc += 1
            c15 = C15[m]
            assert set(c15) == set(raw), (panel, m)   # cell 18 は 25 本の並べ替えだけ
            if not r['inj_smiles']:
                continue
            br = dict(zip(r['inj_smiles'], r['inj_blend_rank']))
            for s, k in zip(r['inj_smiles'], r['inj_pc_rank']):
                assert raw[k - 1] == s, (m, k)
            inj_sorted = sorted(br, key=lambda s: br[s])
            notinj = [s for s in raw if s not in br]
            e2c, e2o = notinj + inj_sorted, inj_sorted + notinj          # 保守 / 楽観
            ti = KK[m]['truth_idx']
            ti = None if ti in (None, 'None') else int(ti)
            ts = raw[ti] if ti is not None else None
            R_ = rrf(c15, e2c)
            g = P.loc[m]
            top_c15, top_R = c15[0], R_[0]
            rows.append(dict(
                panel=panel, molecule_id=m, has_mh=bool(g.has_mh), sib=g.sib, pep=g.pep, gate=g.gate, promoted=bool(g.promoted),
                r_post=g.r_post, r_pc_raw=pos(raw, ts), r_pc_c15=pos(c15, ts), r_e2c=pos(e2c, ts), r_e2o=pos(e2o, ts), r_R=pos(R_, ts),
                n_inj=len(br), n_notinj=len(notinj), n_cand=r['n_cand'],
                top_changed_R=top_R != top_c15, top_c15_truth=top_c15 == ts, top_R_truth=top_R == ts,
                br_top_c15=br.get(top_c15), br_top_R=br.get(top_R),
                br_truth=br.get(ts) if ts is not None else None,
                br_min_inj=min(br.values()),
                top_c15_eq_raw=top_c15 == raw[0]))
            assert ts is None or pos(c15, ts) == (None if pd.isna(g.r_pc_c15) else int(g.r_pc_c15)), (m, pos(c15, ts), g.r_pc_c15)
        print(f'[p086 prep] {panel} 分子 {len(X)} PubChem list あり {n_pc}', flush=True)
    R = pd.DataFrame(rows)
    R['agree_c15'] = R.br_top_c15.le(AGREE_TH)          # NaN (注入でない) は False
    R['agree_R'] = R.br_top_R.le(AGREE_TH)
    R['agree_na_c15'] = R.br_top_c15.isna()
    os.makedirs(EV, exist_ok=True)
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)

    e = R.panel.str.startswith('e180')
    layers = {'E180_MH': e & R.has_mh, 'E180_noMH': e & ~R.has_mh, 'MB116_nonpep': (R.panel == 'mb116') & (R.pep == False),
              'MB116_pep': (R.panel == 'mb116') & (R.pep == True)}
    out = dict(arms_fixed=__doc__.split('腕の定義')[1].split('出力:')[0].strip(), layers={})
    for L, mk in layers.items():
        S = R[mk & (R.gate != 'untouched')]
        d = dict(n_mol=int(len(S)), n_truth_in25=int(S.r_pc_raw.notna().sum()))
        for c in ('r_pc_raw', 'r_pc_c15', 'r_e2c', 'r_e2o', 'r_R'):
            d[c] = dict(mrr_in_frame=round(float(S[c].map(rr).mean()), 4), top1=int((S[c] == 1).sum()),
                        top5=int((S[c] <= 5).sum()))
        T = S[S.r_pc_raw.notna()]
        d['R_vs_c15_top1'] = dict(gain=int(((T.r_R == 1) & (T.r_pc_c15 != 1)).sum()), loss=int(((T.r_R != 1) & (T.r_pc_c15 == 1)).sum()))
        d['R_vs_c15_top5'] = dict(gain=int(((T.r_R <= 5) & ~(T.r_pc_c15 <= 5)).sum()), loss=int((~(T.r_R <= 5) & (T.r_pc_c15 <= 5)).sum()))
        d['top_changed_R'] = int(S.top_changed_R.sum())
        pr = S[S.promoted]
        d['promoted'] = dict(
            n=int(len(pr)), agree_na=int(pr.agree_na_c15.sum()),
            top_truth_agree=int((pr.top_c15_truth & pr.agree_c15).sum()), top_truth_disagree=int((pr.top_c15_truth & ~pr.agree_c15).sum()),
            top_wrong_agree=int((~pr.top_c15_truth & pr.agree_c15).sum()), top_wrong_disagree=int((~pr.top_c15_truth & ~pr.agree_c15).sum()),
            R_top_truth_agree=int((pr.top_R_truth & pr.agree_R).sum()), R_top_truth_disagree=int((pr.top_R_truth & ~pr.agree_R).sum()),
            R_top_wrong_agree=int((~pr.top_R_truth & pr.agree_R).sum()), R_top_wrong_disagree=int((~pr.top_R_truth & ~pr.agree_R).sum()))
        npr = S[~S.promoted]
        d['not_promoted'] = dict(n=int(len(npr)), top_truth=int(npr.top_c15_truth.sum()), top_truth_agree=int((npr.top_c15_truth & npr.agree_c15).sum()))
        d['top_c15_eq_raw'] = int(S.top_c15_eq_raw.sum())
        # 昇格された正解の 1 位の今の最終の順位 (旗を落としたときに失いうる RR の上限)
        d['promoted_truth_top_rr_now'] = round(float(pr[pr.top_c15_truth].r_post.map(rr).sum()), 2)
        d['promoted_truth_top_disagree_rr_now'] = round(float(pr[pr.top_c15_truth & ~pr.agree_c15].r_post.map(rr).sum()), 2)
        d['promoted_wrong_disagree_rr_now'] = round(float(pr[~pr.top_c15_truth & ~pr.agree_c15].r_post.map(rr).sum()), 2)
        out['layers'][L] = d
    json.dump(out, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(out['layers'], indent=1, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
