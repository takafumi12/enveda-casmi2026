"""PROP-104 起案時の記述 (線にしない): 下流の段ごとの正解の RR を、Ahmed の engine 1 (本線 p097 v2 = 腕 none)・δ4・δ′4 (sub103) で並べる。

問い: δ′4 の下流 (merge 後 v4 → 融合 c19 → XF → rank2 → post) は、engine 1 が弱い・違う分布でも、Ahmed の engine 1 と同じように得を足しているか。
  融合の得 Δ(c19 − v4) が engine 1 の腕で違えば、融合の重み (ALPHA 等) の最適が engine 1 に依る見込みがある (PROP-104 §1.2)。
入力 (保存物だけ、engine を回さない):
  none・s4i_revF_q: data/processed/p102/replay_s4i/replay/<panel>/p102_variants.parquet
  sub103:           data/processed/p103/s3/replay_sub/replay/<panel>/p103_variants.parquet (engine 2 は base_ag の構成 = 提出の 5 群は無い)
  engine 1 の list: 本線 = data/processed/p100/lists/base (Ahmed の engine 1 の再現、PROP-100)、δ4 = data/processed/p102/lists/s4i_revF、δ′4 = data/processed/p103/s3/lists_sub103 (cell 10 の後 = poolpop 後)
  pep の印: data/processed/p103/s3/i6_per_molecule.parquet
出力: experiments/evidence/p104-draft-stages/stages.json
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p104_draft_stages.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402

MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
STAGES = ('v4', 'c19', 'xf', 'r2', 'post')
SRC = {'none': ('processed/p102/replay_s4i/replay', 'p102_variants.parquet', 'none'),
       'delta4': ('processed/p102/replay_s4i/replay', 'p102_variants.parquet', 's4i_revF_q'),
       'sub103': ('processed/p103/s3/replay_sub/replay', 'p103_variants.parquet', 'sub103')}
E1 = {'none': 'processed/p100/lists/base', 'delta4': 'processed/p102/lists/s4i_revF', 'sub103': 'processed/p103/s3/lists_sub103'}


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = S85.truth_tables()
    I6 = pd.read_parquet(os.path.join(MAIN, 'processed/p103/s3/i6_per_molecule.parquet'))
    pep = {str(m): bool(p) for m, p, pn in zip(I6.molecule_id, I6.pep, I6.panel) if pn == 'mb116'}
    out = {}
    for panel in ('e180_400', 'mb116'):
        lists, tab = [], {}
        for arm, (d, f, a) in SRC.items():
            V = pd.read_parquet(os.path.join(MAIN, d, panel, f))
            V = V[V.arm == a]
            for st in STAGES:
                x = V[V.variant == st]
                assert len(x) > 0, (panel, arm, st)
                for m, s in zip(x.molecule_id.astype(str), x.smiles.astype(str)):
                    tab[(arm, st, m)] = S85.toks(s)
            if arm in E1:
                L = json.load(open(os.path.join(MAIN, E1[arm], f'{panel}.json')))
                for m, v in L.items():
                    tab[(arm, 'e1', str(m))] = list(v['smis'])
        Rk = S85.Ranker([(m, l) for (_, _, m), l in tab.items()], T)
        R = {k: Rk.rank(k[2], l, n=60 if k[1] == 'e1' else 25)[0] for k, l in tab.items()}
        mids = sorted({k[2] for k in tab})
        if panel == 'mb116':
            mids = [m for m in mids if not pep[m]]
            assert len(mids) == 32, len(mids)
        po = {}
        for arm in SRC:
            sts = (('e1',) if arm in E1 else ()) + STAGES
            rr = {st: [S85.rr(R.get((arm, st, m))) for m in mids] for st in sts}
            o = {st: round(sum(v) / len(v), 4) for st, v in rr.items()}
            o['fusion_gain_c19_minus_v4'] = round(o['c19'] - o['v4'], 4)
            o['down_gain_post_minus_v4'] = round(o['post'] - o['v4'], 4)
            # 受け (v4 で 1 位 → post で 1 位でない) と救い (v4 で 1 位でない → post で 1 位) の分子数
            o['n_lost_top1_v4_to_post'] = sum(R.get((arm, 'v4', m)) == 1 and R.get((arm, 'post', m)) != 1 for m in mids)
            o['n_won_top1_v4_to_post'] = sum(R.get((arm, 'v4', m)) != 1 and R.get((arm, 'post', m)) == 1 for m in mids)
            o['n_lost_top1_v4_to_c19'] = sum(R.get((arm, 'v4', m)) == 1 and R.get((arm, 'c19', m)) != 1 for m in mids)
            o['n_won_top1_v4_to_c19'] = sum(R.get((arm, 'v4', m)) != 1 and R.get((arm, 'c19', m)) == 1 for m in mids)
            if arm in E1:
                o['n_truth_in_e1_top60'] = sum(R.get((arm, 'e1', m)) is not None for m in mids)
                o['n_lost_top1_e1_to_post'] = sum(R.get((arm, 'e1', m)) == 1 and R.get((arm, 'post', m)) != 1 for m in mids)
                o['n_won_top1_e1_to_post'] = sum(R.get((arm, 'e1', m)) != 1 and R.get((arm, 'post', m)) == 1 for m in mids)
            if arm in E1:   # 点の形 (記述): 上位の z の 1 位と 2 位の差 (cell 10 の後の点 = z + μ·pop、scs が無い list は飛ばす)
                L = json.load(open(os.path.join(MAIN, E1[arm], f'{panel}.json')))
                gaps = []
                for m in mids:
                    sc = (L.get(m) or {}).get('scs') or []
                    if len(sc) >= 3 and any(sc):
                        mu = sum(sc) / len(sc); sd = (sum((x - mu) ** 2 for x in sc) / len(sc)) ** 0.5 + 1e-9
                        z = sorted(((x - mu) / sd for x in sc), reverse=True)
                        gaps.append(z[0] - z[1])
                if gaps:
                    gs = sorted(gaps)
                    o['z_gap12_median'] = round(gs[len(gs) // 2], 3); o['z_gap12_n'] = len(gs)
            po[arm] = o
        out['mb116_nonpep32' if panel == 'mb116' else panel] = dict(n=len(mids), arms=po)
        print(panel, json.dumps(po, ensure_ascii=False), flush=True)
    out['note'] = ('記述 (線にしない)。sub103 の再生の engine 2 は base_ag の構成 (提出の 5 群は無い) なので、δ′4 の提出物そのものの下流ではない。'
                   'none = 本線 p097 v2 (Ahmed の engine 1)。v4 = cell 15 の merge の後 (BASE_ICE False なので engine 1 の点は下流で使われない、ranks だけ)')
    p = os.path.join(ROOT, 'experiments/evidence/p104-draft-stages/stages.json')
    json.dump(out, open(p, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
