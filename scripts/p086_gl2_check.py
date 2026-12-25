"""PROP-086 U7: 再生の XF の GL2 の欠け (PROP-084 考察レビュー C2 と同じ型) を none と P+ の 2 つの腕で揃えて数える。

再生の XF の 2 回目の GL (GL2) は p062 G0-1b の保存物しか読まない (p079_replay.fake_run_gl、無い候補は None)。PCL で新しく出た候補には
GL2 の点が無く XF で動けない (本番はその場で計算する)。XF の対象 (c19 の上位 10 本) のうち GL2 が無い候補の数、そのうち 1 回目の GL の点は
付いた候補 (= GL はその SMILES を採点できる = 再生の作り物) の数を、腕 none と P+ で数え、腕の差に欠けが効いていないかを見る。
入力: data/processed/p086/replay_p084/<panel>/p086_variants.parquet (と p086_meta.json の gl2_missing_cand)
出力: experiments/evidence/p086-u7/gl2_check.json
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p086_gl2_check.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p070_gate0 as G  # noqa: E402
import p071_replay as R71  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p086-u7')


def main():
    chem, _, _ = R71._mods()
    out = {}
    for panel in ('e180_400', 'e180_rest1172', 'mb116'):
        od = os.path.join(ROOT, 'data/processed/p086/replay_p084', panel)
        meta = json.load(open(os.path.join(od, 'p086_meta.json')))
        V = pd.read_parquet(os.path.join(od, 'p086_variants.parquet'))
        V = V[V.variant == 'c19']
        S = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        mids = sorted(S['none'])
        GL2 = json.load(open(os.path.join(ROOT, 'data/processed/p062/g01', panel, 'gl_work/gl_out.json')))
        _, _, GL, _, _ = G.build_base(panel, G.PANELS[panel], mids, 4, chem)
        for src in (R71.pdir(panel), os.path.join(ROOT, 'data/processed/p084/g0', panel)):
            for m, d in R71._load_add(src, 'gl').items():
                GL.setdefault(m, {}).update({c: v for c, v in d.items() if c not in GL.get(m, {})})
        res = {}
        for arm in ('none', 'P+'):
            n_top = n_miss = n_gl1 = 0
            for m in mids:
                top = [x for x in S[arm][m].split(';') if x and x != 'CCO'][:10]
                g2 = GL2.get(m) or {}
                for c in top:
                    n_top += 1
                    if g2.get(c) is None:
                        n_miss += 1
                        n_gl1 += (GL.get(m) or {}).get(c) is not None
            res[arm] = dict(top10_cands=n_top, gl2_missing=n_miss, missing_with_gl1_score=n_gl1,
                            replay_gl2_missing_cand=meta['arms'][arm].get('gl2_missing_cand'))
        moved = [m for m in mids if S['none'][m] != S['P+'][m]]
        mm = sum(1 for m in moved for c in [x for x in S['P+'][m].split(';') if x][:10] if (GL2.get(m) or {}).get(c) is None)
        res['P+_moved'] = dict(n=len(moved), gl2_missing_in_top10=mm)
        out[panel] = res
        print(panel, json.dumps(res, ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'gl2_check.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
