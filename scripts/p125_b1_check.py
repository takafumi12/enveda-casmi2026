"""PROP-125 rules_add6 B1 の単体の検査: fallback (α_d に戻した分子) を 1 分子だけ人工に起こしても、
P2 の「戻した分子 / C を使う分子 ≤ 0.2 なら続ける」が分布型の線 cov_miss で打ち消されないこと。
  - p125_make_nb.CELL_C の <cov125> 〜 </cov125> の source そのものを exec して _cov_count125 を取り出す (NB に入るバイト列と同じ関数)
  - 入力は smoke の visible の run の ctab.parquet (12 分子、2a1f4486 の NB)。GL・ICE の点のある分子を適用分子とし、1 分子の gl・ice を NaN にして P125_FB125 に入れる
  - 旧の数え方 (全適用行) と新の数え方で cov_miss を出し、起点の床 0.005 (rules_add6 B2) と P2 の 0.2 に照らす
  - あわせて make_nb.build を b・d・線あり/なしで呼び、全 cell が compile できることを確かめる (NB は書かない)
出力: experiments/evidence/p125-smoke/b1_unit.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p125_b1_check.py
"""
import json, os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import p125_make_nb as MK  # noqa: E402

CT = os.path.join(os.path.realpath(os.path.join(ROOT, 'data/processed')), 'p125/smoke/visible/kroot/kaggle/working/p125/ctab.parquet')
OUT = os.path.join(ROOT, 'experiments/evidence/p125-smoke/b1_unit.json')
FLOOR, P2 = 0.005, 0.2


def old_cov(F, app):
    g = F.molecule_id.isin(app['gl']); i = F.molecule_id.isin(app['ice'])
    return dict(gl_app_rows=int(g.sum()), gl_app_rows_with_pt=int((g & F.gl.notna()).sum()),
                ice_app_rows=int(i.sum()), ice_app_rows_with_pt=int((i & F.ice.notna()).sum()))


def miss(c):
    return dict(gl=1 - c['gl_app_rows_with_pt'] / max(c['gl_app_rows'], 1), ice=1 - c['ice_app_rows_with_pt'] / max(c['ice_app_rows'], 1))


def main():
    m = re.search(r'# <cov125>.*?# </cov125>', MK.CELL_C, re.S)
    assert m, 'CELL_C に <cov125> が無い'
    ns = {}
    exec(compile(m.group(0), 'cov125', 'exec'), ns)
    f = ns['_cov_count125']
    F = pd.read_parquet(CT, columns=['molecule_id', 'gl', 'ice'])
    F['molecule_id'] = F.molecule_id.astype(str)
    app = dict(gl=set(F.loc[F.gl.notna(), 'molecule_id']), ice=set(F.loc[F.ice.notna(), 'molecule_id']))
    both = sorted(app['gl'] & app['ice'])
    assert both, '両方の点のある分子が無い'
    eligible = F.molecule_id.nunique()
    base_new, base_old = f(F, app, set()), old_cov(F, app)
    assert {k: base_new[k] for k in base_old} == base_old, ('fallback 0 で新旧の数が違う', base_new, base_old)   # smoke の 6 lane の値は変わらない
    res = dict(input=CT, n_mols=eligible, app=dict(gl=len(app['gl']), ice=len(app['ice'])), base=dict(new=base_new, old=base_old, miss=miss(base_new)), cases=[])
    for mol in both[:3]:
        G = F.copy()
        sel = G.molecule_id == mol
        G.loc[sel, ['gl', 'ice']] = np.nan   # 上限・no_meta・error で足しの点が付かなかった分子 (α_d に戻す)
        fb = {mol}
        cn, co = f(G, app, fb), old_cov(G, app)
        mn, mo = miss(cn), miss(co)
        frac = len(fb) / eligible
        case = dict(case=len(res['cases']), rows=int(sel.sum()), fallback_frac=frac, p2_pass=frac <= P2, new=cn, old=co, miss_new=mn, miss_old=mo,
                    fires_new=any(v > FLOOR for v in mn.values()), fires_old=any(v > FLOOR for v in mo.values()))
        assert cn['fb_rows_excluded'] == int(sel.sum())
        assert case['p2_pass'] and not case['fires_new'], ('新の数え方で 1 分子の fallback が線に当たる', case)
        assert case['fires_old'], ('旧の数え方でも当たらない (検査が効いていない)', case)
        res['cases'].append(case)
    builds = {}
    for arm in ('bp_allow', 'c_rel'):
        for lines in (None, dict(cov_miss_gl=0.005, cov_miss_ice=0.005, flat_frac=0.0075)):
            nb, orig, allc, idx = MK.build(arm, json.load(open(MK.EV / 'dataset.json')), lines)
            for i, s in enumerate(allc):
                if nb['cells'][i]['cell_type'] == 'code':
                    compile(s, f'cell{i}', 'exec')
            builds[f"{arm}/{'lines' if lines else 'none'}"] = dict(n_cells=len(allc), idx=idx, has_cov125='_cov_count125(P125_F, P125_APP, P125_FB125)' in allc[idx['c']],
                                                                  has_r12='frag の課題が全件例外' in allc[idx['health']])
            assert builds[f"{arm}/{'lines' if lines else 'none'}"]['has_cov125'] and builds[f"{arm}/{'lines' if lines else 'none'}"]['has_r12']
    res['build'] = builds
    res['verdict'] = 'pass: 1 分子の fallback は新の cov では線 0.005 に当たらず P2 の 0.2 で続く (旧は当たる)'
    json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print('[p125 b1]', res['verdict'], json.dumps([dict(case=c['case'], rows=c['rows'], miss_new=c['miss_new'], miss_old=c['miss_old']) for c in res['cases']]))


if __name__ == '__main__':
    main()
