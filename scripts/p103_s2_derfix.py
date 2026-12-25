"""PROP-103 段 2 (P2): derivation の表を pool_v1 版 (p102tables_v1/<ver>) に替えたときの parity fixture を作る (.venv_fwd、rdkit 2025.3.6、CPU)。

engine の cell (`V.mods['derivation'].self_test()`) は res/derivation/parity_fixture.pkl の 200 件 (親・変換・産物) について、表 (prior_tables.pkl)
から計算した産物の特徴と兄弟の群が fixture の値と一致するかを数え、0 でなければ止まる。fixture の値は表に依るので、表を替えると
同じ RDKit でも一致しない (assets_v1d の smoke で停止、10-26)。fixture の役目 = RDKit の版で反応の列挙・Morgan の環境 id が変わらないことの確認。
→ 同じ 200 件の (親・変換・産物) について、新しい表で特徴と群を計算し直した fixture を作る。手順の identity: 元の表で計算し直すと元の fixture と
200/200 一致することを先に assert する (同じ関数で作れることの確認)。
出力: data/processed/p103/s2/p102tables_v1/<ver>/res/derivation/parity_fixture.pkl、evidence experiments/evidence/p103-s2/derfix_<ver>.json
usage: scripts/run_limited.sh --cores 1 .venv_fwd/bin/python scripts/p103_s2_derfix.py --ver jh
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))
CODE = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
sys.path[:0] = [CODE, os.path.join(CODE, 'fe_v4')]
from fams import derivation as dv  # noqa: E402

RES0 = os.path.join(CODE, 'fe_v4/res/derivation')
S2 = os.path.join(MAIN, 'processed/p103/s2')


def recompute(pr, cases):
    out = []
    for (psmi, combo, prod), _fm, _gm in cases:
        g = pr.group(psmi, combo)
        out.append(((psmi, combo, prod), pr.features(psmi, prod, combo), {k: dict(v) for k, v in g.items()}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ver', default='jh', choices=['jh', 'full'])
    a = ap.parse_args()
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    fx = pickle.load(open(os.path.join(RES0, 'parity_fixture.pkl'), 'rb'))
    cases = fx['cases']
    assert len(cases) == 200
    # identity: 元の表で計算し直すと元の fixture に戻る
    re0 = recompute(dv.Priors(os.path.join(RES0, 'prior_tables.pkl')), cases)
    n_id = sum(r[1] == c[1] and r[2] == c[2] for r, c in zip(re0, cases))
    assert n_id == 200, f'元の表で fixture が再現しない: {n_id}/200'
    tab = os.path.join(S2, f'p102tables_v1/{a.ver}/res/derivation/prior_tables.pkl')
    re1 = recompute(dv.Priors(tab), cases)
    n_same = sum(r[1] == c[1] and r[2] == c[2] for r, c in zip(re1, cases))
    out = os.path.join(os.path.dirname(tab), 'parity_fixture.pkl')
    pickle.dump(dict(rdkit=rdkit.__version__, cases=re1, p103_note=f'PROP-103 段 2: p102tables_v1/{a.ver} の表で計算し直した fixture'),
                open(out + '.tmp', 'wb'))
    os.replace(out + '.tmp', out)
    # 書いた fixture で engine と同じ self_test が 0 になることを確かめる
    dv.TABLES = tab
    bad = dv.self_test(out)
    assert bad == 0, bad
    rep = dict(ver=a.ver, identity_orig_table=f'{n_id}/200', same_as_orig_fixture=f'{n_same}/200', self_test_bad=bad, table=tab, out=out,
               fixture_rdkit_orig=fx.get('rdkit'))
    ev = os.path.join(WT, f'experiments/evidence/p103-s2/derfix_{a.ver}.json')
    json.dump(rep, open(ev, 'w'), indent=1, ensure_ascii=False)
    print('[p103 derfix]', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
