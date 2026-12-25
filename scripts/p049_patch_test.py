"""PROP-049: 提出 NB のパッチの手元の単体検査 (engine 2 の置換・PubChem runner の置換)。CPU のみ。

1. engine 2: 攻め (cell 8 の ENG_FILES) と規約系統 (cell 4 の E2_SRC) の casmi_engine.py に E2 の置換が 1 か所ずつ当たり、置換後が構文として通る。
   選択の式 (_k49) を露出あり・なし・neg だけ・MH なしの 4 例で検査
2. PubChem runner: 元の RUNNER と置換後の RUNNER を同じ分子 (E180 の露出あり・なし) で CPU で回し、
   露出なしの分子は出力が完全一致、露出ありの分子は判断の入力 (fz_top・S・top_pop・best_pool_fz) が元と一致し list は選んだ z のもの
出力: experiments/evidence/p049-nb/patch_test.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p049_patch_test.py
"""
import base64, json, os, subprocess, sys, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p049_patches as PT  # noqa: E402

PUSH = os.path.join(ROOT, 'data/processed/kaggle_push')
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
EV = os.path.join(ROOT, 'experiments/evidence/p049-nb')
WORK = os.path.join(ROOT, 'data/processed/p049/patch_test')


def cells(path):
    return [''.join(c['source']) for c in json.load(open(path))['cells']]


def test_e2(rep):
    atk = cells(os.path.join(PUSH, 'casmi26-p042-src/casmi26-p042.ipynb'))
    c8 = [c for c in atk if c.startswith('# Our engine (two-ranker + BIO + AFIX)')][0]
    ns = {}
    exec(c8.split('\n')[2], ns)                         # ENG_FILES = {...}
    cons = cells(os.path.join(PUSH, 'casmi26-p035-s2gl-src/casmi26-p035-s2gl-src.ipynb'))
    c4 = [c for c in cons if c.startswith('# [PROP-035] 公開 engine 2')][0]
    line = [l for l in c4.split('\n') if l.startswith('E2_SRC = ')][0]
    ns2 = {'json': json, '_zl': zlib, '_b64': base64}
    exec(line, ns2)
    out = {}
    for name, d in (('atk', ns['ENG_FILES']), ('cons', ns2['E2_SRC'])):
        s = d['casmi_engine.py']
        assert s.count(PT.E2_OLD) == 1, name
        new = s.replace(PT.E2_OLD, PT.E2_NEW)
        compile(new, f'{name}_casmi_engine.py', 'exec')
        out[name] = dict(replaced=1, compiled=True)
    out['same_source_atk_cons'] = ns['ENG_FILES']['casmi_engine.py'] == ns2['E2_SRC']['casmi_engine.py']
    # 選択の式
    code = '\n'.join(l.strip() for l in PT.E2_NEW.split('\n')[:2])
    cases = {'MH+Na': ['[M+H]+', '[M+Na]+', '[M-H]-'], 'MH_only': ['[M+H]+', '[M+H]+'], 'neg_only': ['[M+H]+', '[M-H]-'],
             'noMH': ['[M+Na]+', '[M+NH4]+'], 'MH+None': ['[M+H]+', None, '[M+Na]+']}
    want = {'MH+Na': [1, 0, 1], 'MH_only': [1, 1], 'neg_only': [1, 1], 'noMH': [1, 1], 'MH+None': [1, 1, 0]}
    for k, ads in cases.items():
        g = {'np': np, 'sub': pd.DataFrame({'adduct': pd.Series(ads, dtype=object)})}
        exec(code, g)
        assert g['_k49'].astype(int).tolist() == want[k], (k, g['_k49'])
    out['select_cases'] = 'ok'
    rep['e2'] = out
    print('[p049 test] e2', out, flush=True)


def test_pc(rep):
    atk = cells(os.path.join(PUSH, 'casmi26-p042-src/casmi26-p042.ipynb'))
    c10 = [c for c in atk if c.startswith('V17_PATCH = ')][0]
    ns = {}
    for l in c10.split('\n')[:4]:
        exec(l, ns)
    new_runner = ns['RUNNER']
    g = {'RUNNER': new_runner}
    exec(PT.pc_patch_code(), g)
    new_runner = g['RUNNER']
    # 分子: E180 の MH+posnon (A-pos で露出) 全部 + 露出なし 6
    t = pd.concat([pd.read_parquet(os.path.join(ROOT, f'data/processed/p033/panels/{p}/test.parquet')) for p in ('e180_400', 'e180_rest1172')])
    ex = t.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a)) and any(x.endswith('+') and x != '[M+H]+' for x in a))
    mids = list(ex[ex].index) + list(ex[~ex].index[:6])
    os.makedirs(WORK, exist_ok=True)
    tp = os.path.join(WORK, 'test.parquet')
    t[t.molecule_id.isin(mids)].to_parquet(tp)
    env = dict(os.environ, CASMI_POP_DIR=os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'),
               CASMI_POP_LAM='0.25', CASMI_POP_UNION='200', CUDA_VISIBLE_DEVICES='')
    res = {}
    for tag, runner in (('orig', ns['RUNNER']), ('p049', new_runner)):
        d = os.path.join(WORK, tag)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'probe_core2.py'), 'w').write(ns['CORE'] + ns['V17_PATCH'])
        open(os.path.join(d, 'pc_runner.py'), 'w').write(runner)
        out = os.path.join(d, 'pc_lists.json')
        r = subprocess.run([sys.executable, os.path.join(d, 'pc_runner.py'), os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code'),
                            os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models'), os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool'),
                            os.path.join(A, 'casmi26-p026-pctier'), tp, out, os.environ.get('CASMI_MAX_WORKERS', '8')],
                           capture_output=True, text=True, env=env)
        print(tag, r.stdout[-1500:], r.stderr[-1500:], flush=True)
        assert r.returncode == 0, tag
        res[tag] = json.load(open(out))
    sel = json.load(open(os.path.join(WORK, 'p049', 'p049_pc_sel.json')))
    o, p = res['orig'], res['p049']
    assert set(o) == set(p)
    n_same_un, n_dec_same, n_list_diff, bad = 0, 0, 0, []
    for m in o:
        if not ex.get(m, False):
            same = o[m] == p[m]
            n_same_un += int(same)
            if not same:
                bad.append(('unexposed_diff', m))
        else:
            dec = all(o[m][k] == p[m][k] for k in ('fz_top', 'S', 'top_pop', 'best_pool_fz', 'target')) or \
                (o[m]['fz_top'] is None and p[m]['fz_top'] == o[m]['pc_fz'][0])
            n_dec_same += int(dec)
            if not dec:
                bad.append(('decision_diff', m))
            n_list_diff += int(o[m]['pc_keys'] != p[m]['pc_keys'])
            if not p[m].get('p049_x'):
                bad.append(('no_x_flag', m))
    n_exp = int(sum(ex.get(m, False) for m in o))
    rep['pc'] = dict(n_mol=len(o), n_exposed=n_exp, unexposed_identical=n_same_un, exposed_decision_same=n_dec_same,
                     exposed_list_changed=n_list_diff, sel=sel, bad=bad)
    print('[p049 test] pc', rep['pc'], flush=True)
    assert not bad and sel['exposed'] == n_exp == sel['merged'], rep['pc']


def main():
    os.makedirs(EV, exist_ok=True)
    rep = {}
    test_e2(rep)
    test_pc(rep)
    json.dump(rep, open(os.path.join(EV, 'patch_test.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p049 test] DONE', flush=True)


if __name__ == '__main__':
    main()
