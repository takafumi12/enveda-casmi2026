"""PROP-068 の offline smoke: 提出物そのもの (data/processed/kaggle_push/casmi26-p068-src/casmi26-p068.ipynb) から足した 2 セルと
stereo 除去セルの文字列を取り出し、gate 0 と同じ入力 (p064 の再生の fg+xf:pre、p059 の再生の eng_lists.json) で回す。

検査:
  1. parity: submission_p68.csv = gate 0 の rank2:pre、stereo 除去後 = rank2:post (3 panel 全分子の文字列一致)
  2. hidden 扱い (_sig ≠ 可視の hash) で [p068] HEALTH_OK、可視扱い (12 分子) でも HEALTH_OK
  3. 故障注入: (a) p68_rank2 を「x1 を 3 位に」に差し替え → HEALTH が落ち submission.csv が残らない
               (b) rank2 の入力 submission.csv が無い → rank2 セルが落ちる (c) hidden 扱いで ENG を空に → HEALTH が落ちる
  4. 名前の衝突: 足したセルが書く名前を、後ろのセルが代入より前に読まない (AST)
出力: experiments/evidence/p068-nb/smoke.json
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p068_smoke.py
"""
import ast, json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p068-src/casmi26-p068.ipynb')
EV = os.path.join(ROOT, 'experiments/evidence/p068-nb')
VIS = '654e030e4173780e945252b4a5adf70b'


def stored_loaded(code):
    t = ast.parse(code)
    st, ld = set(), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Name):
            (st if isinstance(n.ctx, ast.Store) else ld).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            if isinstance(n, ast.FunctionDef):
                st.add(n.name)
            else:
                st.update((x.asname or x.name).split('.')[0] for x in n.names)
    return st, ld


def main():
    import pandas as pd, numpy as np
    from p060_parts import A
    from p068_r2 import TAG
    from p062_make_nb import STEREO_HEAD
    sys.path.insert(0, os.path.join(A, 'casmi26-v4b-models/code'))
    from casmi import chem
    from functools import lru_cache
    chem.score_key = lru_cache(maxsize=None)(chem.score_key)
    from rdkit import Chem
    cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
    idx = [i for i, c in enumerate(cells) if c.startswith(TAG)]
    assert len(idx) == 2 and idx[1] == idx[0] + 1
    r2, health = cells[idx[0]], cells[idx[1]]
    post = cells[idx[1] + 1]
    assert post.startswith(STEREO_HEAD)
    res = dict(nb=NB, panels={}, inject={})
    # 4. 名前の衝突
    mine = set().union(*(stored_loaded(c)[0] for c in (r2, health)))
    clash = {}
    for j in range(idx[1] + 1, len(cells)):
        st, ld = stored_loaded(cells[j])
        hit = sorted((mine & ld) - st)
        if hit:
            clash[j] = hit
    res['name_clash_later_cells'] = clash
    wd = tempfile.mkdtemp(prefix='p068_smoke_')
    os.chdir(wd)

    def run(panel, pre, ENG, te, sig, extra=None, cells_=(None,)):
        ns = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, chem=chem, _Ch2=Chem,
                  ENG=json.loads(json.dumps(ENG)), te=te, _sig=sig)
        for f in ('submission.csv', 'submission_pre68.csv', 'submission_p68.csv'):
            if os.path.exists(f):
                os.remove(f)
        if pre is not None:
            pre.to_csv('submission.csv', index=False)
        exec(compile(r2, f'{panel}:r2', 'exec'), ns)
        if extra:
            exec(extra, ns)
        exec(compile(health, f'{panel}:health', 'exec'), ns)
        return ns

    for panel in ('e180_400', 'e180_rest1172', 'mb116'):
        V64 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet'))
        G0 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p068/g0', panel, 'p068_variants.parquet'))
        g = {v: dict(zip(d.molecule_id, d.smiles)) for v, d in G0.groupby('variant')}
        ENG = json.load(open(os.path.join(ROOT, 'data/processed/p059/local', panel, 'kroot/kaggle/working/eng_lists.json')))
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        pre = V64[V64.variant == 'fg+xf:pre'][['molecule_id', 'smiles']].reset_index(drop=True)
        t = time.time()
        ns = run(panel, pre, ENG, te, 'mock-hidden')
        out68 = dict(zip(*pd.read_csv('submission_p68.csv')[['molecule_id', 'smiles']].values.T))
        assert os.path.exists('submission.csv')
        exec(compile(post, f'{panel}:post', 'exec'), ns)
        fin = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
        r = dict(n=len(pre), P68=ns['P68'], seconds=round(time.time() - t, 1),
                 parity_pre_mismatch=sum(out68[m] != g['rank2:pre'][m] for m in g['rank2:pre']),
                 parity_post_mismatch=sum(fin[m] != g['rank2:post'][m] for m in g['rank2:post']),
                 health_ok=True)
        # 可視扱い: 先頭 12 分子だけ (commit と同じ数)
        k12 = sorted(pre.molecule_id)[:12]
        ns12 = run(panel + ':vis12', pre[pre.molecule_id.isin(k12)], {m: ENG[m] for m in k12}, te[te.molecule_id.isin(k12)], VIS)
        r['vis12'] = dict(P68=ns12['P68'], health_ok=os.path.exists('submission.csv'))
        res['panels'][panel] = r
        print('[p068 smoke]', panel, json.dumps({k: v for k, v in r.items() if k != 'P68'}), flush=True)
        assert r['parity_pre_mismatch'] == 0 and r['parity_post_mismatch'] == 0, r
        if panel == 'e180_400':
            # 3. 故障注入
            bad = ("def p68_rank2(toks, x1, _f=p68_rank2):\n    o, s = _f(toks, x1)\n"
                   "    return (o[:1] + o[2:3] + o[1:2] + o[3:] if o and len(o) > 2 else o), s\n")
            for name, kw in (('a_rule_x1_at_3', dict(pre=pre, ENG=ENG, extra=bad)),
                             ('b_no_input', dict(pre=None, ENG=ENG)),
                             ('c_hidden_empty_eng', dict(pre=pre, ENG={}))):
                try:
                    run(panel + ':' + name, kw['pre'], kw['ENG'], te, 'mock-hidden', extra=kw.get('extra'))
                    caught = None
                except AssertionError as ex:
                    caught = str(ex)[:200]
                res['inject'][name] = dict(raised=caught is not None, msg=caught, submission_csv_exists=os.path.exists('submission.csv'))
                print('[p068 smoke] inject', name, json.dumps(res['inject'][name], ensure_ascii=False), flush=True)
    ok = (all(v['raised'] and not v['submission_csv_exists'] for v in res['inject'].values()) and not clash
          and all(v['vis12']['health_ok'] for v in res['panels'].values()))
    res['SMOKE_OK'] = bool(ok)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p068 smoke]', 'SMOKE_OK' if ok else 'SMOKE_FAIL', json.dumps(dict(clash=clash)), flush=True)
    assert ok


if __name__ == '__main__':
    main()
