"""PROP-049: 規約系統の自前 FPNet のパッチ (p049_patches.CONS_CELL) の手元の単体検査。

規約系統の NB (casmi26-p035-s2gl-src) の準備のセル (2・3・5・6・8・9) をそのまま exec し、可視 test の一部 (露出あり 13 分子 + 露出なし 7 分子) で
casmi.a_infer.predict (E2・GLACIER は回さない = 自前 engine + R1 の固定枠) を「パッチ前」と「CONS_CELL を exec した後」で比べる:
  露出なしの分子 = 提出 list が完全一致 / 露出ありの分子 = 少なくとも 1 分子で変わる / P049_C の数が露出の数と一致。
資産は data/processed/kaggle_assets の手元の写し (NB と同じ sha256 の照合を通る)。
出力: experiments/evidence/p049-nb/cons_test.json
usage: CUDA_VISIBLE_DEVICES=<空き> CASMI_MEM_GB=0 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p049_cons_test.py
"""
import json, os, sys, time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p049_patches as PT  # noqa: E402

NB = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p035-s2gl-src/casmi26-p035-s2gl-src.ipynb')
WORK = os.path.join(ROOT, 'data/processed/p049/cons_test')
EV = os.path.join(ROOT, 'experiments/evidence/p049-nb')
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
DS = {'casmi26-p035s3-assets': 'data/processed/kaggle_assets/casmi26-p035s3',
      'casmi26-pubchem-idx': 'data/processed/kaggle_assets/casmi26-pubchem-idx'}


def setup():
    inp = os.path.join(WORK, 'input')
    cd = os.path.join(inp, 'competitions', COMP)
    os.makedirs(cd, exist_ok=True)
    os.makedirs(os.path.join(WORK, 'working'), exist_ok=True)
    te = pd.read_parquet(os.path.join(ROOT, 'data/raw/test.parquet'))
    ex = te.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a)) and any(x.endswith('+') and x != '[M+H]+' for x in a))
    mids = list(ex[ex].index) + list(ex[~ex].index[:7])
    te[te.molecule_id.isin(mids)].to_parquet(os.path.join(cd, 'test.parquet'))
    for f in ('train.parquet', 'sample_submission.csv'):
        dst = os.path.join(cd, f)
        if not os.path.exists(dst):
            os.symlink(os.path.join(ROOT, 'data/raw', f), dst)
    for slug, rel in DS.items():
        dst = os.path.join(inp, 'datasets', 'kanekotakafumi', slug)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            os.symlink(os.path.join(ROOT, rel), dst)
    return inp, ex


def main():
    os.makedirs(EV, exist_ok=True)
    inp, ex = setup()
    os.environ['KAGGLE_INPUT_ROOT'] = inp
    os.environ['KAGGLE_WORKING_DIR'] = os.path.join(WORK, 'working')
    cells = [''.join(c['source']) for c in json.load(open(NB))['cells']]
    heads = ['import glob\nimport importlib', '# rdkit 2026.3.3 を wheel', '# casmi.metric 相当', '# A の資産 (自前 Dataset)',
             '# 参照 (全 train の pp_v1', '# PROP-016: PubChem の索引']
    ns = {'__name__': '__main__'}
    t0 = time.time()
    for h in heads:
        c = [x for x in cells if x.startswith(h)]
        assert len(c) == 1, h
        exec(compile(c[0], h[:20], 'exec'), ns)
        print(f'[p049 cons] {h[:24]!r} done {time.time() - t0:.0f}s', flush=True)
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    a_infer, test = ns['a_infer'], ns['test']
    args = (test, ns['ref'], ns['pool'], ns['pool_fp'], ns['assets']['fpnet'], ns['assets']['ranker'])
    sub0, st0 = a_infer.predict(*args, device=dev, stats={}, **ns['_kw'])
    print(f'[p049 cons] before {time.time() - t0:.0f}s', flush=True)
    exec(PT.CONS_CELL, ns)
    sub1, st1 = a_infer.predict(*args, device=dev, stats={}, **ns['_kw'])
    a = sub0.set_index('molecule_id')['smiles']; b = sub1.set_index('molecule_id')['smiles']
    exm = set(ex[ex].index)
    un_same = int(sum(a[m] == b[m] for m in a.index if m not in exm))
    ex_changed = int(sum(a[m] != b[m] for m in a.index if m in exm))
    top1_changed = int(sum(a[m].split(';')[0] != b[m].split(';')[0] for m in a.index if m in exm))
    C = dict(ns['P049_C'])
    n_exp = len(exm & set(a.index))
    rep = dict(n_mol=len(a), n_exposed=n_exp, unexposed_identical=un_same, n_unexposed=len(a) - n_exp,
               exposed_changed=ex_changed, exposed_top1_changed=top1_changed, P049_C=C, device=dev,
               pubchem_inserted=(st0.get('pubchem_inserted'), st1.get('pubchem_inserted')), secs=round(time.time() - t0))
    ok = (C['adduct_null'] == 0 and un_same == len(a) - n_exp and ex_changed >= 1 and C['uf_filtered'] == n_exp
          and C['pair_groups_filtered'] == C['pair_calls'] * n_exp and C['pcl_filtered'] >= 1)
    rep['ok'] = bool(ok)
    json.dump(rep, open(os.path.join(EV, 'cons_test.json'), 'w'), indent=1, default=str)
    print('[p049 cons] DONE', json.dumps(rep, default=str), flush=True)
    assert ok, rep


if __name__ == '__main__':
    main()
