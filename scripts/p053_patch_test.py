"""PROP-053: 提出 NB の engine 2 のパッチ (p053_patches) の手元の単体検査。CPU のみ。

1. 置換: 攻め (cell 8 の ENG_FILES) と規約系統 (cell 4 の E2_SRC) の casmi_engine.py に E2 の置換が 1 か所ずつ当たり、置換後と pv_fp.py の追記が構文として通る
2. 重み: NB の p053_w が p053_common (WR1・S_τ) と J の全分子 (t0) で一致
3. 数値: pv_fp.py (+ 追記) を exec し、乱数の FPNet (小さい形、eval) で J-np の 2 本以上の分子について
   (a) 重み一様・keep 全部の molecule_logits_w53 = molecule_logits (atol 1e-5)
   (b) A-pos の 0/1 の重み・keep = A-pos の選択の molecule_logits_w53 = 選んだ行だけの molecule_logits (049 の経路)
   (c) X の重みで、MH+posnon の分子だけ (a) から動き、他は動かない
出力: experiments/evidence/p053-nb/patch_test.json
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p053_patch_test.py
"""
import base64, json, os, sys, zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p053_patches as PT  # noqa: E402
from p053_common import norm_w, raw_weights, stau  # noqa: E402

PUSH = os.path.join(ROOT, 'data/processed/kaggle_push')
EV = os.path.join(ROOT, 'experiments/evidence/p053-nb')
X = json.load(open(os.path.join(ROOT, 'data/processed/p053/X.json')))


def cells(path):
    return [''.join(c['source']) for c in json.load(open(path))['cells']]


def eng_files():
    atk = cells(os.path.join(PUSH, 'casmi26-p042-src/casmi26-p042.ipynb'))
    c8 = [c for c in atk if c.startswith('# Our engine (two-ranker + BIO + AFIX)')][0]
    ns = {}
    exec(c8.split('\n')[2], ns)
    cons = cells(os.path.join(PUSH, 'casmi26-p035-s2gl-src/casmi26-p035-s2gl-src.ipynb'))
    c4 = [c for c in cons if c.startswith('# [PROP-035] 公開 engine 2')][0]
    line = [l for l in c4.split('\n') if l.startswith('E2_SRC = ')][0]
    ns2 = {'json': json, '_zl': zlib, '_b64': base64}
    exec(line, ns2)
    return ns['ENG_FILES'], ns2['E2_SRC']


def main():
    os.makedirs(EV, exist_ok=True)
    assert X['family'] == 'WR1' and X['params'] == {'l_nak': 0.0, 'l_nh4': 0.25}, X
    rep = {}
    atk, cons = eng_files()
    for name, d in (('atk', atk), ('cons', cons)):
        g = {'ENG_FILES': dict(d)}
        exec(PT.e2_patch_code('ENG_FILES'), g)
        compile(g['ENG_FILES']['casmi_engine.py'], f'{name}_casmi_engine.py', 'exec')
        compile(g['ENG_FILES']['pv_fp.py'], f'{name}_pv_fp.py', 'exec')
        rep[f'replace_{name}'] = 'ok'
    rep['same_source_atk_cons'] = atk['casmi_engine.py'] == cons['casmi_engine.py'] and atk['pv_fp.py'] == cons['pv_fp.py']
    # 2. 重みの一致
    g = {'np': np}
    exec(PT.W_SRC, g)
    sel = pd.read_parquet(os.path.join(ROOT, 'data/processed/p049/sel_t0.parquet'))
    nbad = 0
    for qid, s in sel.groupby('qid'):
        s = s.reset_index(drop=True)
        w, k = g['p053_w'](s['adduct'].tolist())
        wr = raw_weights(s, 'WR1', X['params'])
        if not (np.allclose(w, norm_w(wr)) and np.array_equal(k, stau(s, wr))):
            nbad += 1
    rep['weights_vs_common'] = {'n_mol': int(sel['qid'].nunique()), 'n_mismatch': nbad}
    assert nbad == 0, rep
    # 3. 数値 (乱数の小さい FPNet)
    import torch
    torch.manual_seed(53)
    m = {'__name__': 'pv_fp53'}
    exec(compile(atk['pv_fp.py'] + PT.PVFP_APPEND, 'pv_fp53', 'exec'), m)
    nets_s = [m['FPNet'](128, d=64, layers=1).eval(), m['FPNet'](128, d=64, layers=1).eval()]
    nets_m = [m['FPNet'](128, d=64, layers=1).eval()]
    models = (nets_s, nets_m, 'cpu')
    jn = sel[sel['set'] == 'J-np']
    multi = [q for q, n in jn.groupby('qid').size().items() if n >= 2]
    jn = jn[jn['qid'].isin(multi)]
    rows = np.unique(jn['row'].to_numpy())
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'instrument_type', 'collision_energy_ev', 'ionization_mode']
    tr = pq.read_table(os.path.join(ROOT, 'data/raw/train.parquet'), columns=cols).take(rows).to_pandas()
    tr.index = rows
    res = dict(n=0, a_maxabs=0.0, b_maxabs=0.0, moved_exposed=0, moved_unexposed=0, n_exposed=0)
    for qid, s in jn.groupby('qid'):
        sub = tr.loc[s['row'].to_numpy()]
        specs = []
        for r in sub.itertuples():
            a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
            k_ = a_ <= float(r.precursor_mz) + 2.0
            a_, b_ = a_[k_], b_[k_]
            specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
        prec = sub.precursor_mz.values.astype(np.float32)
        ad = list(sub.adduct.astype(str).values)
        ins = list(sub.instrument_type.astype(str).values)
        ces = np.full(len(sub), 25.0, np.float32)
        modes = np.where(sub.ionization_mode.astype(str).values == 'positive', 1.0, -1.0)
        n = len(sub)
        base = m['molecule_logits'](models, specs, prec, ad, ins, ces, modes)
        if base is None:
            continue
        res['n'] += 1
        ua = m['molecule_logits_w53'](models, specs, prec, ad, ins, ces, modes, np.full(n, 1.0 / n), np.ones(n, bool))
        res['a_maxabs'] = max(res['a_maxabs'], float(np.abs(ua - base).max()))
        cls = s['cls'].to_numpy()
        apos = s['keep_apos'].to_numpy()
        if not apos.all():
            ix = np.flatnonzero(apos)
            ref = m['molecule_logits'](models, [specs[i] for i in ix], prec[ix], [ad[i] for i in ix], [ins[i] for i in ix], ces[ix], modes[ix])
            wa = apos / apos.sum()
            got = m['molecule_logits_w53'](models, specs, prec, ad, ins, ces, modes, wa, apos)
            res['b_maxabs'] = max(res['b_maxabs'], float(np.abs(got - ref).max()))
        w, k = m['p053_w'](ad)
        x = m['molecule_logits_w53'](models, specs, prec, ad, ins, ces, modes, w, k) if np.ptp(w) > 0 else base
        moved = bool(np.abs(x - base).max() > 1e-6)
        exposed = ('MH' in cls) and ('posnon' in cls)
        res['n_exposed'] += int(exposed)
        res['moved_exposed' if exposed else 'moved_unexposed'] += int(moved)
    rep['numeric'] = res
    print('[p053 test]', json.dumps(rep, ensure_ascii=False), flush=True)
    assert res['a_maxabs'] < 1e-5 and res['b_maxabs'] < 1e-5 and res['moved_unexposed'] == 0 and res['moved_exposed'] == res['n_exposed'], res
    json.dump(rep, open(os.path.join(EV, 'patch_test.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p053 test] DONE', flush=True)


if __name__ == '__main__':
    main()
