"""PROP-103 段 2 gate 0-b (抜き取り): Ahmed の MIT コードの関数 (v4b の code/) で engine 1 の表を v2-pool / train の行から作り直し、
Ahmed の表 (v2-pool・v4b の fe_v4/res) と行ごとに照合する。rdkit 2025.3.6 (.venv_fwd) と 2026.3.3 (.venv) の両方。

表と作り方 (§10 段 2 の前の引き継ぎ):
  meta    pool_meta の formula・mass・n_heavy = casmi.chem.mol_props(smiles)
  fp      pool_fp = packbits(casmi.chem.raw_fingerprint(smiles)[fp_bits])
  frag    pool_frag_{mass,off} = casmi.frag.fragments_for_smiles(smiles, 2) を float32 に
  as_*    analog_struct の {pool,train}_{hash,num,elsmi,coresmi} = analog_struct.graph_all(smiles) の (hs, nums, el_smi, s_core)、
          fvec = analog_struct.formula_vec(formula) (formula は pool_meta / train_structs の列)
  cap     frag2 の pool_cap = fragcaps.caps_of_smiles(smiles)、caps.txt = '\n'.join(fragcaps.CAPS)
  f1      frag2 の pool_f1_{mass,off} = frag2._gen_frags の depth-1 (frag_masses_fast(w, bonds, 1, 200000)、結合 0 本は [w.sum()]) を float32 に
  rec     fragnet の rec_{ok,atom,bond} = fragnet.pack_record(fragnet.mol_record(smiles))

段:
  sample --tag fwd|r26   その venv で rdkit に依る量を計算して pickle (r26 は numba が無いので numba を stub にし、kernel は呼ばない:
                         frag・f1 の kernel の入力 (casmi.frag.mol_graph の w, bonds) を保存し、kernel は compare で .venv_fwd が計算する)
  compare                (.venv_fwd) 両版の pickle から表ごとの一致率を出す → experiments/evidence/p103-s2/g0b_sample.json
判定 (§3 段 1、p103-s2-g0b-rule): 表ごとに一致の割合 ≥ 0.995 (整数・bool・文字列は完全一致、float は相対誤差 ≤ 1e-6)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s2_g0b.py sample --tag fwd
       CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s2_g0b.py sample --tag r26
       scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s2_g0b.py compare
"""
import argparse, json, os, pickle, sys, time, types
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MR = Path(os.path.realpath(ROOT / 'data')).parent
CODE = MR / 'data/processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code'
V2 = MR / 'data/external/pub420/ds/casmi26-v2-pool'
RES = CODE / 'fe_v4/res'
OUT = MR / 'data/processed/p103/s2/g0b'
EV = ROOT / 'experiments/evidence/p103-s2'
N_POOL, N_TRAIN = int(os.environ.get('P103_G0B_NP', 30000)), int(os.environ.get('P103_G0B_NT', 15000))


def stub_numba():
    """numba の無い venv 用: njit を「呼ぶと落ちる関数」に替える (kernel を黙って pure python で回さない)。"""
    m = types.ModuleType('numba')

    def njit(*a, **k):
        def deco(f):
            def _no(*aa, **kk):
                raise RuntimeError(f'numba stub: {f.__name__} は .venv_fwd で計算する')
            return _no
        if a and callable(a[0]) and not k:
            return deco(a[0])
        return deco
    m.njit = njit
    sys.modules['numba'] = m


def setup(stub):
    if stub:
        stub_numba()
    for p in (CODE, CODE / 'fe_v4', CODE / 'fe_v4/fams'):
        sys.path.insert(0, str(p))


_M = {}


def mods():
    if not _M:
        from casmi import chem, frag
        import analog_struct, fragcaps, fragnet
        _M.update(chem=chem, frag=frag, an=analog_struct, caps=fragcaps, fn=fragnet,
                  bits=np.load(V2 / 'fp_bits.npy'))
    return _M


def pool_row(args):
    i, smi, formula = args
    M = mods(); chem = M['chem']
    out = dict(i=i)
    p = chem.mol_props(smi)
    out['meta'] = None if p is None else (p[0], float(p[1]), int(p[2]))
    fp = chem.raw_fingerprint(smi)
    out['fp'] = None if fp is None else np.packbits(fp[M['bits']])
    hs, nums, _, el_smi, s_core = M['an'].graph_all(smi)
    out['as'] = (hs, nums, el_smi, s_core, M['an'].formula_vec(formula))
    out['cap'] = M['caps'].caps_of_smiles(smi)
    ok, A, B = M['fn'].pack_record(M['fn'].mol_record(smi))
    out['rec'] = (ok, A, B)
    out['graph'] = M['frag'].mol_graph(smi)
    return out


def train_row(args):
    i, smi, formula = args
    M = mods()
    hs, nums, _, el_smi, s_core = M['an'].graph_all(smi)
    return dict(i=i, ass=(hs, nums, el_smi, s_core, M['an'].formula_vec(formula)))


def run_sample(tag):
    import pandas as pd
    from rdkit import rdBase
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(V2 / 'pool_meta.parquet')
    ts = pd.read_parquet(V2 / 'train_structs.parquet')
    assert len(meta) == 710701 and len(ts) == 275810
    assert (ts.sid.values == np.arange(len(ts))).all(), 'train_structs の sid が行番号でない'
    pi = np.sort(np.random.default_rng(0).choice(len(meta), N_POOL, replace=False))
    ti = np.sort(np.random.default_rng(1).choice(len(ts), N_TRAIN, replace=False))
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    t0 = time.time()
    with get_context('fork').Pool(nw) as P:
        pr = P.map(pool_row, [(int(i), meta.smiles.values[i], meta.formula.values[i]) for i in pi], chunksize=64)
        print(f'[{tag}] pool {len(pr)} {time.time()-t0:.0f}s', flush=True)
        tr = P.map(train_row, [(int(i), ts.smiles.values[i], ts.formula.values[i]) for i in ti], chunksize=64)
    print(f'[{tag}] train {len(tr)} {time.time()-t0:.0f}s rdkit {rdBase.rdkitVersion}', flush=True)
    pickle.dump(dict(rdkit=rdBase.rdkitVersion, pool=pr, train=tr), open(OUT / f'sample_{tag}.pkl', 'wb'), protocol=4)


def _arr_eq(a, b, floaty):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if floaty:
        return bool(np.all(np.abs(a.astype(np.float64) - b.astype(np.float64)) <= 1e-6 * np.abs(b.astype(np.float64))))
    return bool(np.array_equal(a, b))


def kernels(graph):
    """(frag depth-2, f1) を Ahmed の関数で: frag.fragments_for_smiles と frag2._gen_frags の分岐をそのまま (graph = mol_graph)。"""
    M = mods(); frag = M['frag']
    import frag2
    if graph is None:
        z = np.zeros(0, np.float32)
        return z, z
    w, bonds = graph
    if len(bonds) == 0:
        f = np.array([w.sum()]).astype(np.float32)
        return f, f
    f2 = frag.fragment_masses(w, bonds, 2, 200000).astype(np.float32)
    f1 = frag2.frag_masses_fast(w, bonds, 1, 200000).astype(np.float32)
    return f2, f1


def compare():
    import pandas as pd
    mods()
    meta = pd.read_parquet(V2 / 'pool_meta.parquet')
    T = {}
    T['fp'] = np.load(V2 / 'pool_fp.npy', mmap_mode='r')
    T['fm'] = np.load(V2 / 'pool_frag_mass.npy', mmap_mode='r'); T['fo'] = np.load(V2 / 'pool_frag_off.npy', mmap_mode='r')
    A = RES / 'analog_struct'
    for w in ('pool', 'train'):
        for f in ('hash', 'num', 'fvec'):
            T[f'{w}_{f}'] = np.load(A / f'{w}_{f}.npy', mmap_mode='r')
        for f in ('el', 'core'):
            T[f'{w}_{f}'] = (np.load(A / f'{w}_{f}smi_buf.npy', mmap_mode='r'), np.load(A / f'{w}_{f}smi_off.npy', mmap_mode='r'))
    T['cap'] = np.load(RES / 'frag2/pool_cap.npy', mmap_mode='r')
    T['f1m'] = np.load(RES / 'frag2/pool_f1_mass.npy', mmap_mode='r'); T['f1o'] = np.load(RES / 'frag2/pool_f1_off.npy', mmap_mode='r')
    for k in ('ok', 'aoff', 'atom', 'boff', 'bond'):
        T[f'r_{k}'] = np.load(RES / f'fragnet/rec_{k}.npy', mmap_mode='r')
    caps_txt = open(RES / 'frag2/caps.txt').read()

    def s_at(tab, i):
        buf, off = tab
        return bytes(buf[off[i]:off[i + 1]]).decode()

    res = dict(caps_txt_equal=caps_txt == '\n'.join(mods()['caps'].CAPS), n_pool=N_POOL, n_train=N_TRAIN, versions={})
    S = {}
    for tag in ('fwd', 'r26'):
        p = OUT / f'sample_{tag}.pkl'
        if not p.exists():
            print(f'[compare] {p} が無い → {tag} は飛ばす'); continue
        S[tag] = pickle.load(open(p, 'rb'))
    assert 'fwd' in S, 'fwd の抜き取りが要る'
    for tag, D in S.items():
        cnt = {}; bad = {}

        def add(name, ok, i):
            c = cnt.setdefault(name, [0, 0]); c[0] += int(ok); c[1] += 1
            if not ok and len(bad.setdefault(name, [])) < 30:
                bad[name].append(int(i))
        for r in D['pool']:
            i = r['i']
            m = r['meta']
            add('meta_formula', m is not None and m[0] == meta.formula.values[i], i)
            add('meta_n_heavy', m is not None and m[2] == int(meta.n_heavy.values[i]), i)
            add('meta_mass', m is not None and abs(m[1] - meta.mass.values[i]) <= 1e-6 * meta.mass.values[i], i)
            add('pool_fp', r['fp'] is not None and np.array_equal(r['fp'], T['fp'][i]), i)
            hs, nums, el, core, fv = r['as']
            add('as_pool_hash', np.array_equal(hs, T['pool_hash'][i]), i)
            add('as_pool_num', np.array_equal(nums, T['pool_num'][i]), i)
            add('as_pool_fvec', np.array_equal(fv, T['pool_fvec'][i]), i)
            add('as_pool_elsmi', el == s_at(T['pool_el'], i), i)
            add('as_pool_coresmi', core == s_at(T['pool_core'], i), i)
            add('f2_cap', np.array_equal(r['cap'], T['cap'][i]), i)
            ok, Aa, Bb = r['rec']
            rok = int(T['r_ok'][i])
            same = ok == rok and (ok != 1 or (np.array_equal(Aa, T['r_atom'][T['r_aoff'][i]:T['r_aoff'][i + 1]])
                                              and np.array_equal(Bb, T['r_bond'][T['r_boff'][i]:T['r_boff'][i + 1]])))
            add('fn_rec', same, i)
            f2, f1 = kernels(r['graph'])
            add('pool_frag', _arr_eq(f2, T['fm'][T['fo'][i]:T['fo'][i + 1]], True), i)
            add('f2_f1', _arr_eq(f1, T['f1m'][T['f1o'][i]:T['f1o'][i + 1]], True), i)
        for r in D['train']:
            i = r['i']
            hs, nums, el, core, fv = r['ass']
            add('as_train_hash', np.array_equal(hs, T['train_hash'][i]), i)
            add('as_train_num', np.array_equal(nums, T['train_num'][i]), i)
            add('as_train_fvec', np.array_equal(fv, T['train_fvec'][i]), i)
            add('as_train_elsmi', el == s_at(T['train_el'], i), i)
            add('as_train_coresmi', core == s_at(T['train_core'], i), i)
        rates = {k: dict(match=v[0], n=v[1], rate=v[0] / v[1], pass_0995=v[0] / v[1] >= 0.995) for k, v in cnt.items()}
        res['versions'][tag] = dict(rdkit=D['rdkit'], tables=rates, all_pass=all(x['pass_0995'] for x in rates.values()),
                                    bad_rows_first30=bad)
        print(tag, D['rdkit'], {k: round(v['rate'], 5) for k, v in rates.items()}, flush=True)
    if 'r26' in S:   # 版の間の一致 (rdkit に依る量だけ)
        a = {r['i']: r for r in S['fwd']['pool']}; b = {r['i']: r for r in S['r26']['pool']}
        diff = {}
        for i in a:
            x, y = a[i], b[i]
            for name, eq in (('graph', (x['graph'] is None) == (y['graph'] is None) and (x['graph'] is None or (
                    np.array_equal(x['graph'][0], y['graph'][0]) and np.array_equal(x['graph'][1], y['graph'][1])))),
                             ('as_elsmi', x['as'][2] == y['as'][2]), ('as_hash', np.array_equal(x['as'][0], y['as'][0])),
                             ('cap', np.array_equal(x['cap'], y['cap'])), ('rec', x['rec'][0] == y['rec'][0] and np.array_equal(
                                 x['rec'][1], y['rec'][1]) and np.array_equal(x['rec'][2], y['rec'][2])),
                             ('fp', x['fp'] is not None and y['fp'] is not None and np.array_equal(x['fp'], y['fp']))):
                diff.setdefault(name, 0)
                diff[name] += int(not eq)
        res['fwd_vs_r26_pool_rows_differ'] = diff
        print('fwd vs r26 differ', diff)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'g0b_sample.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['sample', 'compare'])
    ap.add_argument('--tag', choices=['fwd', 'r26'])
    a = ap.parse_args()
    setup(stub=(a.step == 'sample' and a.tag == 'r26'))
    if a.step == 'sample':
        run_sample(a.tag)
    else:
        compare()
