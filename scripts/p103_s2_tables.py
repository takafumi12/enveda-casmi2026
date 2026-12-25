"""PROP-103 段 2: engine 1 の pool に揃った表を Ahmed の MIT コードの関数 (v4b の code/) で作る自前の builder (gate 0-b の全行 + pool_v1 の表)。
関数と照合の線は p103_s2_g0b.py の docstring と ledger p103-s2-g0b-rule。rdkit は 2025.3.6 (.venv_fwd、抜き取りで両版とも 1.0 → 規則で engine の版)。

段:
  train            train_structs.parquet (train.parquet の inchikey14 の初出順・最初の normalized_smiles。formula_given = 最初の molecular_formula、
                   n_spec = 行数、n_tims = instr_family 0 の行数、libmask = casmi.build.LIBS の bit、formula・mass・n_heavy = chem.mol_props、
                   key = chem.score_key、rawkey = chem.raw_key、sid = 行番号)・train_fp_sel.npy・fp_bits.npy (structs.select_bits の既定) と
                   analog_struct の train_* → data/processed/p103/s2/tables_train/
  trainkey         (.venv = rdkit 2026.3.3) train_structs の key を作り直す。2025.3.6 の tautomer canonical は 53 行で違い、v2 の key は
                   2026.3.3 の値 (10-25 の I2 の FAILED、scripts/p103_s2_i2diag.py) → tables_train/pool/key_r26.json
  check --which    保存済みの表で I1・I2 → evidence tables_<which>.json (pool 段の最後にも呼ぶ)
  pool --which v2  v2-pool の pool_meta の行 (順・key・src・train_sid・np_likeness はそのまま、formula・mass・n_heavy は自前) から pool の表
                   (identity 腕 I0 の入力・gate 0-b の全行の照合) → tables_v2/
  pool --which v1  pool_v1 (712,916 key) を v2 の規則で: train の key は自前の train 表の最小 sid の SMILES (src 1/3)、それ以外は pool_v1 の SMILES、
                   src = 1 train だけ / 2 COCONUT 10-2026 だけ / 3 両方 / 4 J だけ (engine は src を読まない)、train_sid = 最小 sid、
                   np_likeness = COCONUT csv の値 (src 2 だけ、v2 と同じ。engine・NB は読まない)、(mass, key) で並べ pid を振り直す → tables_v1/
  compare          tables_train・tables_v2 を Ahmed の表と全行照合 → experiments/evidence/p103-s2/g0b_full.json
出力の形: <dir>/pool/{pool_meta.parquet,pool_fp.npy,fp_bits.npy,pool_frag_mass.npy,pool_frag_off.npy}、
          <dir>/res/analog_struct/pool_*、<dir>/res/frag2/{pool_cap.npy,caps.txt,pool_f1_mass.npy,pool_f1_off.npy}、<dir>/res/fragnet/rec_*
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s2_tables.py train|pool --which v2|v1|compare
"""
import argparse, json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p103_s2_g0b as G  # noqa: E402

ROOT = HERE.parent
MR = G.MR
S2 = MR / 'data/processed/p103/s2'
SMOKE = int(os.environ.get('P103_TAB_SMOKE', '0'))   # >0: 先頭 N 行だけ・出力は s2/smoke (照合と I2 は飛ばす)
if SMOKE:
    S2 = S2 / 'smoke'
TR_DIR = S2 / 'tables_train'
EV = ROOT / 'experiments/evidence/p103-s2'
CHUNK = 2000
T0 = time.time()


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def pool_chunk(args):
    smis, forms = args
    M = G.mods(); chem = M['chem']; an = M['an']
    import frag2
    out = dict(meta=[], fp=[], f2=[], f1=[], hs=[], num=[], el=[], core=[], fvec=[], cap=[], rok=[], ra=[], rb=[])
    for s, f in zip(smis, forms):
        p = chem.mol_props(s)
        out['meta'].append(p)
        fp = chem.raw_fingerprint(s)
        out['fp'].append(np.zeros((len(M['bits']) + 7) // 8, np.uint8) if fp is None else np.packbits(fp[M['bits']]))   # 全ゼロは I1 で数える
        f2v, f1v = G.kernels(M['frag'].mol_graph(s))
        out['f2'].append(f2v); out['f1'].append(f1v)
        hs, nums, _, el, core = an.graph_all(s)
        out['hs'].append(hs); out['num'].append(nums); out['el'].append(el); out['core'].append(core)
        out['fvec'].append(an.formula_vec(f))
        out['cap'].append(M['caps'].caps_of_smiles(s))
        ok, A, B = M['fn'].pack_record(M['fn'].mol_record(s))
        out['rok'].append(ok); out['ra'].append(A); out['rb'].append(B)
    return out


def train_chunk(args):
    smis, forms = args
    M = G.mods(); chem = M['chem']; an = M['an']
    out = dict(meta=[], key=[], raw=[], fp=[], hs=[], num=[], el=[], core=[], fvec=[])
    for s, f in zip(smis, forms):
        p = chem.mol_props(s); assert p is not None, s
        out['meta'].append(p); out['key'].append(chem.score_key(s)); out['raw'].append(chem.raw_key(s))
        fp = chem.raw_fingerprint(s); assert fp is not None, s
        out['fp'].append(np.packbits(fp))
        hs, nums, _, el, core = an.graph_all(s)
        out['hs'].append(hs); out['num'].append(nums); out['el'].append(el); out['core'].append(core)
        out['fvec'].append(an.formula_vec(p[0]))
    return out


def pmap(fn, smis, forms):
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tasks = [(smis[i:i + CHUNK], forms[i:i + CHUNK]) for i in range(0, len(smis), CHUNK)]
    res = []
    with get_context('fork').Pool(nw) as P:
        for k, r in enumerate(P.imap(fn, tasks, chunksize=1)):
            res.append(r)
            if k % 50 == 0:
                log(f'{fn.__name__} {k+1}/{len(tasks)}')
    return {key: [x for r in res for x in r[key]] for key in res[0]}


def save_as(d, w, R):
    an = G.mods()['an']
    A = d / 'res/analog_struct'; A.mkdir(parents=True, exist_ok=True)
    np.save(A / f'{w}_hash.npy', np.stack(R['hs']).astype(np.int64))
    np.save(A / f'{w}_num.npy', np.stack(R['num']).astype(np.int16))
    np.save(A / f'{w}_fvec.npy', np.stack(R['fvec']).astype(np.int16))
    for f in ('el', 'core'):
        buf, off = an.pack_strings(R[f])
        np.save(A / f'{w}_{f}smi_buf.npy', buf); np.save(A / f'{w}_{f}smi_off.npy', off)


def ragged(arrs, dtype):
    off = np.zeros(len(arrs) + 1, np.int64); off[1:] = np.cumsum([len(a) for a in arrs])
    return np.concatenate(arrs).astype(dtype) if off[-1] else np.zeros(0, dtype), off


def step_train():
    from casmi import structs
    from casmi.build import LIBS, LIB_IX, instr_family
    tr = pd.read_parquet(MR / 'data/raw/train.parquet', columns=['inchikey14', 'normalized_smiles', 'molecular_formula',
                                                                 'ingest_lib', 'instrument_type'])
    assert len(tr) > 2_000_000
    st = tr.drop_duplicates('inchikey14', keep='first').reset_index(drop=True)
    if SMOKE:
        st = st.iloc[:SMOKE]; tr = tr[tr.inchikey14.isin(set(st.inchikey14))]
    g = tr.groupby('inchikey14', sort=False)
    n_spec = g.size(); n_tims = g.instrument_type.apply(lambda s: int(sum(instr_family(x) == 0 for x in s)))
    lm = g.ingest_lib.apply(lambda s: int(sum(1 << LIB_IX[l] for l in set(s))))
    smis = st.normalized_smiles.astype(str).tolist()
    R = pmap(train_chunk, smis, [None] * len(smis))
    df = pd.DataFrame(dict(inchikey14=st.inchikey14.values, smiles=smis, formula_given=st.molecular_formula.values,
                           n_spec=n_spec.loc[st.inchikey14].values.astype(np.int64),
                           n_tims=n_tims.loc[st.inchikey14].values.astype(np.int64),
                           libmask=lm.loc[st.inchikey14].values.astype(np.int64),
                           formula=[p[0] for p in R['meta']], mass=[float(p[1]) for p in R['meta']],
                           n_heavy=np.array([p[2] for p in R['meta']], np.int64), key=R['key'], rawkey=R['raw'],
                           sid=np.arange(len(st), dtype=np.int64)))
    raw = np.stack(R['fp'])
    bits = structs.select_bits(raw)
    P = TR_DIR / 'pool'; P.mkdir(parents=True, exist_ok=True)
    df.to_parquet(P / 'train_structs.parquet', index=False)
    np.save(P / 'fp_bits.npy', bits)
    sel = np.packbits(np.unpackbits(raw, axis=1)[:, bits], axis=1)
    np.save(P / 'train_fp_sel.npy', sel)
    save_as(TR_DIR, 'train', R)
    log(f'train {len(df)} 行、bits {len(bits)}')


def v1_meta():
    """pool_v1 の key を v2 の規則の meta に (smiles・src・train_sid・np_likeness)。並べ替えの前、formula 等は後で mol_props。"""
    import zipfile
    p = pd.read_parquet(MR / 'data/processed/candidate_db/pool_v1/pool.parquet')
    assert len(p) == 712916 and p.key.is_unique
    ts = pd.read_parquet(TR_DIR / 'pool/train_structs.parquet', columns=['key', 'smiles', 'sid'])
    first = ts.sort_values('sid').drop_duplicates('key', keep='first').set_index('key')
    co = pd.read_parquet(MR / 'data/processed/candidate_db/coconut_2026-10.parquet', columns=['key', 'coconut_id'])
    cok = set(co.key)
    in_t = p.key.isin(first.index).values; in_c = p.key.isin(cok).values
    smi = p.smiles.values.astype(object).copy()
    smi[in_t] = first.smiles.loc[p.key[in_t]].values
    src = np.where(in_t & in_c, 3, np.where(in_t, 1, np.where(in_c, 2, 4))).astype(np.int8)
    sid = np.full(len(p), -1, np.int64); sid[in_t] = first.sid.loc[p.key[in_t]].values
    with zipfile.ZipFile(MR / 'data/external/coconut/coconut_csv-10-2026.zip') as z:
        cs = pd.read_csv(z.open(z.namelist()[0]), usecols=['identifier', 'np_likeness'])
    npl = dict(zip(cs.identifier.astype(str), cs.np_likeness))
    c2id = dict(zip(co.key, co.coconut_id.astype(str)))
    npv = np.full(len(p), np.nan)
    for i in np.flatnonzero(src == 2):
        v = npl.get(c2id[p.key.values[i]])
        npv[i] = np.nan if v is None else float(v)
    log(f'pool_v1 meta: src {dict(zip(*np.unique(src, return_counts=True)))}、SMILES を train に替えた行 '
        f'{int((smi != p.smiles.values).sum())}、np_likeness の欠け (src 2) {int(np.isnan(npv[src == 2]).sum())}')
    return pd.DataFrame(dict(key=p.key.values, smiles=smi, src=src, train_sid=sid, np_likeness=npv,
                             j_group=p.j_group.values, formula_v1=p.formula.values))


def step_pool(which):
    d = S2 / f'tables_{which}'
    if which == 'v2':
        m = pd.read_parquet(G.V2 / 'pool_meta.parquet')
        forms_in = None
    else:
        m = v1_meta()
        forms_in = None
    if SMOKE:
        m = m.iloc[:SMOKE].copy()
    smis = m.smiles.astype(str).tolist()
    # formula は mol_props (v2 の pool_meta.formula = mol_props と抜き取りで一致)。fvec は自前の formula から
    from casmi import chem
    props = pmap(_props_chunk, smis, [None] * len(smis))['p']
    bad = [i for i, p in enumerate(props) if p is None]
    assert not bad, f'mol_props 失敗 {len(bad)} 行 (先頭 {bad[:5]})'
    m['formula'] = [p[0] for p in props]; m['mass'] = [float(p[1]) for p in props]
    m['n_heavy'] = np.array([p[2] for p in props], np.int16)
    if which == 'v1':
        m = m.sort_values(['mass', 'key'], kind='mergesort').reset_index(drop=True)
        m['pid'] = np.arange(len(m), dtype=np.int64)
        m = m[['key', 'smiles', 'formula', 'mass', 'n_heavy', 'src', 'train_sid', 'np_likeness', 'pid', 'j_group']]
    else:
        m['pid'] = np.arange(len(m), dtype=np.int64)
    smis = m.smiles.astype(str).tolist()
    R = pmap(pool_chunk, smis, m.formula.tolist())
    P = d / 'pool'; P.mkdir(parents=True, exist_ok=True)
    m.to_parquet(P / 'pool_meta.parquet', index=False)
    np.save(P / 'pool_fp.npy', np.stack(R['fp']))
    np.save(P / 'fp_bits.npy', np.load(TR_DIR / 'pool/fp_bits.npy'))
    fm, fo = ragged(R['f2'], np.float32); np.save(P / 'pool_frag_mass.npy', fm); np.save(P / 'pool_frag_off.npy', fo)
    save_as(d, 'pool', R)
    F2 = d / 'res/frag2'; F2.mkdir(parents=True, exist_ok=True)
    np.save(F2 / 'pool_cap.npy', np.stack(R['cap']).astype(np.uint8))
    open(F2 / 'caps.txt', 'w').write('\n'.join(G.mods()['caps'].CAPS))
    f1m, f1o = ragged(R['f1'], np.float32); np.save(F2 / 'pool_f1_mass.npy', f1m); np.save(F2 / 'pool_f1_off.npy', f1o)
    FN = d / 'res/fragnet'; FN.mkdir(parents=True, exist_ok=True)
    np.save(FN / 'rec_ok.npy', np.array(R['rok'], np.uint8))
    a, ao = ragged(R['ra'], np.uint8); b, bo = ragged(R['rb'], np.uint8)
    np.save(FN / 'rec_atom.npy', a.reshape(-1, 3)); np.save(FN / 'rec_aoff.npy', ao)
    np.save(FN / 'rec_bond.npy', b.reshape(-1, 3)); np.save(FN / 'rec_boff.npy', bo)
    log(f'pool {which} の表を保存 ({len(m)} 行)')
    step_check(which)


def step_check(which):
    """I1・I2 (§3) を保存済みの表から: 行数・全ゼロ FP ≤ 1%・train_sid の数 = pool ∩ train の key・sid 一致 → tables_<which>.json。
    train の key は trainkey 段 (rdkit 2026.3.3) の後でないと版差の 53 行で割れる (10-25 の FAILED の原因)。"""
    d = S2 / f'tables_{which}'; P = d / 'pool'
    m = pd.read_parquet(P / 'pool_meta.parquet', columns=['key', 'train_sid'])
    n = len(m)
    for f in ('res/analog_struct/pool_hash.npy', 'res/frag2/pool_cap.npy', 'res/fragnet/rec_ok.npy', 'pool/pool_fp.npy'):
        assert len(np.load(d / f, mmap_mode='r')) == n, f
    for f in ('pool/pool_frag_off.npy', 'res/frag2/pool_f1_off.npy', 'res/fragnet/rec_aoff.npy', 'res/fragnet/rec_boff.npy'):
        assert len(np.load(d / f)) == n + 1, f
    kj = TR_DIR / 'pool/key_r26.json'
    assert SMOKE or kj.exists(), 'train_structs の key が rdkit 2026.3.3 で作り直されていない (trainkey 段を先に)'
    ts = pd.read_parquet(TR_DIR / 'pool/train_structs.parquet', columns=['key', 'sid'])
    tk = set(ts.key); first = ts.sort_values('sid').drop_duplicates('key').set_index('key').sid
    has = m.train_sid.values >= 0
    i2 = dict(n_sid=int(has.sum()), n_pool_and_train=int(m.key.isin(tk).sum()),
              sid_match=bool((first.reindex(m.key[has]).values == m.train_sid.values[has]).all())) if not SMOKE else {}
    assert SMOKE or (i2['n_sid'] == i2['n_pool_and_train'] and i2['sid_match']), i2
    zero_fp = int((np.load(P / 'pool_fp.npy', mmap_mode='r').max(1) == 0).sum())
    rok = np.load(d / 'res/fragnet/rec_ok.npy')
    co = np.load(d / 'res/analog_struct/pool_coresmi_off.npy')   # pack_strings: offsets は len+1
    assert len(co) == n + 1, (len(co), n)
    info = dict(which=which, n=n, I2=i2, fp_all_zero=zero_fp, rec_ok=dict(zip(*[x.tolist() for x in np.unique(rok, return_counts=True)])),
                empty_core=float(np.mean(np.diff(co) == 0)), secs=round(time.time() - T0))
    assert zero_fp <= 0.01 * n
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(info, open((S2 if SMOKE else EV) / f'tables_{which}.json', 'w'), indent=1, default=str)
    log(info)


def _key_chunk(args):
    smis, _ = args
    chem = G.mods()['chem']
    return dict(k=[chem.score_key(s) for s in smis])


def step_trainkey():
    """train_structs の key を rdkit 2026.3.3 (.venv、公式 metric の pin) で作り直す。2025.3.6 の tautomer canonical は 53 行 (0.02%) で
    違い、v2 の train_structs・pool_meta の key は 2026.3.3 の値 (I2 が 41 行で割れた原因、p103_s2_i2diag.py)。他の列は版に依らず 1.0。"""
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    f = TR_DIR / 'pool/train_structs.parquet'
    df = pd.read_parquet(f)
    k = pmap(_key_chunk, df.smiles.astype(str).tolist(), [None] * len(df))['k']
    assert all(x is not None for x in k)
    old = df.key.astype(str).values
    df['key'] = k
    n_ch = int((old != df.key.values).sum())
    df.to_parquet(f, index=False)
    json.dump(dict(rdkit=rdBase.rdkitVersion, n=len(df), n_changed=n_ch), open(TR_DIR / 'pool/key_r26.json', 'w'), indent=1)
    log(f'train key を 2026.3.3 で作り直した: {len(df)} 行、変わった行 {n_ch}')


def _props_chunk(args):
    smis, _ = args
    chem = G.mods()['chem']
    return dict(p=[chem.mol_props(s) for s in smis])


def step_compare():
    """tables_train・tables_v2 と Ahmed の表を全行照合 (表ごとに行の一致率、ファイルの sha が同じか)。"""
    import hashlib
    out = {}

    def rows_eq_fixed(a, b):
        a = np.load(a, mmap_mode='r'); b = np.load(b, mmap_mode='r')
        if a.shape != b.shape:
            return dict(shape_mine=list(a.shape), shape_ref=list(b.shape), rate=0.0)
        e = (np.asarray(a) == np.asarray(b)).reshape(len(a), -1).all(1)
        return dict(rate=float(e.mean()), n_diff=int((~e).sum()), first_diff=np.flatnonzero(~e)[:10].tolist())

    def rows_eq_ragged(va, oa, vb, ob, floaty):
        va = np.load(va, mmap_mode='r'); oa = np.load(oa); vb = np.load(vb, mmap_mode='r'); ob = np.load(ob)
        if len(oa) != len(ob):
            return dict(rate=0.0, n_mine=len(oa) - 1, n_ref=len(ob) - 1)
        ok = np.diff(oa) == np.diff(ob)
        e = ok.copy()
        idx = np.flatnonzero(ok)
        va = np.asarray(va); vb = np.asarray(vb)
        for i in idx:
            x = va[oa[i]:oa[i + 1]]; y = vb[ob[i]:ob[i + 1]]
            if floaty:
                e[i] = bool(np.all(np.abs(x.astype(np.float64) - y.astype(np.float64)) <= 1e-6 * np.abs(y.astype(np.float64))))
            else:
                e[i] = bool(np.array_equal(x, y))
        return dict(rate=float(e.mean()), n_diff=int((~e).sum()), first_diff=np.flatnonzero(~e)[:10].tolist())

    def sha(p):
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    V2D = S2 / 'tables_v2'; A = G.RES
    # train
    mine = pd.read_parquet(TR_DIR / 'pool/train_structs.parquet'); ref = pd.read_parquet(G.V2 / 'train_structs.parquet')
    tcol = {}
    for c in ref.columns:
        if c == 'mass':
            tcol[c] = float(np.mean(np.abs(mine[c].values - ref[c].values) <= 1e-6 * ref[c].values))
        else:
            tcol[c] = float(np.mean(mine[c].astype(str).values == ref[c].astype(str).values))
    out['train_structs'] = dict(n_mine=len(mine), n_ref=len(ref), col_rate=tcol)
    out['fp_bits_equal'] = bool(np.array_equal(np.load(TR_DIR / 'pool/fp_bits.npy'), np.load(G.V2 / 'fp_bits.npy')))
    out['train_fp_sel'] = rows_eq_fixed(TR_DIR / 'pool/train_fp_sel.npy', G.V2 / 'train_fp_sel.npy')
    for w, D in (('train', TR_DIR), ('pool', V2D)):
        for f in ('hash', 'num', 'fvec'):
            out[f'as_{w}_{f}'] = rows_eq_fixed(D / f'res/analog_struct/{w}_{f}.npy', A / f'analog_struct/{w}_{f}.npy')
        for f in ('el', 'core'):
            out[f'as_{w}_{f}smi'] = rows_eq_ragged(D / f'res/analog_struct/{w}_{f}smi_buf.npy', D / f'res/analog_struct/{w}_{f}smi_off.npy',
                                                  A / f'analog_struct/{w}_{f}smi_buf.npy', A / f'analog_struct/{w}_{f}smi_off.npy', False)
    mm = pd.read_parquet(V2D / 'pool/pool_meta.parquet'); rm = pd.read_parquet(G.V2 / 'pool_meta.parquet')
    out['meta'] = dict(formula=float((mm.formula.values == rm.formula.values).mean()),
                       n_heavy=float((mm.n_heavy.values == rm.n_heavy.values).mean()),
                       mass=float(np.mean(np.abs(mm.mass.values - rm.mass.values) <= 1e-6 * rm.mass.values)))
    out['pool_fp'] = rows_eq_fixed(V2D / 'pool/pool_fp.npy', G.V2 / 'pool_fp.npy')
    out['pool_frag'] = rows_eq_ragged(V2D / 'pool/pool_frag_mass.npy', V2D / 'pool/pool_frag_off.npy',
                                      G.V2 / 'pool_frag_mass.npy', G.V2 / 'pool_frag_off.npy', True)
    out['f2_cap'] = rows_eq_fixed(V2D / 'res/frag2/pool_cap.npy', A / 'frag2/pool_cap.npy')
    out['f2_caps_txt_equal'] = open(V2D / 'res/frag2/caps.txt').read() == open(A / 'frag2/caps.txt').read()
    out['f2_f1'] = rows_eq_ragged(V2D / 'res/frag2/pool_f1_mass.npy', V2D / 'res/frag2/pool_f1_off.npy',
                                  A / 'frag2/pool_f1_mass.npy', A / 'frag2/pool_f1_off.npy', True)
    out['fn_rec_ok'] = rows_eq_fixed(V2D / 'res/fragnet/rec_ok.npy', A / 'fragnet/rec_ok.npy')
    for k in ('atom', 'bond'):
        o = 'aoff' if k == 'atom' else 'boff'
        out[f'fn_rec_{k}'] = rows_eq_ragged(V2D / f'res/fragnet/rec_{k}.npy', V2D / f'res/fragnet/rec_{o}.npy',
                                           A / f'fragnet/rec_{k}.npy', A / f'fragnet/rec_{o}.npy', False)
    files = [('pool/pool_fp.npy', G.V2 / 'pool_fp.npy'), ('pool/pool_frag_mass.npy', G.V2 / 'pool_frag_mass.npy'),
             ('res/frag2/pool_cap.npy', A / 'frag2/pool_cap.npy'), ('res/fragnet/rec_atom.npy', A / 'fragnet/rec_atom.npy'),
             ('res/analog_struct/pool_hash.npy', A / 'analog_struct/pool_hash.npy')]
    out['file_sha_equal'] = {f: sha(V2D / f) == sha(r) for f, r in files}
    rates = {k: v['rate'] for k, v in out.items() if isinstance(v, dict) and 'rate' in v}
    rates.update({f'meta_{k}': v for k, v in out['meta'].items()})
    rates.update({f'train_structs_{k}': v for k, v in out['train_structs']['col_rate'].items()})
    out['min_rate'] = min(rates.values()); out['fails_0995'] = {k: v for k, v in rates.items() if v < 0.995}
    out['gate_0b_pass'] = not out['fails_0995'] and out['fp_bits_equal'] and out['f2_caps_txt_equal']
    json.dump(out, open(EV / 'g0b_full.json', 'w'), indent=1)
    log({k: round(v, 6) for k, v in rates.items()}); log('fails', out['fails_0995'], 'pass', out['gate_0b_pass'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['train', 'trainkey', 'pool', 'check', 'compare'])
    ap.add_argument('--which', choices=['v2', 'v1'])
    a = ap.parse_args()
    G.setup(stub=(a.step == 'trainkey'))   # trainkey は .venv (numba 無し、score_key は numba を使わない)
    if a.step == 'train':
        step_train()
    elif a.step == 'trainkey':
        step_trainkey()
    elif a.step == 'check':
        step_check(a.which)
    elif a.step == 'pool':
        step_pool(a.which)
    else:
        step_compare()
