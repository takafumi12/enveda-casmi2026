"""PROP-103 段 2 (司令の決定 (A)、10-26): pool_v1 の行の並びを v2-pool と同じ規則に替える (ledger p103-s2-order-rule で前登録)。

規則 (`rule_order`): float64 mass の昇順 → 同じ mass の中は train の行 (train_sid >= 0) が先 → train の中は train_sid の昇順 →
COCONUT だけの行 (train_sid = -1) は後、その中は key の昇順 (v2 の COCONUT だけの行の中の規則は分からないので key)。

段:
  probe  tables_v2 の行 (v2-pool の pid 順) に同じ規則を当て、v2 の pid 順と比べる (identity)。外れは全部「同じ mass の COCONUT だけの組の中」
         であることを assert し、その組の中の順を候補の副キー (key・smiles・np_likeness) で説明できる割合を記述 → evidence p103-s2/order_probe.json
  apply  tables_v1 (旧 = (mass, key) の並び) を tables_v1_mk に移し、全ての行揃えの表を規則の並びに置き換えて tables_v1 に書く
         (表は SMILES の決定的な関数なので builder を再走せず行を並べ替える。新[i] = 旧[perm[i]])。p102s1_v1 の pool_mkeys・pool_skel も
         同じ perm で (旧は p102s1_v1_mk)。検査: 新の pool_meta が規則の順・pid = arange、行ごとに旧と一致 (固定長・可変長とも全行)、I1・I2
         (p103_s2_tables.step_check) → evidence p103-s2/order_apply.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_reorder.py probe|apply
"""
import json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MR = Path('/path/to/enveda')
S2 = (MR / 'data/processed/p103/s2').resolve()
EV = ROOT / 'experiments/evidence/p103-s2'
T0 = time.time()

FIXED = ['pool/pool_fp.npy', 'res/analog_struct/pool_hash.npy', 'res/analog_struct/pool_num.npy', 'res/analog_struct/pool_fvec.npy',
         'res/frag2/pool_cap.npy', 'res/fragnet/rec_ok.npy', 'pop/pool_lsid.npy', 'pop/pool_lpmid.npy', 'pop/pool_lsid_pass1.npy']
RAGGED = [('pool/pool_frag_mass.npy', 'pool/pool_frag_off.npy'), ('res/frag2/pool_f1_mass.npy', 'res/frag2/pool_f1_off.npy'),
          ('res/analog_struct/pool_elsmi_buf.npy', 'res/analog_struct/pool_elsmi_off.npy'),
          ('res/analog_struct/pool_coresmi_buf.npy', 'res/analog_struct/pool_coresmi_off.npy'),
          ('res/fragnet/rec_atom.npy', 'res/fragnet/rec_aoff.npy'), ('res/fragnet/rec_bond.npy', 'res/fragnet/rec_boff.npy')]
COPY = ['pool/fp_bits.npy', 'res/frag2/caps.txt']


def log(*a):
    print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)


def rule_order(m):
    """規則の並び (旧の行の番号の列)。lexsort は最後のキーが主。"""
    tr = m.train_sid.values >= 0
    sid = np.where(tr, m.train_sid.values, np.iinfo(np.int64).max)
    return np.lexsort((m.key.values.astype(str), sid, ~tr, m.mass.values.astype(np.float64)))


def probe():
    m = pd.read_parquet(S2 / 'tables_v2/pool/pool_meta.parquet', columns=['key', 'smiles', 'mass', 'train_sid', 'np_likeness', 'pid'])
    assert (m.pid.values == np.arange(len(m))).all()
    o = rule_order(m)
    bad = np.flatnonzero(o != np.arange(len(m)))
    tr = m.train_sid.values >= 0
    # 外れの行は全部 COCONUT だけ、かつ同じ mass の組 (≥ 2 行) の中
    mass = m.mass.values
    grp_n = pd.Series(mass).map(pd.Series(mass).value_counts()).values
    bad_rows = np.union1d(bad, o[bad])
    out = dict(n=len(m), n_pos_diff=int(len(bad)), pos_same_rate=float(1 - len(bad) / len(m)),
               bad_all_coconut_only=bool((~tr[bad_rows]).all()), bad_all_in_mass_ties=bool((grp_n[bad_rows] >= 2).all()))
    # 同じ mass の組の中で、train 先・sid 順が成り立つ割合 (組単位)
    df = pd.DataFrame(dict(mass=mass, tr=tr, sid=m.train_sid.values, pid=m.pid.values, key=m.key.values.astype(str),
                           smi=m.smiles.values.astype(str), npl=m.np_likeness.values))
    g = df[grp_n >= 2].groupby('mass', sort=False)
    n_grp = n_trfirst = n_sidord = n_mixed = 0
    co_grp = co_key = co_smi = co_npl = 0
    for _, x in g:
        x = x.sort_values('pid'); n_grp += 1
        t = x.tr.values
        if t.any() and (~t).any():
            n_mixed += 1
            n_trfirst += int(t[:t.sum()].all())
        if t.sum() >= 2:
            s = x.sid.values[t]; n_sidord += int((np.diff(s) > 0).all())
        c = x[~x.tr]
        if len(c) >= 2:
            co_grp += 1
            co_key += int((c.key.values[:-1] <= c.key.values[1:]).all())
            co_smi += int((c.smi.values[:-1] <= c.smi.values[1:]).all())
            v = c.npl.values
            co_npl += int(np.all(np.nan_to_num(v[:-1], nan=-1e9) <= np.nan_to_num(v[1:], nan=-1e9)))
    out.update(mass_tie_groups=n_grp, mixed_groups=n_mixed, mixed_train_first=n_trfirst,
               train_sid_sorted_groups=n_sidord, coconut_only_groups=co_grp,
               coconut_only_sorted_by=dict(key=co_key, smiles=co_smi, np_likeness=co_npl),
               mass_sorted=bool((np.diff(mass) >= 0).all()))
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(EV / 'order_probe.json', 'w'), indent=1)
    log(out)
    assert out['mass_sorted'] and out['bad_all_coconut_only'] and out['bad_all_in_mass_ties'], out


def permute_ragged(buf, off, perm):
    ln = np.diff(off)[perm]
    noff = np.zeros(len(perm) + 1, np.int64); np.cumsum(ln, out=noff[1:])
    idx = np.repeat(off[:-1][perm] - noff[:-1], ln) + np.arange(noff[-1])
    return buf[idx], noff


def apply():
    old, new = S2 / 'tables_v1_mk', S2 / 'tables_v1'
    if not old.exists():
        assert new.exists()
        new.rename(old)
        log('tables_v1 → tables_v1_mk')
    assert not (new / 'pool/pool_meta.parquet').exists(), '新の tables_v1 が既にある'
    m = pd.read_parquet(old / 'pool/pool_meta.parquet')
    assert (m.pid.values == np.arange(len(m))).all()
    perm = rule_order(m)
    nm = m.iloc[perm].reset_index(drop=True)
    nm['pid'] = np.arange(len(nm), dtype=np.int64)
    assert (rule_order(nm) == np.arange(len(nm))).all()
    rep = dict(n=len(m), rows_moved=int((perm != np.arange(len(m))).sum()))
    for d in ('pool', 'res/analog_struct', 'res/frag2', 'res/fragnet', 'pop'):
        (new / d).mkdir(parents=True, exist_ok=True)
    nm.to_parquet(new / 'pool/pool_meta.parquet', index=False)
    for f in FIXED:
        a = np.load(old / f)
        assert len(a) == len(m), f
        b = a[perm]; np.save(new / f, b)
        assert np.array_equal(b[np.argsort(perm)], a), f
        log(f, b.shape)
    for fb, fo in RAGGED:
        buf, off = np.load(old / fb), np.load(old / fo)
        assert len(off) == len(m) + 1 and off[-1] == len(buf), fb
        nb, no = permute_ragged(buf, off, perm)
        # 行ごとの一致: 新の行 i = 旧の行 perm[i] (全行、長さと中身)
        assert np.array_equal(np.diff(no), np.diff(off)[perm]), fb
        bb, oo = permute_ragged(nb, no, np.argsort(perm))
        assert np.array_equal(bb, buf) and np.array_equal(oo, off), fb
        np.save(new / fb, nb); np.save(new / fo, no)
        log(fb, nb.shape)
    for f in COPY:
        shutil.copy2(old / f, new / f)
    # p102s1_v1 (pool_mkeys = pool_meta の key 列・pool_skel = 行揃えの骨格)
    po, pn = S2 / 'p102s1_v1_mk', S2 / 'p102s1_v1'
    if not po.exists():
        pn.rename(po); pn.mkdir()
    k = np.load(po / 'pool_mkeys.npy', allow_pickle=True)
    assert (k == m.key.values).all()
    np.save(pn / 'pool_mkeys.npy', k[perm])
    assert (np.load(pn / 'pool_mkeys.npy', allow_pickle=True) == nm.key.values).all()
    if (po / 'pool_skel.npy').exists():
        sk = np.load(po / 'pool_skel.npy', allow_pickle=True); assert len(sk) == len(m)
        np.save(pn / 'pool_skel.npy', sk[perm])
    ex = po / 'exclude_keys.parquet'
    tgt = ex.resolve() if ex.is_symlink() else ex
    (pn / 'exclude_keys.parquet').unlink(missing_ok=True)
    os.symlink(tgt, pn / 'exclude_keys.parquet') if ex.is_symlink() else shutil.copy2(ex, pn / 'exclude_keys.parquet')
    rep['p102s1'] = sorted(os.listdir(pn))
    # 規則の記述: 同じ mass の組のうち train と COCONUT が混ざる組で train が先 (旧と新)
    sys.path.insert(0, str(HERE))
    import p103_s2_tables as T
    T.step_check('v1')
    rep['I1_I2'] = json.load(open(EV / 'tables_v1.json'))
    json.dump(rep, open(EV / 'order_apply.json', 'w'), indent=1, default=str)
    log(rep)


if __name__ == '__main__':
    {'probe': probe, 'apply': apply}[sys.argv[1]]()
