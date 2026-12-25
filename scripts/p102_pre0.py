"""PROP-102 段 0 の前の検査 (.venv、rdkit 2026.3.3、CPU 数分)。

(b) §1.2 検査 (1): 行 v2 の query 候補 (PROP-100 の行の query + J-np 250 + J-alt) のうち、正解の構造 (metric key が同じ train の構造全部) の
    spectrum が query の library の外にもある (= class 1 が c2 と違う、p100_rows の c1_left_spectra0 の逆) 数を数える。
    J-alt は 正解が v2-pool にある・読む panel (E180 400・1,172・MB116) と同じ key か ECFP4 2048 Tc ≥ 0.85 の兄弟でない・既存の query と key が重ならない
    もの。拘束: 既存 + J-np + J-alt の class 1 の合計 ≥ 1,500 でなければ行 v2 を作らない
(c) R8: Ahmed の fragnet の学習集合 (res/fragnet/sets.pkl の sid) と derivation の表 (prior_tables.pkl) に J-np の正解が入る数
出力: experiments/evidence/p102-pre0/pre0.json、data/processed/p102/pre0_cands.parquet (git 外、分子ごとの表)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_pre0.py
"""
import json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

SPEC = os.path.join(MAIN, 'processed/p042/local/mb116/kroot/kaggle/working/work')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
FE4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code/fe_v4/res')
OUT = os.path.join(MAIN, 'processed/p102'); EV = os.path.join(ROOT, 'experiments/evidence/p102-pre0')
RPANELS = {'e180_400': 'processed/p033/panels/e180_400', 'e180_rest1172': 'processed/p033/panels/e180_rest1172',
           'mb116': 'processed/p033/panels/mb116'}


def main():
    assert metric.rdkit_version_ok()
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    sm = pd.read_parquet(os.path.join(SPEC, 'spec_meta.parquet'), columns=['sid', 'lib'])
    sm_sid = sm.sid.values.astype(np.int64); sm_lib = sm.lib.values
    st = pd.read_parquet(os.path.join(V2, 'train_structs.parquet'), columns=['sid', 'key', 'smiles'])
    st['mkey'] = pd.read_parquet(os.path.join(MAIN, 'processed/p100/train_mkeys.parquet')).set_index('sid').mkey.reindex(st.sid).values
    assert st.mkey.notna().mean() > 0.99
    mk2sids = st.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
    sid_mk = dict(zip(st.sid.astype(int), st.mkey))
    # sid -> 持つ library の集合
    sl = pd.DataFrame(dict(sid=sm_sid, lib=sm_lib)).drop_duplicates()
    sid_libs = sl.groupby('sid').lib.apply(lambda x: set(map(int, x))).to_dict()
    pm = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['train_sid', 'pid'])
    sid2pid = {int(s): int(p) for s, p in zip(pm.train_sid, pm.pid) if s >= 0}

    def key_libs(keys):
        out = set()
        for k in keys:
            for s in mk2sids.get(k, []):
                out |= sid_libs.get(s, set())
        return out

    rep = dict()
    # 既存の query (PROP-100) の class 1
    Q = pd.read_parquet(os.path.join(MAIN, 'processed/p100/queries.parquet'))
    Q = Q[Q['drop'] == '']
    c1_old = [bool(key_libs(list(tk)) - set(map(int, libs))) for tk, libs in zip(Q.truth_keys, Q.libs)]
    rep['old'] = dict(n=int(len(Q)), c1_real=int(sum(c1_old)), by_panel={p: int(np.sum(np.array(c1_old)[Q.panel.values == p])) for p in Q.panel.unique()})
    used_keys = set(k for tk in Q.truth_keys for k in tk)
    print('既存', rep['old'], f'{time.time() - t0:.0f}s', flush=True)

    # 読む panel の正解 (key と ECFP4)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rkeys, rfps = set(), []
    for p, d in RPANELS.items():
        T = pd.read_parquet(os.path.join(MAIN, d, 'truth.parquet'))
        for s in T.smiles:
            rkeys.add(metric.metric_key(s)); m = Chem.MolFromSmiles(s)
            if m is not None:
                rfps.append(gen.GetFingerprint(m))

    rows = []
    for pn in ('j_np', 'j_alt'):
        d = os.path.join(MAIN, 'processed/p096/panels', pn)
        te = pd.read_parquet(os.path.join(d, 'test.parquet'), columns=['molecule_id', 'spectrum_id'])
        tr = pd.read_parquet(os.path.join(d, 'truth.parquet'))
        T = dict(zip(tr.molecule_id.astype(str), tr.smiles))
        cnt = dict(n=0, multi_sid=0, no_pool=0, read_key=0, read_sibling=0, used_key=0, kept=0, c1_real=0)
        for mid, g in te.groupby('molecule_id', sort=False):
            mid = str(mid); cnt['n'] += 1
            ridx = g.spectrum_id.astype(np.int64).values
            sids = set(sm_sid[ridx].tolist()); libs = sorted(set(map(int, sm_lib[ridx].tolist())))
            r = dict(molecule_id=mid, panel=pn, libs=libs, n_spec=len(ridx), drop='', c1_real=False, n_other_libs=0)
            if len(sids) != 1:
                cnt['multi_sid'] += 1; r['drop'] = 'multi_sid'; rows.append(r); continue
            sid = int(next(iter(sids)))
            tk = sorted({metric.metric_key(T[mid]), sid_mk.get(sid)} - {None})
            r.update(sid=sid, truth_keys=tk)
            if sid2pid.get(sid, -1) < 0:
                cnt['no_pool'] += 1; r['drop'] = 'no_pool'; rows.append(r); continue
            if set(tk) & rkeys:
                cnt['read_key'] += 1; r['drop'] = 'read_key'; rows.append(r); continue
            m = Chem.MolFromSmiles(T[mid])
            if m is not None and max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), rfps)) >= 0.85:
                cnt['read_sibling'] += 1; r['drop'] = 'read_sibling'; rows.append(r); continue
            if set(tk) & used_keys:
                cnt['used_key'] += 1; r['drop'] = 'used_key'; rows.append(r); continue
            other = key_libs(tk) - set(libs)
            r['c1_real'] = bool(other); r['n_other_libs'] = len(other)
            cnt['kept'] += 1; cnt['c1_real'] += int(bool(other))
            if pn == 'j_np':
                used_keys |= set(tk)     # J-np を先に入れ、J-alt と key が重ならないように
            rows.append(r)
        rep[pn] = cnt
        print(pn, cnt, f'{time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(rows)
    R['truth_keys'] = [x if isinstance(x, list) else [] for x in R.get('truth_keys', [[]] * len(R))]
    R.to_parquet(os.path.join(OUT, 'pre0_cands.parquet'), index=False)
    tot = rep['old']['c1_real'] + rep['j_np']['c1_real'] + rep['j_alt']['c1_real']
    rep['c1_total_available'] = int(tot)
    rep['gate_1500'] = 'pass' if tot >= 1500 else 'fail'
    rep['jalt_needed_for_1500'] = int(max(0, 1500 - rep['old']['c1_real'] - rep['j_np']['c1_real']))

    # (c) R8: fragnet の学習集合・derivation の表に J-np の正解が入る数
    jnp = pd.read_parquet(os.path.join(MAIN, 'processed/p096/panels/j_np/truth.parquet'))
    jkeys = set(metric.metric_key(s) for s in jnp.smiles) - {None}
    sets = pickle.load(open(os.path.join(FE4, 'fragnet/sets.pkl'), 'rb'))
    fs_sid = np.array([int(x['sid']) for x in sets]); fs_pid = np.array([int(x['pid']) for x in sets])
    pid2sid = {p: s for s, p in sid2pid.items()}
    sid_ok = float(np.mean([pid2sid.get(p, -9) == s for s, p in zip(fs_sid, fs_pid)]))
    fs_keys = set(sid_mk.get(int(s)) for s in fs_sid) - {None}
    # decoy の pid (dec) に J-np の正解が入るか (decoy として学習されると逆向きの記憶)
    dec = np.concatenate([np.asarray(x['dec'], np.int64) for x in sets])
    dec_sid = set(pid2sid[int(p)] for p in np.unique(dec) if int(p) in pid2sid)
    dec_keys = set(sid_mk.get(s) for s in dec_sid) - {None}
    pt = pickle.load(open(os.path.join(FE4, 'derivation/prior_tables.pkl'), 'rb'))
    rep['r8'] = dict(
        jnp_truth_keys=len(jkeys),
        fragnet=dict(n_sets=len(sets), sid_pid_consistent=round(sid_ok, 4), n_struct_keys=len(fs_keys),
                     jnp_in_truth_sets=len(jkeys & fs_keys), jnp_in_decoys=len(jkeys & dec_keys),
                     parts={p: int(sum(x['part'] == p for x in sets)) for p in ('A', 'B', 'V')},
                     jnp_in_truth_by_part={p: len(jkeys & set(sid_mk.get(int(x['sid'])) for x in sets if x['part'] == p)) for p in ('A', 'B', 'V')}),
        derivation=dict(meta={k: (v if not isinstance(v, float) else round(v, 4)) for k, v in pt['meta'].items()},
                        countable=False,
                        note='表は変換ごとの率と Morgan 環境 id の集計だけで親の構造を持たない → J-np の正解が入る数は数えられない。'
                             'docstring: COCONUT の親から train-fold 外の key を除いて作った = 親は Ahmed の train-fold の key だけ'))
    rep['secs'] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(EV, 'pre0.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
