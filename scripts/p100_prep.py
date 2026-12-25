"""PROP-100 準備: engine 1 の ranker を学び直す行の query (H ∪ J-e180) を固定する (.venv、rdkit 2026.3.3)。

query = PROP-096 の panel (data/processed/p096/panels/{h,j_e180}、spectrum は eval-protocol §2.2 の seed 固定の抽出、spectrum_id = train.parquet の行)。
各 query について:
  - spectrum の行 → engine 1 の library の sid・lib (spec cache の spec_meta、train.parquet と同じ行順)。1 query の行は 1 構造であることを assert
  - 正解の pool の pid (v2-pool の train_sid == sid)。無ければ c1/c2 の正例が作れないので除く (数える)
  - 正解の metric key (casmi.metric、採点と同じ)
  - 読む panel (E180 400・1,172・MB116・J-np = jnp_c1) と構造が同じ (metric key) か ECFP4 2048 の Tc ≥ 0.85 の兄弟なら除く
    (H は p096_prep で同じ規則で選ばれているので J-e180 側だけが実際に効く。両方に当てて数える)
出力: data/processed/p100/queries.parquet (git 外)・experiments/evidence/p100-prep/prep.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p100_prep.py
"""
import json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

def _mk(chunk):
    from casmi import metric as _m
    return [_m.metric_key(x) for x in chunk]


def mkeys(smiles, workers):
    from multiprocessing import get_context
    ch = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with get_context('spawn').Pool(workers) as P:
        return [k for part in P.map(_mk, ch) for k in part]


SPEC = os.path.join(MAIN, 'processed/p042/local/mb116/kroot/kaggle/working/work')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
OUT = os.path.join(MAIN, 'processed/p100'); EV = os.path.join(ROOT, 'experiments/evidence/p100-prep')
QPANELS = {'h': 'processed/p096/panels/h', 'j_e180': 'processed/p096/panels/j_e180'}
RPANELS = {'e180_400': 'processed/p033/panels/e180_400', 'e180_rest1172': 'processed/p033/panels/e180_rest1172',
           'mb116': 'processed/p033/panels/mb116', 'j_np': 'processed/p096/panels/j_np'}


def main():
    assert metric.rdkit_version_ok()
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    sm = pd.read_parquet(os.path.join(SPEC, 'spec_meta.parquet'), columns=['sid', 'lib', 'mode', 'adduct'])
    st = pd.read_parquet(os.path.join(V2, 'train_structs.parquet'), columns=['sid', 'key', 'smiles'])
    pm = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['key', 'train_sid', 'pid', 'smiles'])
    sid2pid = {int(s): int(p) for s, p in zip(pm.train_sid, pm.pid) if s >= 0}
    sid_smi = dict(zip(st.sid.astype(int), st.smiles))
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    # [設計レビュー B2] 隠す・外すは metric key 単位: train の全構造の metric key (同じ key を共有する sid を全部隠す)
    mkc = os.path.join(OUT, 'train_mkeys.parquet')          # 275,810 構造の metric key (作るのに ~20 分) のキャッシュ
    if os.path.exists(mkc):
        st['mkey'] = pd.read_parquet(mkc).set_index('sid').mkey.reindex(st.sid).values
    else:
        st['mkey'] = mkeys(list(st.smiles), workers)
        st[['sid', 'mkey']].to_parquet(mkc, index=False)
    sid_mk = dict(zip(st.sid.astype(int), st.mkey))
    mk2sids = st.groupby('mkey').sid.apply(lambda x: sorted(map(int, x))).to_dict()
    rep_share = int((st.groupby('mkey').sid.transform('size') > 1).sum())
    print('train の metric key', len(st), '共有する sid', rep_share, f'{time.time() - t0:.0f}s', flush=True)
    pmass = pm.merge(pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['pid', 'mass', 'formula']), on='pid')
    pmass = pmass.sort_values('mass'); pm_mass = pmass.mass.values; pm_pid = pmass.pid.values; pm_smi = pmass.smiles.values; pm_form = pmass.formula.values
    st_form = dict(zip(st.sid.astype(int), pd.read_parquet(os.path.join(V2, 'train_structs.parquet'), columns=['formula']).formula.values))
    st_mass = dict(zip(st.sid.astype(int), pd.read_parquet(os.path.join(V2, 'train_structs.parquet'), columns=['mass']).mass.values))
    # 読む panel の正解 (metric key と ECFP4)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rkeys, rfps, rn = set(), [], {}
    for p, d in RPANELS.items():
        T = pd.read_parquet(os.path.join(MAIN, d, 'truth.parquet'))
        rn[p] = len(T)
        for s in T.smiles:
            rkeys.add(metric.metric_key(s))
            m = Chem.MolFromSmiles(s)
            if m is not None:
                rfps.append(gen.GetFingerprint(m))
    rows, rep = [], dict(read_panels=rn, n_read_keys=len(rkeys))
    for qp, d in QPANELS.items():
        te = pd.read_parquet(os.path.join(MAIN, d, 'test.parquet'), columns=['molecule_id', 'spectrum_id', 'adduct', 'ionization_mode'])
        tr = pd.read_parquet(os.path.join(MAIN, d, 'truth.parquet'))
        T = dict(zip(tr.molecule_id.astype(str), tr.smiles))
        cnt = dict(n=0, multi_sid=0, no_pool=0, same_key=0, sibling=0, kept=0, key_mismatch_struct=0, multi_hide_sid=0, multi_drop_pid=0)
        for mid, g in te.groupby('molecule_id', sort=False):
            mid = str(mid); cnt['n'] += 1
            ridx = g.spectrum_id.astype(np.int64).values
            sids = set(sm.sid.values[ridx].tolist()); libs = sorted(set(sm.lib.values[ridx].tolist()))
            r = dict(molecule_id=mid, panel=qp, rows=ridx.tolist(), n_spec=len(ridx), libs=libs, sid=-1, pid=-1, truth_smiles=T[mid],
                     truth_key=metric.metric_key(T[mid]), drop='')
            if len(sids) != 1:
                cnt['multi_sid'] += 1; r['drop'] = 'multi_sid'; rows.append(r); continue
            sid = int(next(iter(sids))); r['sid'] = sid
            # 正解の key = panel の正解 SMILES (train の normalized_smiles) の key と、pool・library の構造の SMILES の key の和集合
            # (同じ構造でも互変異性の書き方で metric key が割れる例がある: H_53294 のアミド / イミド酸)
            r['truth_keys'] = sorted({r['truth_key'], sid_mk[sid]} - {None})
            if sid_mk[sid] != r['truth_key']:
                cnt['key_mismatch_struct'] += 1
            pid = sid2pid.get(sid, -1); r['pid'] = pid
            if pid < 0:
                cnt['no_pool'] += 1; r['drop'] = 'no_pool'; rows.append(r); continue
            if set(r['truth_keys']) & rkeys:
                cnt['same_key'] += 1; r['drop'] = 'read_key'; rows.append(r); continue
            m = Chem.MolFromSmiles(T[mid])
            if m is not None and max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), rfps)) >= 0.85:
                cnt['sibling'] += 1; r['drop'] = 'read_sibling'; rows.append(r); continue
            cnt['kept'] += 1; rows.append(r)
            r['hide_sids'] = sorted({sid} | {x for k in r['truth_keys'] for x in mk2sids.get(k, [])})
            # pool の ±30 ppm (engine の窓 10 ppm・fallback 30 ppm を覆う) で正解と同じ metric key の pid を全部 (c3 で外す)
            ms = st_mass[sid]; lo = np.searchsorted(pm_mass, ms * (1 - 30e-6)); hi = np.searchsorted(pm_mass, ms * (1 + 30e-6))
            r['drop_pids'] = sorted(int(p) for p, x, fo in zip(pm_pid[lo:hi], pm_smi[lo:hi], pm_form[lo:hi])
                                if fo == st_form[sid] and metric.metric_key(x) in r['truth_keys'])
            assert pid in r['drop_pids'], (mid, '正解の pid が key の照合で拾えない')
        kept = [x for x in rows if x['panel'] == qp and x['drop'] == '']
        cnt['multi_hide_sid'] = sum(len(x['hide_sids']) > 1 for x in kept); cnt['multi_drop_pid'] = sum(len(x['drop_pids']) > 1 for x in kept)
        rep[qp] = cnt
        print(qp, cnt, f'{time.time() - t0:.0f}s', flush=True)
    Q = pd.DataFrame(rows)
    for c in ('hide_sids', 'drop_pids'):
        Q[c] = [x if isinstance(x, list) else [] for x in Q[c]] if c in Q else [[] for _ in range(len(Q))]
    Q['truth_keys'] = [x if isinstance(x, list) else [k] for x, k in zip(Q['truth_keys'] if 'truth_keys' in Q else [None] * len(Q), Q.truth_key)]
    # [R10a] H と J-e180 で正解の重なる query は 2 本目以降を除く (同じ構造の group が行に 2 回入らないように)
    dup = (Q['drop'] == '') & Q.duplicated('truth_key', keep='first') & (Q['drop'] == '')
    rep['dup_truth_key_dropped'] = int(dup.sum())
    Q.loc[dup, 'drop'] = 'dup_key'
    keep = Q[Q['drop'] == '']
    assert keep.truth_key.notna().all() and len(keep) >= 2500, len(keep)
    assert not keep.truth_key.duplicated().any()
    rep['kept_total'] = int(len(keep)); rep['train_sid_sharing_key'] = rep_share
    rep['n_spec_kept'] = int(keep.n_spec.sum()); rep['secs'] = round(time.time() - t0)
    Q.to_parquet(os.path.join(OUT, 'queries.parquet'), index=False)
    json.dump(rep, open(os.path.join(EV, 'prep.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
