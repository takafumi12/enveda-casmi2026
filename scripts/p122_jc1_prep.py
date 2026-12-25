"""PROP-122 段 1c の前処理 (e1_J−、論点 6、.venv・CPU 数分): J-c1np (J-c1 (cap10) の J-np 250 群) の e1 の窓の行を engine 1 (p100_rows) で
作るための問いの表と library・pool の隠しを作る。J-c1 の模擬は p117_feat の j_c1 (A の集合の作り) と同じ:
  library = J 系 panel の group の全構造 (p116_r0.j_keys と同じ定義) の spectrum を隠し、J-c1 の group の jc1_reference の in_cap10 の行だけ戻す
  pool = train だけの行 (src == 1) で key が J の行を外す (p116 の pool_dropJ と同じ)。ただし正解の key (戻した行の構造の key) は残す
行の番号は engine 1 の spec cache (p042 mb116 の work) の Library と同じ (p112 e180_400 の work と sid・lib・precursor_mz が全行一致を確かめた)。
出力: data/processed/p122/jc1/{queries.parquet (p100_rows・p102_dcol の P103_QUERIES の型、panel = j_np), jmask.npz (jrows・jlib・drop_pids),
      readd.parquet (molecule_id・row・lib)}、experiments/evidence/p122-s1/jc1_prep.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p122_jc1_prep.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
WORK = os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work')
POOLM = os.path.join(PR, 'p103/s2/assets_v1d/casmi26-p071-assets/casmi26-v2-pool/pool_meta.parquet')
OUT = os.path.join(PR, 'p122/jc1')
EV = os.path.join(ROOT, 'experiments/evidence/p122-s1')
J_PANELS = ('J-e180', 'J-alt', 'J-np', 'J-c1')       # p116_r0.J_PANELS


def main():
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    J = set(g[g.group_id.isin(set(pn[pn.panel.isin(J_PANELS)].group_id))].metric_key.dropna().astype(str))
    assert len(J) > 3000, len(J)
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_np/test.parquet'), columns=['molecule_id', 'spectrum_id'])
    te['molecule_id'] = te.molecule_id.astype(str)
    p = pn[pn.panel == 'J-c1'].copy(); p['molecule_id'] = p.molecule_id.astype(str)
    p = p[p.molecule_id.isin(set(te.molecule_id))]
    assert len(p) == 250 and p.molecule_id.is_unique, len(p)
    meta = pd.read_parquet(os.path.join(WORK, 'spec_meta.parquet'), columns=['sid', 'lib'])
    st = pd.read_parquet(os.path.join(WORK, 'train_structs.parquet'), columns=['sid', 'key'])
    assert (st.sid.values == np.arange(len(st))).all(), 'train_structs の sid が位置と違う'
    lib_key = st.key.values.astype(object)[meta.sid.values]
    jrows = np.flatnonzero(np.isin(lib_key, list(J))).astype(np.int64)
    ref = pd.read_parquet(os.path.join(PR, 'splits/split_v2/jc1_reference.parquet'))
    ref = ref[ref.in_cap10]
    rows_g = {gg: d.row.values.astype(np.int64) for gg, d in ref.groupby('group_id')}
    gk = dict(zip(g.group_id, g.metric_key))
    qrows = {m: d.spectrum_id.values.astype(np.int64) for m, d in te.groupby('molecule_id')}
    rd, Q = [], []
    for m, gid, ts in zip(p.molecule_id, p.group_id, p.truth_smiles):
        rr = rows_g.get(gid, np.zeros(0, np.int64))
        assert not (set(rr.tolist()) & set(qrows[m].tolist())), (m, '戻す行に問いの spectrum')
        assert set(qrows[m].tolist()) <= set(jrows.tolist()), (m, '問いの spectrum が J の隠しに無い')
        tk = sorted(set(lib_key[rr].tolist()) | ({gk[gid]} if isinstance(gk.get(gid), str) else set()))
        rd += [(m, int(r), int(meta.lib.values[r])) for r in rr]
        Q.append(dict(molecule_id=m, panel='j_np', drop='', group_id=int(gid), truth_smiles=str(ts), truth_keys=tk,
                      rows=qrows[m].tolist(), n_spec=int(len(qrows[m])), n_readd=int(len(rr))))
    Q = pd.DataFrame(Q)
    pm = pd.read_parquet(POOLM, columns=['key', 'src', 'pid'])
    assert (pm.pid.values == np.arange(len(pm))).all(), 'pool の pid が位置と違う'
    dropJ = np.flatnonzero((pm.src.values == 1) & pm.key.isin(J).values).astype(np.int64)
    keep_by_mid = {m: np.flatnonzero(pm.key.isin(set(tk)).values & (pm.src.values == 1)) for m, tk in zip(Q.molecule_id, Q.truth_keys)}
    os.makedirs(OUT, exist_ok=True)
    Q.to_parquet(os.path.join(OUT, 'queries.parquet'), index=False)
    pd.DataFrame(rd, columns=['molecule_id', 'row', 'lib']).to_parquet(os.path.join(OUT, 'readd.parquet'), index=False)
    np.savez(os.path.join(OUT, 'jmask.npz'), jrows=jrows, jlib=meta.lib.values[jrows].astype(np.int64), drop_pids=dropJ)
    rep = dict(n_q=int(len(Q)), n_J_keys=len(J), n_jrows=int(len(jrows)), n_drop_pids=int(len(dropJ)),
               readd_per_q=dict(median=float(Q.n_readd.median()), zero=int((Q.n_readd == 0).sum()), max=int(Q.n_readd.max())),
               truth_keys_per_q_max=int(Q.truth_keys.map(len).max()),
               truth_pool_train_rows_kept=int(sum(len(v) for v in keep_by_mid.values())),
               spec_per_q_median=float(Q.n_spec.median()))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'jc1_prep.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p122 jc1 prep]', json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
