"""PROP-103 段 2 (I11): engine 1 の学習行の query (PROP-100 の queries.parquet) の pid・drop_pids を pool_v1 の pid に付け直す (.venv、rdkit 2026.3.3)。

queries.parquet の pid・drop_pids は v2-pool の行番号。pool_v1 は pid を振り直したので、p100_prep.py と同じ規則を pool_v1 に当て直す:
  pid       = pool_v1 の train_sid == sid の行 (train_sid は自前の train 表の sid、gate 0-b で v2 と全行一致)
  drop_pids = pool_v1 の ±30 ppm (正解の構造の mass) で formula が正解と同じかつ metric key が truth_keys に入る行
              (pool_v1 の key 列 = builder が casmi.metric で作った値で選び、拾った行は全部・外した行は 1% を SMILES の metric key で確かめる)
[I5 / R10] pid ∈ drop_pids を assert。v2 の drop の key の集合 (v2 の pool_meta の key) と v1 の drop の key の集合を query ごとに比べて数える
  (pool_v1 だけ・v2 だけの key)。
出力: data/processed/p103/s2/queries_v1.parquet (git 外、列は queries.parquet と同じ + pid_v2・drop_pids_v2)、
      experiments/evidence/p103-s2/i11_queries.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_s2_i11.py
"""
import json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(WT, 'data'))
sys.path.insert(0, os.path.join(WT, 'src'))
from casmi import metric  # noqa: E402

Q_IN = os.path.join(MAIN, 'processed/p100/queries.parquet')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
V1 = os.path.join(MAIN, 'processed/p103/s2/tables_v1/pool')
TT = os.path.join(MAIN, 'processed/p103/s2/tables_train/pool')
OUT = os.path.join(MAIN, 'processed/p103/s2/queries_v1.parquet')
EV = os.path.join(WT, 'experiments/evidence/p103-s2/i11_queries.json')
CHECK_P = 0.01   # 窓の同じ formula の行のうち key 列で外した行の metric key を確かめる割合 (全行は ~数時間、v1 の key 列は casmi.metric の値)


def main():
    assert metric.rdkit_version_ok()
    t0 = time.time()
    Q = pd.read_parquet(Q_IN)
    v1 = pd.read_parquet(os.path.join(V1, 'pool_meta.parquet'), columns=['pid', 'key', 'smiles', 'formula', 'mass', 'train_sid'])
    v2 = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['pid', 'key'])
    st = pd.read_parquet(os.path.join(TT, 'train_structs.parquet'), columns=['sid', 'formula', 'mass'])
    assert (v1.pid.values == np.arange(len(v1))).all() and (v2.pid.values == np.arange(len(v2))).all()
    v2key = v2.key.values
    sid2pid = {int(s): int(p) for s, p in zip(v1.train_sid, v1.pid) if s >= 0}
    st_form = dict(zip(st.sid.astype(int), st.formula)); st_mass = dict(zip(st.sid.astype(int), st.mass))
    o = np.argsort(v1.mass.values, kind='stable')
    pm_mass, pm_pid = v1.mass.values[o], v1.pid.values[o]
    pm_smi, pm_form, pm_key = v1.smiles.values[o], v1.formula.values[o], v1.key.values[o]
    cnt = dict(n_kept=0, no_pool_v1=0, same_keyset=0, v1_only_key=0, v2_only_key=0, multi_drop_v1=0, n_window_formula=0,
               n_window_checked=0, keycol_miss_metric_hit=0, n_drop_checked=0, drop_metric_mismatch=0)
    rng = np.random.default_rng(0)
    diffs = []
    new_pid, new_drop = [], []
    for r in Q.itertuples():
        if r.drop != '':
            new_pid.append(int(r.pid)); new_drop.append([]); continue
        cnt['n_kept'] += 1
        sid = int(r.sid)
        pid = sid2pid.get(sid, -1)
        if pid < 0:
            cnt['no_pool_v1'] += 1
            raise AssertionError(f'{r.molecule_id}: 正解の sid {sid} が pool_v1 に無い')
        tk = set(r.truth_keys)
        ms = st_mass[sid]; lo = np.searchsorted(pm_mass, ms * (1 - 30e-6)); hi = np.searchsorted(pm_mass, ms * (1 + 30e-6))
        drop = []
        for p, x, fo, kc in zip(pm_pid[lo:hi], pm_smi[lo:hi], pm_form[lo:hi], pm_key[lo:hi]):
            if fo != st_form[sid]:
                continue
            cnt['n_window_formula'] += 1
            if kc in tk:
                drop.append(int(p))
            elif rng.random() < CHECK_P:          # key 列で外した行の抜き取り: SMILES の metric key でも外れることを確かめる
                cnt['n_window_checked'] += 1
                if metric.metric_key(x) in tk:
                    cnt['keycol_miss_metric_hit'] += 1
        for p in drop:                            # 拾った行は全部 SMILES の metric key でも確かめる
            cnt['n_drop_checked'] += 1
            if metric.metric_key(v1.smiles.values[p]) not in tk:
                cnt['drop_metric_mismatch'] += 1
        drop = sorted(drop)
        assert pid in drop, (r.molecule_id, '正解の pid が key の照合で拾えない (pool_v1)')
        k1 = set(v1.key.values[drop]); k2 = set(v2key[list(r.drop_pids)])
        if k1 == k2:
            cnt['same_keyset'] += 1
        else:
            cnt['v1_only_key'] += int(bool(k1 - k2)); cnt['v2_only_key'] += int(bool(k2 - k1))
            diffs.append(dict(molecule_id=r.molecule_id, v1_only=sorted(k1 - k2), v2_only=sorted(k2 - k1)))
        cnt['multi_drop_v1'] += int(len(drop) > 1)
        new_pid.append(pid); new_drop.append(drop)
    Q['pid_v2'] = Q['pid']; Q['drop_pids_v2'] = Q['drop_pids']
    Q['pid'] = new_pid; Q['drop_pids'] = new_drop
    keep = Q[Q['drop'] == '']
    assert cnt['keycol_miss_metric_hit'] == 0 and cnt['drop_metric_mismatch'] == 0, cnt
    assert len(keep) == cnt['n_kept'] and all(p in d for p, d in zip(keep.pid, keep.drop_pids))
    # [R10] v2 の pid の使い回しを塞ぐ: 付け直した pid の key = v2 の pid の key (同じ構造) を全行で確かめる
    same_struct = (v1.key.values[keep.pid.values] == v2key[keep.pid_v2.values])
    assert same_struct.all(), int((~same_struct).sum())
    Q.to_parquet(OUT + '.tmp', index=False); os.replace(OUT + '.tmp', OUT)
    rep = dict(cnt=cnt, n_queries=len(Q), pid_changed=int((keep.pid != keep.pid_v2).sum()), pid_key_same=int(same_struct.sum()),
               diffs=diffs[:50], n_diffs=len(diffs), out=OUT, secs=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(EV), exist_ok=True)
    json.dump(rep, open(EV, 'w'), indent=1, ensure_ascii=False)
    print('[p103 i11]', json.dumps({k: v for k, v in rep.items() if k != 'diffs'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
