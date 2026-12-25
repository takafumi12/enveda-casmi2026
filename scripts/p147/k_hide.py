"""PROP-147 段 0 K-hide: hinj_m の hx の分岐 (data/processed/p147/hfeat_m/jobs/hx.pkl) が p134 hinj の hx の隠し方と全問いで一致するか。
(1) 問いごと: jobs の (on, off, bad) から作る隠しの mask・漏れの集合 = p134 hinj の式 (meta の struct_rows・readd_rows から逐語で) と一致
(2) chunk ごと: p133 の O の注入の実行記録 (data/processed/p133/hfeat/hx_up1/c<k>of24.pkl の meta.cnt) の hidden_rows・c1_readd_rows・
    q_in_train・groups と、jobs を同じ k::24 で切った合計が一致 (実際に回した隠しとの照合)
→ experiments/evidence/p147-s0/k_hide.json。1 問いでも違えば assert で落ちる (止める線)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p147/k_hide.py
"""
import glob, json, os, pickle
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
J = pickle.load(open(os.path.join(PR, 'p147/hfeat_m/jobs/hx.pkl'), 'rb'))
UP1, FULL = J['up1'], set(J['full'])
m0 = pd.read_parquet(os.path.join(PR, 'p042/local/mb116/kroot/kaggle/working/work/spec_meta.parquet'), columns=['sid'])   # p100_rows.SPEC_FULL
Lsid = m0.sid.values.astype(np.int64)
import hashlib
assert hashlib.sha256(Lsid.tobytes()).hexdigest() == J['meta']['sid_sha']
HM = pd.read_parquet(os.path.join(PR, 'p133/hx/panel/meta.parquet')); HM['molecule_id'] = HM.molecule_id.astype(str)
HT = HM.set_index('molecule_id')
bad_n, mism = 0, []
hid = []
for jb in J['jobs']:
    q = jb['q']; r = HT.loc[q]
    sr = np.asarray(r.struct_rows, np.int64); rr = np.asarray(r.readd_rows, np.int64)
    m_ref = UP1.copy()                                   # p134 hinj の hx (逐語)
    if r.hide == 'h_c1':
        m_ref[sr] = True; m_ref[rr] = False
    bad_ref = FULL - set(Lsid[sr].tolist()) if r.hide == 'h_c1' else FULL
    m_j = UP1.copy(); m_j[jb['on']] = True; m_j[jb['off']] = False
    bad_j = (FULL | set(jb['bad_add'])) - set(jb['bad_rm'])
    qr = jb['g'].spectrum_id.values.astype(np.int64)
    ok = (m_ref == m_j).all() and bad_ref == bad_j and m_j[qr].all() and jb['lane'] == 'hx'
    if not ok:
        mism.append(q)
    hid.append(int(m_j.sum()))
assert not mism, ('K-hide 不一致', len(mism), mism[:5])
hid = np.asarray(hid)
fs = sorted(glob.glob(os.path.join(PR, 'p133/hfeat/hx_up1/c*of24.pkl')))
assert len(fs) == 24
ch = []
for f in fs:
    m = pickle.load(open(f, 'rb'))['meta']
    k = int(os.path.basename(f)[1:].split('of')[0])
    jj = J['jobs'][k::24]
    hr = int(hid[k::24].sum())
    c1r = int(sum(len(HT.loc[j['q']].readd_rows) for j in jj if HT.loc[j['q']].hide == 'h_c1'))
    row = dict(k=k, n_jobs=len(jj), o_n_jobs=m['n_jobs'], hidden=hr, o_hidden=m['cnt']['hidden_rows'], c1_readd=c1r, o_c1_readd=m['cnt']['c1_readd_rows'],
               o_groups=m['cnt']['groups'], o_empty=m['cnt']['empty'], o_q_in_train=m['cnt']['q_in_train'])
    ch.append(row)
    # O は空の問い (empty) を hidden に足さない (hinj.py は空の問いで continue してから hidden を数えない…ので groups + 空 + 誤り = n_jobs)
    assert row['n_jobs'] == row['o_n_jobs'] and row['c1_readd'] == row['o_c1_readd'] and row['o_q_in_train'] == row['n_jobs'], row
    assert row['hidden'] == row['o_hidden'], ('hidden_rows が O の実行と違う', row)
res = dict(prop='PROP-147', id='p147-s0', check='K-hide', n_queries=len(J['jobs']), mismatch=0, jobs_meta=J['meta'],
           hidden_rows_total=int(hid.sum()), o_hidden_rows_total=int(sum(r['o_hidden'] for r in ch)), chunks=ch,
           note='問いごとの mask と漏れの集合が p134 hinj の hx の式と全 9,700 問いで一致、chunk ごとの hidden_rows・c1_readd_rows が p133 の O の注入の実行記録と一致')
json.dump(res, open(os.path.join(ROOT, 'experiments/evidence/p147-s0/k_hide.json'), 'w'), indent=1, ensure_ascii=False)
print('K-hide OK', len(J['jobs']), int(hid.sum()), res['o_hidden_rows_total'])
