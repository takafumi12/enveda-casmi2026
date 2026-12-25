"""PROP-147 段 3: lane rm の表 (tab_r_rm) で「注入の key と表の key が違う」行 (keyne、本走 434 行) の原因を切り分ける (.venv、CPU)。
tab_r_rm は注入の行を候補の表の行に位置で付ける (put_e1、delta_tab_r・tab_r_hx と同じ)。keyne の行が配線の誤り (並びのずれ・別の候補) か、
同じ候補に engine 1 と casmi.metric が別の key を付けただけ (互変異性の扱い、hx 428 行・H 96 行と同じ型) かを、次の 5 つで確かめる:
  (1) 位置で付けた行の SMILES が注入の記録の SMILES と文字列で同じ (全行、keyne の行も)
  (2) keyne の行の表の key = casmi.metric の key (SMILES から付け直す)
  (3) keyne の行の注入の key がその問いの他の行の表の key に居るか (並びのずれなら居る)
  (4) keyne の行の正解の旗 (y) と、C2 の正解の行に library の点が載るか (tab_r_rm の lib0 の落としの対象か)
  (5) 問いごと・構造ごとの集中 (hx の率と比べる)
→ experiments/evidence/p147-s3/keyne_rm.json
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/rm_keyne.py
"""
import glob, json, os, pickle, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RMR = os.path.join(PR, 'p147/rm')
EV = os.path.join(ROOT, 'experiments/evidence/p147-s3')


def main():
    from casmi import metric as MT
    T = pd.read_parquet(os.path.join(RMR, 'feat120/rm.parquet'), columns=['molecule_id', 'key', 'smiles', 'y', 'lib'])
    T['molecule_id'] = T.molecule_id.astype(str)
    M = pd.read_parquet(os.path.join(RMR, 'panel/meta.parquet'), columns=['molecule_id', 'hide', 'kind', 'key']); M['molecule_id'] = M.molecule_id.astype(str)
    MK = M.set_index('molecule_id')
    rows, smi_ne_all, n_rows = [], 0, 0
    fs = sorted(glob.glob(os.path.join(RMR, 'hfeat_m/rm_up1_inj/c*of24.pkl'))); assert len(fs) == 24, len(fs)
    G = T.groupby('molecule_id', sort=False).indices
    for f in fs:
        d = pickle.load(open(f, 'rb'))
        cols = d['meta']['cols']; il = cols.index('lib_max')
        for q, r in d['rec'].items():
            ii = G[q]; ok = np.asarray(r['ok'], bool); jj = ii[ok]
            ks, ss = np.asarray(r['key']), np.asarray(r['smiles'])
            assert len(ks) == len(jj) == len(ss)
            tk, ts = T.key.values[jj], T.smiles.values[jj]
            smi_ne_all += int((ts != ss).sum()); n_rows += len(jj)
            ne = np.where(tk != ks)[0]
            tset = set(T.key.values[ii])
            for e in ne:
                rows.append(dict(mol=q, hide=MK.hide[q], kind=MK.kind[q], truth_key=MK.key[q], tkey=tk[e], ikey=ks[e], tsmi=ts[e], ismi=ss[e],
                                 smi_eq=bool(ts[e] == ss[e]), ikey_in_mol=bool(ks[e] in tset), y=bool(T.y.values[jj[e]]),
                                 lib_inj=float(r['M'][e, il]), lib_tab=float(T.lib.values[jj[e]])))
        del d
    X = pd.DataFrame(rows)
    assert len(X) > 0, 'keyne の行が 0 (読み込みの誤り?)'
    # (2) 表の key = casmi.metric の key
    mk = {s: MT.metric_key(s) for s in set(X.tsmi) | set(X.ismi)}
    X['mkey'] = X.tsmi.map(mk); X['mkey_i'] = X.ismi.map(mk)
    res = dict(prop='PROP-147', id='p147-s3', stage='段 3 lane rm: tab_r_rm の keyne 434 行の原因の切り分け',
               rows_all=n_rows, smiles_ne_all_rows=smi_ne_all, keyne_rows=len(X), keyne_frac=len(X) / n_rows,
               smi_eq=int(X.smi_eq.sum()), tkey_eq_metric_key=int((X.tkey == X.mkey).sum()), ikey_eq_metric_key=int((X.ikey == X.mkey).sum()),
               ikey_in_other_rows_of_mol=int(X.ikey_in_mol.sum()),
               same_structure_metric=int((X.mkey == X.mkey_i).sum()), same_structure_metric_ikey_in_mol=int(((X.mkey == X.mkey_i) & X.ikey_in_mol).sum()),
               diff_structure=X[X.mkey != X.mkey_i][['mol', 'tkey', 'ikey', 'mkey', 'mkey_i', 'ikey_in_mol', 'y']].to_dict('records'), mols=int(X.mol.nunique()), tkeys=int(X.tkey.nunique()),
               truth_rows=int(X.y.sum()), truth_rows_c2=int((X.y & (X.hide == 'h')).sum()),
               truth_rows_c2_lib_pos=int((X.y & (X.hide == 'h') & ((X.lib_inj > 0) | (X.lib_tab > 0))).sum()),
               by_hide=X.hide.value_counts().to_dict(), by_kind=X.kind.value_counts().to_dict(),
               top_mols=Counter(X.mol).most_common(5), top_tkeys=Counter(X.tkey).most_common(5),
               ref=dict(hx_tab_r_hx=[428, 744623], hx_O=[429, 744623], h=[96, 147600], ev1=[74, 122602]),
               truth_examples=X[X.y][['mol', 'hide', 'kind', 'tkey', 'ikey', 'lib_inj']].head(10).to_dict('records'),
               examples=X[['mol', 'tkey', 'ikey']].head(8).to_dict('records'))
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'keyne_rm.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ('examples', 'truth_examples', 'diff_structure')}, ensure_ascii=False, default=str))
    print(json.dumps(res['truth_examples'][:5], ensure_ascii=False, default=str))
    print('diff_structure', len(res['diff_structure']), json.dumps(res['diff_structure'][:6], ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
