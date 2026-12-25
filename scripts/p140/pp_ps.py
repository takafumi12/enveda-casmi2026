"""PROP-140 段 0a の後段 (.venv、CPU): GLACIER の擬似の予測 (pred_ps_{0,1}.parquet) を Q の学習の peak store の形にする。

前処理は実測と同じ `casmi.channels.pubfp.prep_peaks` (p008_pp_pub.py と同じ)。precursor = COCONUT の mass + 1.007276 ([M+H]+)。
入力メタ: ad = [M+H]+、**ins = 5 (擬似の専用の印、実測の 0〜4 と分ける)**、ce = ジョブの CE (40 / 60 eV)、mode = +1。
正例 = ジョブの key (PS、pool_v1 の key14)。予測できない構造 (status ≠ ok) と前処理で空になった行は数えて落とす。
assert: 予測できない構造の割合 ≤ 5% (§3.4、超えたら止めて司令に返す) / 全ジョブの status が数えられる / 行の key が全部 ps_keys に居る
11-12 (3 回目): PS は roles_v1 の structs.key (smiles_orig から作った key) で train を外したが、trainer の正例は split_v2 の groups の
  metric_key (normalized_smiles から作った key)。同じ構造が tautomer の書き方で別の key になる train の構造が 11 あり、うち 2 構造
  (QJCAHUHGEGJAFK・QQRYIWIIYOZAJV) の groups 側の key が PS に居た → p008 の load_pseudo の assert で落ちた。
  ここで groups の metric_key (全 fold) に居る PS の構造を外す (数は pp_ps.json の n_struct_train_metric_key、≤ 5% を assert)。
  ps_keys.parquet (p140-g00・p140-rule の PS の定義) は替えない
出力: data/processed/p140/pseudo/pp_ps.npz (mz・it・off・prec・ad・ins・ce・mode・key・pidx)・experiments/evidence/p140-rule/pp_ps.json
usage: scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p140/pp_ps.py [--shards 0,1]
"""
import argparse, json, os, sys
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from casmi.channels.pubfp import ADDUCT_IX, prep_peaks  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
PS = os.path.join(PR, 'p140', 'pseudo')
EV = os.path.join(ROOT, 'experiments/evidence/p140-rule')
PROTON = 1.007276
INS_PSEUDO = 5


def work(args):
    mzl, itl, prec = args
    out = []
    for m, i, p in zip(mzl, itl, prec):
        a, b = prep_peaks(np.asarray(m, np.float32), np.asarray(i, np.float32), float(p))
        out.append((a.astype(np.float32), b.astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--shards', default='0,1'); ap.add_argument('--out', default=os.path.join(PS, 'pp_ps.npz'))
    a = ap.parse_args()
    keys = pd.read_parquet(os.path.join(PS, 'ps_keys.parquet'))
    co = pd.read_parquet(os.path.join(PR, 'candidate_db/coconut_2026-10.parquet'), columns=['key', 'mass'])
    co['key'] = co.key.str[:14]; mass = co.drop_duplicates('key').set_index('key').mass
    rep = dict(shards={})
    J = []
    for s in a.shards.split(','):
        j = pd.read_parquet(os.path.join(PS, f'jobs_ps_{s}.parquet'))
        p = pd.read_parquet(os.path.join(PS, f'pred_ps_{s}.parquet'))
        assert len(p) == len(j) and set(p.job) == set(j.job), s
        j = j.merge(p, on='job', validate='one_to_one')
        rep['shards'][s] = dict(n=int(len(j)), status=j.status.value_counts().to_dict())
        J.append(j)
    J = pd.concat(J, ignore_index=True)
    # trainer の正例の key の空間 (split_v2 groups の metric_key、全 fold) で train に居る PS の構造を外す
    tk = set(pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['metric_key']).metric_key.dropna())
    xk = sorted(set(keys.key) & tk)
    rep['n_struct_train_metric_key'] = len(xk); rep['keys_train_metric_key'] = xk
    assert len(xk) <= 0.05 * len(keys), ('train の metric_key に居る PS の構造が 5% を超える → 司令に返す', len(xk))
    J = J[~J.key.isin(set(xk))].reset_index(drop=True)
    bad_struct = J.groupby('key').status.apply(lambda x: (x != 'ok').all())
    rep['n_struct'] = int(len(bad_struct)); rep['n_struct_unpredicted'] = int(bad_struct.sum())
    rep['frac_struct_unpredicted'] = round(float(bad_struct.mean()), 5)
    assert rep['frac_struct_unpredicted'] <= 0.05, ('予測できない構造が 5% を超える (§3.4) → 司令に返す', rep)
    J = J[J.status.eq('ok') & J.mz.notna()].reset_index(drop=True)
    assert J.key.isin(set(keys.key)).all()
    J['prec'] = J.key.map(mass).astype(float) + PROTON
    assert J.prec.notna().all()
    n = len(J); CH = 20000
    tasks = [(J.mz.values[i:i + CH].tolist(), J.it.values[i:i + CH].tolist(), J.prec.values[i:i + CH]) for i in range(0, n, CH)]
    with get_context('spawn').Pool(int(os.environ.get('CASMI_MAX_WORKERS', 8))) as pool:
        res = [x for part in pool.map(work, tasks) for x in part]
    lens = np.array([len(x[0]) for x in res], np.int64)
    ok = lens > 0
    rep['n_rows_pred'] = int(n); rep['n_rows_empty_after_prep'] = int((~ok).sum())
    off = np.zeros(int(ok.sum()) + 1, np.int64); off[1:] = np.cumsum(lens[ok])
    k2p = keys.set_index('key').pidx
    Jk = J[ok].reset_index(drop=True)
    np.savez(a.out, mz=np.concatenate([res[i][0] for i in np.nonzero(ok)[0]]), it=np.concatenate([res[i][1] for i in np.nonzero(ok)[0]]),
             off=off, prec=Jk.prec.values.astype(np.float32), ad=np.full(len(Jk), ADDUCT_IX['[M+H]+'], np.int16),
             ins=np.full(len(Jk), INS_PSEUDO, np.int8), ce=Jk.ce.values.astype(np.float32), mode=np.ones(len(Jk), np.float32),
             key=Jk.key.values.astype('U14'), pidx=Jk.key.map(k2p).values.astype(np.int64))
    rep.update(n_rows=int(len(Jk)), n_struct_rows=int(Jk.key.nunique()), ce=Jk.ce.value_counts().to_dict(),
               peaks_per_row=dict(zip(['p10', 'p50', 'p90'], [float(x) for x in np.percentile(lens[ok], [10, 50, 90])])))
    os.makedirs(EV, exist_ok=True)
    json.dump(rep, open(os.path.join(EV, 'pp_ps.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
