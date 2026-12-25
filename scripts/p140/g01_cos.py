"""PROP-140 段 0 G0-1 (擬似の質、.venv、CPU): GLACIER の擬似 (実測の CE で予測) と実測の cosine。

集合 = jobs_g01.parquet (roles_v2 upstream ∩ MSG の外 ∩ np_score > 0 ∩ [M+H]+ 実測あり、2,000 構造・4,799 本、ps_jobs.py)。
予測 = pred_g01.parquet (p003_fwd_predict.py --model glacier、ジョブ = 実測 1 本)。
前処理は δ の GLACIER の列 (casmi26-glacier/gl_runner.py) に合わせる:
  予測 = post (m/z 4 桁で MAX 融合 → 上位 100 → 最大 1)、実測 = clean_peaks を 2 回 (floor 0.001・上位 512・≤ prec + 2)
  一致 = entropy_sim と同じ並びの走査 (0.01 Da か 20 ppm の大きい方)。
量: cos = 一致した peak の強度の積の和 / (‖予測‖ ‖実測‖) (強度は最大 1 のまま、冪 1)。記述に entropy_sim (δ の列そのもの、prep_query)。
参照 = 同じ構造の別の library の実測どうし (2 library 以上の構造、library の対ごとに 1 本ずつ、同じ前処理・同じ一致)。
CI = 構造の塊の bootstrap 2,000 回の 95% (中央値)。線 (p140-rule の g01): 上端 < 0.30、または上端 < 参照の中央値 × 0.5 で止める。
出力: experiments/evidence/p140-g01/g01.json・data/processed/p140/g01/cos_per_spec.parquet
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p140/g01_cos.py
"""
import importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

DATA = os.path.realpath(os.path.join(ROOT, 'data'))
PR = os.path.join(DATA, 'processed')
PS = os.path.join(PR, 'p140', 'pseudo')
GLR = os.path.join(PR, 'kaggle_assets/casmi26-p026-b420-assets/casmi26-glacier/gl_runner.py')
EV = os.path.join(ROOT, 'experiments/evidence/p140-g01')
OUT = os.path.join(PR, 'p140', 'g01')
NB, BSEED = 2000, 20261108
TOL, PPM = 0.01, 20.0


def load_glr():
    """gl_runner.py の関数 (clean_peaks・prep_query・entropy_sim・post) を読む (numba が無ければ gl_runner 自身が素の python に落ちる)"""
    spec = importlib.util.spec_from_file_location('gl_runner_p140', GLR)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for f in ('clean_peaks', 'prep_query', 'entropy_sim', 'post', 'prep_spectrum'):
        assert hasattr(m, f), f
    return m


def cos_match(am, ai, bm, bi):
    """entropy_sim と同じ走査で一致を取り、一致した強度の積の和 / ノルムの積"""
    n, m = len(am), len(bm)
    if n == 0 or m == 0:
        return 0.0
    i = j = 0; dot = 0.0
    while i < n and j < m:
        t = max(TOL, am[i] * PPM * 1e-6); d = am[i] - bm[j]
        if d < -t:
            i += 1
        elif d > t:
            j += 1
        else:
            dot += ai[i] * bi[j]; i += 1; j += 1
    return float(dot / (np.linalg.norm(ai) * np.linalg.norm(bi)))


def read_rows(rows):
    f = pq.ParquetFile(os.path.join(DATA, 'raw/train.parquet'))
    rows = np.sort(np.unique(np.asarray(rows, np.int64)))
    out = {}; off = 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        sel = rows[(rows >= off) & (rows < off + n)]
        if len(sel):
            t = f.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ingest_lib', 'inchikey14'])
            t = t.take(pd.Index(sel - off).values)
            for r, mz, it, p, lib in zip(sel, t['ms2_mzs'].to_pylist(), t['ms2_normalized_intensities'].to_pylist(),
                                         t['precursor_mz'].to_pylist(), t['ingest_lib'].to_pylist()):
                out[int(r)] = (np.asarray(mz, np.float64), np.asarray(it, np.float64), float(p), lib)
        off += n
    assert len(out) == len(rows), (len(out), len(rows))
    return out


def boot_median_ci(vals, cl):
    vals = np.asarray(vals, float); cl = np.asarray(cl)
    u, inv = np.unique(cl, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(u))]
    rng = np.random.default_rng(BSEED); meds = np.empty(NB)
    for b in range(NB):
        pick = rng.integers(0, len(u), len(u))
        meds[b] = np.median(np.concatenate([vals[idx[k]] for k in pick]))
    return float(np.median(vals)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def main():
    G = load_glr()
    J = pd.read_parquet(os.path.join(PS, 'jobs_g01.parquet'))
    P = pd.read_parquet(os.path.join(PS, 'pred_g01.parquet'))
    J = J.merge(P, on='job', validate='one_to_one')
    rep = dict(n_jobs=int(len(J)), n_struct=int(J.key.nunique()), status=J.status.value_counts().to_dict())
    R = read_rows(J.row.values)
    assert all(R[int(r)][3] == lib for r, lib in zip(J.row, J.ingest_lib)), 'row と ingest_lib が合わない'

    def real(r):
        mz, it, p, _ = R[int(r)]
        m1, i1 = G.clean_peaks(mz, it, p, 0.001, 512, 2.0)
        return G.clean_peaks(m1.astype(np.float64), i1.astype(np.float64), p, 0.001, 512, 2.0)

    rows = []
    for x in J.itertuples(index=False):
        if x.status != 'ok' or x.mz is None:
            continue
        pm, pi = G.post(np.stack([np.asarray(x.mz, np.float32), np.asarray(x.it, np.float32)], 1))
        rm, ri = real(x.row)
        c = cos_match(pm.astype(np.float64), pi.astype(np.float64), rm.astype(np.float64), ri.astype(np.float64))
        qm, qp = G.prep_query(rm.astype(np.float64), ri.astype(np.float64), G.FLOOR, G.TOPK, G.POWER, G.ENTW)
        cm, cp = G.prep_query(pm.astype(np.float64), pi.astype(np.float64), G.FLOOR, G.TOPK, G.POWER, G.ENTW)   # gl_runner L744 と同じ
        es = float(G.entropy_sim(qm, qp, cm, cp, TOL, PPM))
        rows.append(dict(key=x.key, row=int(x.row), lib=x.ingest_lib, instr=str(x.instrument_type), ce=float(x.ce),
                         n_pred=int(len(pm)), n_real=int(len(rm)), cos=c, ent=es))
    S = pd.DataFrame(rows)
    assert len(S) > 0.9 * len(J), ('予測のある本が 9 割に満たない', len(S), len(J))
    assert (S.cos > 0).mean() > 0.2, '一致 0 の本が 8 割を超える (配線切れの疑い)'
    # 参照: 同じ構造の別 library の実測どうし (library の対ごとに先頭の 1 本ずつ)
    ref = []
    for k, g in J.groupby('key'):
        libs = g.drop_duplicates('ingest_lib')
        if len(libs) < 2:
            continue
        sp = [real(r) for r in libs.row]
        for a in range(len(sp)):
            for b in range(a + 1, len(sp)):
                ref.append(dict(key=k, lib_a=libs.ingest_lib.iloc[a], lib_b=libs.ingest_lib.iloc[b],
                                cos=cos_match(sp[a][0].astype(np.float64), sp[a][1].astype(np.float64),
                                              sp[b][0].astype(np.float64), sp[b][1].astype(np.float64))))
    Rf = pd.DataFrame(ref)
    med, lo, hi = boot_median_ci(S.cos.values, S.key.values)
    rmed, rlo, rhi = boot_median_ci(Rf.cos.values, Rf.key.values)
    stop = bool(hi < 0.30 or hi < 0.5 * rmed)
    emed, elo, ehi = boot_median_ci(S.ent.values, S.key.values)
    rep.update(n_spec_scored=int(len(S)), n_struct_scored=int(S.key.nunique()),
               cos=dict(median=round(med, 4), ci95=[round(lo, 4), round(hi, 4)], mean=round(float(S.cos.mean()), 4),
                        frac_zero=round(float((S.cos == 0).mean()), 4)),
               ref_real_real=dict(n_pairs=int(len(Rf)), n_struct=int(Rf.key.nunique()) if len(Rf) else 0,
                                  median=round(rmed, 4), ci95=[round(rlo, 4), round(rhi, 4)]),
               entropy_sim_descr=dict(median=round(emed, 4), ci95=[round(elo, 4), round(ehi, 4)]),
               line='上端 < 0.30、または上端 < 参照の中央値 × 0.5 で止める', half_ref=round(0.5 * rmed, 4),
               stop=stop, verdict='止める (線の下)' if stop else '通る',
               by_lib={k: dict(n=int(len(g)), cos_median=round(float(g.cos.median()), 4)) for k, g in S.groupby('lib')},
               by_instr={k: dict(n=int(len(g)), cos_median=round(float(g.cos.median()), 4))
                         for k, g in S.groupby('instr') if len(g) >= 30},
               by_ce={f'{lo_}-{hi_}': dict(n=int(len(g)), cos_median=round(float(g.cos.median()), 4))
                      for (lo_, hi_), g in ((b, S[(S.ce >= b[0]) & (S.ce < b[1])]) for b in ((0, 20), (20, 35), (35, 50), (50, 1e9)))
                      if len(g)})
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    S.to_parquet(os.path.join(OUT, 'cos_per_spec.parquet'), index=False)
    json.dump(rep, open(os.path.join(EV, 'g01.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
