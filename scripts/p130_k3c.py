"""PROP-130 段 0 K3c (論点 18、.venv、CPU、数分): J-c1x の参照ありの型の妥当性。止める線にしない (外れたら司令へ)。
  (i) 評価と独立の参照か: J-c1x の戻した正解の参照 (p123/jc1x_e1/readd) と問いの spectrum (p096/panels/j_alt/test) を、
      作りの器 (engine の spmod.search・copy_pk) と別の自前の cosine (生の train.parquet の peak、0.01 Da の貪欲の対応) で照らし、
      写し (cos ≥ 0.99 かつ |precursor の差| ≤ 0.01) が 0 か (H8、不通過でも止めず記して司令へ)。同じ作りの J-c1np と並べる。戻した参照の library・装置・adduct の内訳と、作りの表 (p123/jc1x/rows) との整合
      (readd = rows の keep、r95 の行が 0、問いと同じ library の行が 0)
  (ii) 実際の C1 の難しさを再現しているか: 正解の e1_raw・lib・照合で 1 位の率・e1 で 1 位の率・e1 と照合の 1 位の合意の率・正解の順位の分布を
      J-c1x (全 / 主の問い) ・h_c1″・MM2-A・jnp_c1・J-c1np で並べる (p128/feat の表、A の集合に正解が居る分子)。
      線 (k0_rule_v2 と同じ rules_pre_v2 の k3c): J-c1x の照合で 1 位の率 − jnp_c1 > 0.1 → 「易しい例の側」(P2・P5 の登録し直し、司令へ)
1 位の定義 (同点の扱いを先に固定、memory candidate-window-rank-ties): 正解の行の点の最大 > 正解でない行の点の最大 (同点は 1 位に数えない)、
  点が欠け (NaN) の行は −inf。照合の 1 位はさらに正解の lib > 0。
出力: experiments/evidence/p130-k/k3c.json (集計値だけ)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_k3c.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RAW = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'raw/train.parquet')
EV = os.path.join(ROOT, 'experiments/evidence/p130-k')
FEAT = os.path.join(PR, 'p128/feat')
T0 = time.time()


def log(*a):
    print(f'[p130 k3c {time.time()-T0:.0f}s]', *a, flush=True)


def cos_greedy(m1, i1, m2, i2, tol=0.01):
    """自前の cosine: 強度の大きい対から 0.01 Da 以内の peak を 1 対 1 で対応させ、生の強度の内積 / ノルム"""
    if len(m1) == 0 or len(m2) == 0:
        return 0.0
    m1 = np.asarray(m1, float); i1 = np.asarray(i1, float); m2 = np.asarray(m2, float); i2 = np.asarray(i2, float)
    d = np.abs(m1[:, None] - m2[None, :])
    a, b = np.nonzero(d <= tol + 1e-9)
    if not len(a):
        return 0.0
    w = i1[a] * i2[b]
    o = np.argsort(-w, kind='stable')
    u1, u2, s = set(), set(), 0.0
    for k in o:
        x, y = a[k], b[k]
        if x in u1 or y in u2:
            continue
        u1.add(x); u2.add(y); s += w[k]
    return float(s / (np.sqrt((i1 ** 2).sum()) * np.sqrt((i2 ** 2).sum())))


def load_raw(need):
    need = np.unique(np.asarray(need, np.int64))
    pf = pq.ParquetFile(RAW)
    cols = ['ingest_lib', 'instrument_type', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode']
    rg_n = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
    starts = np.concatenate([[0], np.cumsum(rg_n)])
    got = []
    for g in range(len(rg_n)):
        sel = need[(need >= starts[g]) & (need < starts[g + 1])]
        if not len(sel):
            continue
        t = pf.read_row_group(g, columns=cols).to_pandas()
        t = t.iloc[sel - starts[g]].copy(); t.index = sel
        got.append(t)
    S = pd.concat(got)
    assert len(S) == len(need)
    return S


def copy_stats(rd, qrows, S, main_mids=None):
    """戻した行ごとに問いの spectrum (複数なら最大) との自前の cosine・m/z の一致の割合 (0.01 Da と 0.0005 Da、両向きの小さい方)・前駆体の差"""
    from p122_k1 import peak_frac
    qlib = {m: set(S.loc[v, 'ingest_lib']) for m, v in qrows.items()}
    rec = []
    for m, r in zip(rd.molecule_id.values, rd.row.values):
        R_ = S.loc[r]; rm = np.sort(np.asarray(R_.ms2_mzs, float))
        best = dict(cos=-1.0)
        for q in qrows[m]:
            Q_ = S.loc[q]; qm = np.sort(np.asarray(Q_.ms2_mzs, float))
            c = cos_greedy(Q_.ms2_mzs, Q_.ms2_normalized_intensities, R_.ms2_mzs, R_.ms2_normalized_intensities)
            if c > best['cos']:
                best = dict(cos=c, dprec=abs(float(Q_.precursor_mz) - float(R_.precursor_mz)), nq=len(qm),
                            pk=min(peak_frac(qm, rm), peak_frac(rm, qm)), pkx=min(peak_frac(qm, rm, tol=0.0005), peak_frac(rm, qm, tol=0.0005)))
        rec.append(dict(molecule_id=m, nr=len(rm), same_lib=R_.ingest_lib in qlib[m], **best))
    D = pd.DataFrame(rec)
    D['copy_cos'] = (D.cos >= 0.99) & (D.dprec <= 0.01)                     # H8 の字面の定義
    D['copy_exact'] = (D.pkx >= 0.9) & (D.dprec <= 0.01) & (D.cos >= 0.95)  # データの写し (m/z が 0.0005 Da まで同じ peak が 9 割以上)
    D['few_peaks'] = (D.nq <= 3) | (D.nr <= 3)
    o = dict(n_rows=int(len(D)), n_mol=int(D.molecule_id.nunique()), same_lib_as_query=int(D.same_lib.sum()),
             cos_q50_q90_q99=[round(float(x), 4) for x in np.percentile(D.cos, [50, 90, 99])],
             rows_cos_ge095=int((D.cos >= 0.95).sum()))
    for k in ('copy_cos', 'copy_exact'):
        C = D[D[k]]
        o[k] = dict(rows=int(len(C)), mols=int(C.molecule_id.nunique()), mol_frac=float(C.molecule_id.nunique() / D.molecule_id.nunique()),
                    few_peaks_rows=int(C.few_peaks.sum()), pk001_ge09_rows=int((C.pk >= 0.9).sum()))
        if main_mids is not None:
            o[k]['mols_in_main'] = int(C.molecule_id.isin(main_mids).sum() and C[C.molecule_id.isin(main_mids)].molecule_id.nunique())
            o[k]['main_n'] = int(len(main_mids))
    # 分子の中で戻した行が全部写し (= 写しでない参照が残らない) の分子
    allc = D.groupby('molecule_id').copy_exact.all()
    o['mols_all_readd_copy_exact'] = int(allc.sum())
    if main_mids is not None:
        o['mols_all_readd_copy_exact_in_main'] = int(allc[allc.index.isin(main_mids)].sum())
    return o, D


def part_i(main_mids):
    rd = pd.read_parquet(os.path.join(PR, 'p123/jc1x_e1/readd.parquet')); rd['molecule_id'] = rd.molecule_id.astype(str)
    rows = pd.read_parquet(os.path.join(PR, 'p123/jc1x/rows.parquet')); rows['molecule_id'] = rows.molecule_id.astype(str)
    qx = pd.read_parquet(os.path.join(PR, 'p123/jc1x_e1/queries.parquet')); qx['molecule_id'] = qx.molecule_id.astype(str)
    feat_m = set(pd.read_parquet(os.path.join(FEAT, 'j_c1x.parquet'), columns=['molecule_id']).molecule_id.astype(str))
    assert len(rd) > 1000 and rd.molecule_id.nunique() >= 450, ('readd が少ない', len(rd))
    assert feat_m <= set(rd.molecule_id), 'p128/feat/j_c1x の分子に戻す行が無いものがある'
    kk = rows[rows.keep & rows.molecule_id.isin(set(rd.molecule_id))].set_index(['molecule_id', 'row'])   # rows は J-alt の 502 分子、readd は特徴の在る 501
    rk = rd.set_index(['molecule_id', 'row'])
    out = dict(n_rows_keep_mol=int(rows[rows.keep].molecule_id.nunique()), readd_eq_rows_keep=bool(set(rk.index) == set(kk.index)),
               readd_r95_rows=int(rows.set_index(['molecule_id', 'row']).reindex(rk.index).r95.fillna(True).astype(bool).sum()))
    assert out['readd_eq_rows_keep'] and out['readd_r95_rows'] == 0, out
    # 比べる相手: J-c1np (J-np の 250 構造、同じ作りの模擬、p122/jc1)
    rn = pd.read_parquet(os.path.join(PR, 'p122/jc1/readd.parquet')); rn['molecule_id'] = rn.molecule_id.astype(str)
    qn = pd.read_parquet(os.path.join(PR, 'p122/jc1/queries.parquet')); qn['molecule_id'] = qn.molecule_id.astype(str)
    QX = {m: np.asarray(v, np.int64) for m, v in zip(qx.molecule_id, qx.rows)}
    QN = {m: np.asarray(v, np.int64) for m, v in zip(qn.molecule_id, qn.rows)}
    assert set(rd.molecule_id) <= set(QX) and set(rn.molecule_id) <= set(QN)
    S = load_raw(np.concatenate([rd.row.values, rn.row.values] + list(QX.values()) + list(QN.values())))
    # 整列の確かめ: J-c1x の問いの precursor が test.parquet と train.parquet の同じ行で一致
    te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'), columns=['molecule_id', 'spectrum_id', 'precursor_mz'])
    te = te[te.spectrum_id.isin(S.index)]
    assert len(te) > 1000 and np.abs(S.loc[te.spectrum_id.values, 'precursor_mz'].values - te.precursor_mz.values).max() < 1e-6, 'spectrum_id と train.parquet の行が揃わない'
    log('raw peaks', len(S))
    ox, DX = copy_stats(rd, QX, S, main_mids)
    on, DN = copy_stats(rn, QN, S)
    R = S.loc[rd.row.values]
    out.update(j_c1x=ox, j_c1np_same_construction=on,
               readd_lib=R.ingest_lib.value_counts().to_dict(), readd_instr_top=R.instrument_type.fillna('NaN').value_counts().head(8).to_dict(),
               readd_adduct_top=R.adduct.value_counts().head(6).to_dict(),
               query_instr_top=S.loc[np.concatenate(list(QX.values()))].instrument_type.fillna('NaN').value_counts().head(8).to_dict(),
               cos_def='自前の cosine (生の ms2_normalized_intensities、0.01 Da、強度の積の大きい対から 1 対 1)。作りの器の spmod.search とは別。'
                       'copy_cos = H8 の字面 (cos ≥ 0.99 かつ |Δprecursor| ≤ 0.01)、copy_exact = m/z が 0.0005 Da まで同じ peak が両向き 9 割以上 かつ cos ≥ 0.95 かつ |Δprecursor| ≤ 0.01 (データの写しの目安)')
    out['H8_pass'] = bool(ox['copy_cos']['rows'] == 0 and ox['same_lib_as_query'] == 0)
    log('part i', json.dumps({k: ox[k] for k in ('copy_cos', 'copy_exact', 'mols_all_readd_copy_exact')}, ensure_ascii=False),
        'J-c1np', json.dumps({k: on[k] for k in ('copy_cos', 'copy_exact')}, ensure_ascii=False))
    return out, DX


def top1(sub, col):
    """正解の行の点の最大 > 正解でない行の点の最大 (同点は 1 位でない)"""
    v = sub[col].astype(float).fillna(-np.inf)
    t = v[sub.y.values].max(); o = v[~sub.y.values].max() if (~sub.y.values).any() else -np.inf
    return bool(t > o), float(t)


def rank_of(sub, col):
    v = sub[col].astype(float).fillna(-np.inf).values; y = sub.y.values
    t = v[y].max()
    return int((v[~y] > t).sum() + 1)


def bins(r):
    r = np.asarray(r)
    return {'1': float((r == 1).mean()), '2-3': float(((r >= 2) & (r <= 3)).mean()), '4-10': float(((r >= 4) & (r <= 10)).mean()),
            '11-25': float(((r >= 11) & (r <= 25)).mean()), '>25': float((r > 25).mean())}


def difficulty(F, nm):
    F = F.copy(); F['molecule_id'] = F.molecule_id.astype(str)
    g = F.groupby('molecule_id', sort=False)
    has = g.y.any(); F = F[F.molecule_id.isin(has.index[has])]
    rec = []
    for m, sub in F.groupby('molecule_id', sort=False):
        lt, lv = top1(sub, 'lib'); et, ev = top1(sub, 'e1_raw')
        v_l = sub.lib.astype(float).fillna(-np.inf).values; v_e = sub.e1_raw.astype(float).fillna(-np.inf).values
        il, ie = int(np.argmax(v_l)), int(np.argmax(v_e))
        agree = bool(np.isfinite(v_l[il]) and v_l[il] > 0 and np.isfinite(v_e[ie]) and
                     (sub.key.values[il] == sub.key.values[ie]))
        rec.append(dict(lib_top1=bool(lt and lv > 0), e1_top1=et, agree=agree, agree_truth=bool(agree and sub.y.values[il]),
                        t_lib=lv, t_e1=ev, libmax=float(sub.ctx_libmax.iloc[0]) if 'ctx_libmax' in sub else np.nan,
                        r_lib=rank_of(sub, 'lib'), r_e1=rank_of(sub, 'e1_raw'), r_A=rank_of(sub, 'A_a'),
                        e1_ok=bool(np.isfinite(ev))))
    D = pd.DataFrame(rec)
    assert len(D) > 0 and D.e1_ok.any(), (nm, '正解に e1 の点が無い')
    q = lambda v: [round(float(x), 4) for x in np.nanpercentile(np.where(np.isfinite(v), v, np.nan), [25, 50, 75])]
    return dict(n_mol_truth_in_A=int(len(D)), lib_top1=float(D.lib_top1.mean()), e1_top1=float(D.e1_top1.mean()),
                agree=float(D.agree.mean()), agree_truth=float(D.agree_truth.mean()),
                truth_lib_q=q(D.t_lib.values), truth_lib_pos=float((D.t_lib > 0).mean()), truth_e1_raw_q=q(D.t_e1.values),
                truth_e1_missing=float((~D.e1_ok).mean()), ctx_libmax_q=q(D.libmax.values),
                rank_lib=bins(D.r_lib), rank_e1=bins(D.r_e1), rank_A=bins(D.r_A))


def part_ii(keep_c1x):
    out = {}
    for nm, fn in (('J-c1x (全)', 'j_c1x'), ('J-c1x (主の問い)', 'j_c1x'), ("h_c1''", 'h_c1'), ('MM2-A', None), ('jnp_c1', 'jnp_c1'), ('J-c1np', 'j_c1np')):
        if fn is None:
            F = pd.concat([pd.read_parquet(os.path.join(FEAT, f'mm2a_{i}.parquet')).assign(molecule_id=lambda d, i=i: f'{i}:' + d.molecule_id.astype(str))
                           for i in range(3)], ignore_index=True)
        else:
            F = pd.read_parquet(os.path.join(FEAT, f'{fn}.parquet'))
        if nm == 'J-c1x (主の問い)':
            F = F[F.molecule_id.astype(str).isin(keep_c1x)]
            assert F.molecule_id.nunique() == len(keep_c1x), ('J-c1x の主の問いが表と揃わない', F.molecule_id.nunique(), len(keep_c1x))
        out[nm] = difficulty(F, nm)
        log('part ii', nm, {k: round(out[nm][k], 3) for k in ('lib_top1', 'e1_top1', 'agree', 'agree_truth')})
    d = out['J-c1x (全)']['lib_top1'] - out['jnp_c1']['lib_top1']
    dk = out['J-c1x (主の問い)']['lib_top1'] - out['jnp_c1']['lib_top1']
    out['reading'] = dict(line=0.1, d_libtop1_jc1x_all_minus_jnp=d, d_libtop1_jc1x_main_minus_jnp=dk,
                          easier_side=bool(max(d, dk) > 0.1),
                          note='線を越えたら J-c1x の C1 の足しは「合意したら覆さない」易しい例の側と読み P2・P5 を登録し直す (止めない、司令へ)。'
                               'jnp_c1 と J-c1np は同じ 250 構造 (jnp_c1 = J-np の C1 の本物の参照、J-c1np = J-c1x と同じ作りの模擬)')
    return out


def main():
    os.makedirs(EV, exist_ok=True)
    p = os.path.join(EV, 'k3c.json')
    assert not os.path.exists(p), f'{p} は書き済み'
    import p130_k0 as K
    Q, _, cnt = K.j_queries()
    keep_c1x = set(Q['j_c1x'].index[Q['j_c1x'].keep])
    assert len(keep_c1x) == cnt['j_c1x']['keep'] >= 100
    res = dict(prop='PROP-130', stage='p130-k K3c (論点 18、止める線にしない)', rule='experiments/evidence/p130-rule/rules_pre_v2.json k3b_k3c.k3c',
               n_jc1x_main=len(keep_c1x))
    res['i_independence'], DX = part_i(keep_c1x)
    res['ii_difficulty'] = part_ii(keep_c1x)
    # 写しの在る分子を除いた J-c1x の難しさ (写しが易しさを作るかの切り分け)
    cp = set(DX[DX.copy_cos].molecule_id)
    Fx = pd.read_parquet(os.path.join(FEAT, 'j_c1x.parquet'))
    res['ii_difficulty']['J-c1x (写しの無い分子)'] = difficulty(Fx[~Fx.molecule_id.astype(str).isin(cp)], 'J-c1x nocopy')
    res['ii_difficulty']['J-c1x (写しの在る分子)'] = difficulty(Fx[Fx.molecule_id.astype(str).isin(cp)], 'J-c1x copy')
    if not res['i_independence']['H8_pass']:
        log('H8 不通過 (戻した参照に H8 の字面の写し) → 司令へ。値は k3c.json に記す')
    json.dump(res, open(p, 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res['ii_difficulty']['reading'], ensure_ascii=False))


if __name__ == '__main__':
    main()
