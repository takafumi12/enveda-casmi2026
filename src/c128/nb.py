"""PROP-128 δ の NB の部品 (numpy と pandas だけに依る)。手元の δ の表 (scripts/p128_table.py) と同じ式を NB の C の表に掛ける。

  spectra_of(sub)          : C の NB の cell 17 (all molecules) と同じ spectra の作り (1 分子の test の行 → engine 1 の入力)
  inject_e1(F, te, ...)    : C の表 F の分子ごとに、F の行の順の SMILES を注入の器 (Injector の set のモード) に渡して engine 1 を回し、
                             M (= [X, F] の行列、列 = FEATURES + V1FE の names、9 lane の capture の M と同じ) を ok の印つきで返す
  e1_attach(F, R, cols, e1): 注入の出力 R を F の行に ok の印で揃え、e1 の列 (rules の e1__ の 121 列) を `e1__` で付ける + e1_ok
  m6(F)                    : 分子全体 (集合の全候補) の GL/ICE/frag の 6 列 (p128_table.mol_rank_gap・mol_z と同じ式)
  e1_names(feats)          : rules の特徴の名前から e1__ の列の元の名前
"""
import time

import numpy as np
import pandas as pd

M6 = ['gl_mrank', 'gl_mgap', 'ice_mrank', 'ice_mgap', 'frag_mrank', 'frag_mz']


def e1_names(feats):
    return [c[len('e1__'):] for c in feats if c.startswith('e1__')]


def spectra_of(sub):
    """cell 17 と同じ (target = 有限の nm の中央値、spectra の dict の作り)。nm が全部欠けなら (None, None)"""
    nms = sub.nm.values[np.isfinite(sub.nm.values)]
    if not len(nms):
        return None, None
    target = float(np.median(nms))
    spectra = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                            prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                            ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return spectra, target


def inject_e1(F, te, set_query_q, run, inj, features, log=None, log_every=50):
    """F = C の表 (molecule_id・key・smiles、行の順は C の表のまま)。te = test (molecule_id・nm・spectra の列)。
    set_query_q(sub) = Q の問いの設定 (cell 17 の _Q102.set_query(sub.iloc[:16]))、run(spectra, target) = _v102_run、inj = Injector('set')。
    戻り値 R = {molecule_id (str): (ok (F の行の順の bool), M (ok の行の数 × 列) または None)}、cols、記録の dict。
    分子の失敗 (nm 欠け・例外・候補 0・本数の食い違い) は R に入れず err に数える (呼ぶ側が α_d に戻す)"""
    assert inj.mode == 'set', inj.mode
    tg = {str(m): g for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    mids = F.molecule_id.astype(str)
    R, cols, err, keyne, secs = {}, None, {}, 0, {}
    t0 = time.time()
    groups = list(F.groupby(mids, sort=False).indices.items())
    for gi, (m, ii) in enumerate(groups):
        t1 = time.time()
        try:
            sub = tg.get(m)
            if sub is None:
                err[m] = 'test に居ない'; continue
            spectra, target = spectra_of(sub)
            if spectra is None:
                err[m] = 'nm が全部欠け'; continue
            smi = [s if isinstance(s, str) else '' for s in F.smiles.values[ii]]
            ok = inj.set_query(smi)
            set_query_q(sub)
            C, X, Fm, names, info = run(spectra, target)
            if int(ok.sum()) == 0 or len(C.pid) == 0:
                err[m] = f'候補 0 (ok {int(ok.sum())}, C {len(C.pid)})'; continue
            if len(C.pid) != int(ok.sum()):
                err[m] = f'本数の食い違い (ok {int(ok.sum())}, C {len(C.pid)})'; continue
            c = list(features) + list(names)
            if cols is None:
                cols = c
            if c != cols:
                err[m] = '列名が分子で違う'; continue
            M = np.ascontiguousarray(np.concatenate([X, Fm], 1), dtype=np.float32)
            keyne += int((F.key.values[ii][ok] != np.asarray(C.key)).sum())
            R[m] = (ok, M)
        except Exception as e:   # noqa: BLE001 (分子の失敗は数えて α_d に戻す、配線型は呼ぶ側の健全性で止める)
            err[m] = f'例外 {e!r}'[:200]
        finally:
            secs[m] = round(time.time() - t1, 3)
        if log is not None and ((gi + 1) % log_every == 0 or gi == len(groups) - 1):
            log(f'[p128] e1 の注入 {gi + 1}/{len(groups)} 分子 {time.time() - t0:.0f}s 失敗 {len(err)}')
    rec = dict(mols=len(groups), ok_mols=len(R), err=len(err), err_ex=dict(list(err.items())[:10]), keyne=keyne,
               secs=round(time.time() - t0, 1), secs_max=max(secs.values()) if secs else 0.0, stats=dict(inj.stats))
    return R, cols, err, rec


def e1_attach(F, R, cols, e1):
    """F に e1__ の列と e1_ok を付けた写しを返す (p128_table.stage_table と同じ揃え方)。R に居ない分子・ok でない行は NaN"""
    ci = [cols.index(c) for c in e1] if cols is not None else None
    V = np.full((len(F), len(e1)), np.nan, np.float32)
    okall = np.zeros(len(F), bool)
    for m, ii in F.groupby(F.molecule_id.astype(str), sort=False).indices.items():
        if m not in R:
            continue
        ok, M = R[m]
        assert len(ok) == len(ii) and int(ok.sum()) == M.shape[0], (m, len(ok), len(ii), M.shape)
        jj = ii[ok]
        V[jj] = M[:, ci].astype(np.float32)
        okall[jj] = True
    D = pd.concat([F.reset_index(drop=True), pd.DataFrame(V, columns=['e1__' + c for c in e1])], axis=1)
    D['e1_ok'] = okall
    return D


def _rank_gap(T, c, grp='molecule_id'):
    x = T[c].astype(float)
    g = x.groupby(T[grp])
    rk = g.rank(ascending=False, method='min')
    gap = x - g.transform('max')
    return rk.where(x.notna()).astype(np.float32), gap.where(x.notna()).astype(np.float32)


def _z(T, c, grp='molecule_id'):
    x = T[c].astype(float)
    g = x.groupby(T[grp])
    n, mu, sd = g.transform('count'), g.transform('mean'), g.transform('std')
    z = np.where(sd > 0, (x - mu) / sd, 0.0)
    return pd.Series(np.where((n >= 2) & x.notna(), z, np.nan), index=T.index).astype(np.float32)


def m6(D):
    D = D.copy()
    D['gl_mrank'], D['gl_mgap'] = _rank_gap(D, 'gl')
    D['ice_mrank'], D['ice_mgap'] = _rank_gap(D, 'ice')
    D['frag_mrank'], _ = _rank_gap(D, 'frag')
    D['frag_mz'] = _z(D, 'frag')
    return D
