"""PROP-047: MB116 で engine 1 (Ahmed v4n、b421 の cell 13) を CPU で回し直し、候補ごとの特徴 (FPNet の f·z・library・analog など
160 特徴) と ranker の点・μ pop の前後の順位を保存する (採点経路の外の診断)。

b421 の NB の code 0・1・4・5 を p033_local.patched の置き換えのまま exec し、code 6 (cell 13) のループだけをここに複製して
中間物を拾う (BASE の作り方は cell 13 と同じ式。複製の正しさは、μ 後の上位 25 の key が PROP-033 の routes の A と一致する分子の割合で検査)。
engine 2 (code 2)・PubChem runner (code 3)・ICE/GL (code 7) は回さない。既存の出力は読むだけ。
出力: data/processed/p047/e1/{e1_cands.parquet, e1_meta.json}
  e1_cands: 分子ごと・候補ごと (ranker の点の順で上位 TOPN と正解の行) の key・smiles・formula・pid・score・rank_pre・rank_post・pop・特徴
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p047_e1feat.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p033_local as L  # noqa: E402

COMP = os.path.join(ROOT, 'data/processed/p033/panels/mb116')
WORK = os.path.join(ROOT, 'data/processed/p047/e1/work')
OUT = os.path.abspath(os.environ.get('P47_E1_OUT', os.path.join(ROOT, 'data/processed/p047/e1')))   # 診断の再実行は別の dir に
ROUTES = os.path.join(ROOT, 'experiments/evidence/p033-parts/routes_mb116.parquet')


def main():
    want = os.environ.get('P47_DEVICE', 'cpu')     # 原因の切り分け用 (cuda は司令の許可があるときだけ)
    if want == 'cpu':
        assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'CPU のみ (CUDA_VISIBLE_DEVICES= を付ける)'
    only = set(open(os.environ['P47_MIDS']).read().split()) if os.environ.get('P47_MIDS') else None
    os.makedirs(OUT, exist_ok=True)
    kroot, wk = L.setup(WORK, COMP)
    os.chdir(wk)
    os.environ['KAGGLE_IS_COMPETITION_RERUN'] = '1'
    cells = L.patched(kroot, L.NBS['b421'])
    ns = {'__name__': '__main__'}
    t0 = time.time()
    for i in (0, 1, 4, 5):
        print(f'[p047 e1] code {i} start', flush=True)
        exec(compile(cells[i], f'b421_code{i}', 'exec'), ns)
        print(f'[p047 e1] code {i} done {time.time() - t0:.0f}s', flush=True)
    assert ns['IS_RERUN'] and ns['dev'] == want, (ns['IS_RERUN'], ns['dev'], want)
    import numpy as np
    import pandas as pd
    c13 = cells[6]
    # cell 13 の式の定数がここの複製と同じであることを確認 (b421 の文字列に依存)
    for s in ("POOLPOP_MU = 0.15", "score = rank_score(np.concatenate([X, F], 1), list(FEATURES) + list(names))",
              "f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])", "if len(smis) >= TOPN: break"):
        assert c13.count(s) == 1, s
    chem, V, rank_score, FEATURES, TOPN = ns['chem'], ns['V'], ns['rank_score'], ns['FEATURES'], ns['TOPN']
    POOL_POP = np.load(ns['find']('pool_lsid.npy')).astype(np.float64) + np.load(ns['find']('pool_lpmid.npy')).astype(np.float64)
    truth = pd.read_parquet(os.path.join(COMP, 'truth.parquet'))
    tsmi = dict(zip(truth.molecule_id, truth.smiles))
    te = pd.read_parquet(os.path.join(COMP, 'test.parquet'))
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    routes = pd.read_parquet(ROUTES)
    routes = routes[routes.variant == 'A'].set_index('molecule_id')
    rows, meta = [], dict(n_mol=0, n_err=0, identity_base25=0, truth_key_engine={}, lib_max_diff=0)
    for gi, (mid, sub) in enumerate(te.groupby('molecule_id', sort=False)):
        if only is not None and mid not in only:
            continue
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        assert len(nms), mid
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        C, X, F, names, info = V.run(spectra, target)
        lib_max = float(info.get('lib_max', 0.0))
        assert len(C.pid), f'{mid}: 候補 0 件'
        feat_names = list(FEATURES) + list(names)
        XF = np.concatenate([X, F], 1)
        score = rank_score(XF, feat_names)
        order = np.argsort(-score, kind='stable')
        tkey = chem.score_key(tsmi[mid])        # engine と同じ key 関数 (rdkit 2025.03.6)
        meta['truth_key_engine'][mid] = tkey
        seen, sel = set(), []
        for i in order:
            k = C.key[i]
            if k in seen:
                continue
            seen.add(k); sel.append(int(i))
            if len(sel) >= TOPN:
                break
        tpos_all = [int(i) for i in order if C.key[i] == tkey]
        rank_pre_full = None
        if tpos_all:
            # 正解の key の最初の行の、key で重複除去した順位 (TOPN の外でも数える)
            ks, rk = set(), 0
            for i in order:
                k = C.key[i]
                if k in ks:
                    continue
                ks.add(k); rk += 1
                if k == tkey:
                    rank_pre_full = rk; break
        extra = [tpos_all[0]] if tpos_all and tpos_all[0] not in sel else []
        # μ pop の並べ替え (cell 13 と同じ式、上位 TOPN の中だけ)
        scs = np.asarray([score[i] for i in sel], np.float64)
        pid_ = np.asarray([int(C.pid[i]) for i in sel]); isg_ = pid_ < 0
        z_ = (scs - scs.mean()) / (scs.std() + 1e-9)
        f_ = z_ + 0.15 * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
        pool_i = np.where(~isg_)[0]; o_ = np.empty(len(pid_), np.int64)
        o_[isg_] = np.where(isg_)[0]; o_[~isg_] = pool_i[np.argsort(-f_[pool_i], kind='stable')]
        rank_post = np.empty(len(sel), np.int64); rank_post[o_] = np.arange(1, len(sel) + 1)
        keys_post = [C.key[sel[j]] for j in o_]
        ref = list(routes.at[mid, 'base'])
        meta['identity_base25'] += int(keys_post[:25] == ref[:25])
        meta['lib_max_diff'] = max(meta['lib_max_diff'], abs(lib_max - float(routes.at[mid, 'lib_max'])))
        for j, i in enumerate(sel + extra):
            in_sel = j < len(sel)
            pid = int(C.pid[i])
            d = dict(molecule_id=mid, key=C.key[i], smiles=C.smiles[i], formula=C.formula[i], pid=pid,
                     score=float(score[i]), rank_pre=j + 1 if in_sel else rank_pre_full,
                     rank_post=int(rank_post[j]) if in_sel else None, mu_f=float(f_[j]) if in_sel else None,
                     pop=float(POOL_POP[pid]) if pid >= 0 else None, is_gen=pid < 0, is_truth=C.key[i] == tkey,
                     lib_max=lib_max, n_cand=len(C.pid))
            d.update({f'f_{n}': float(v) for n, v in zip(feat_names, XF[i])})
            rows.append(d)
        meta['n_mol'] += 1
        if (gi + 1) % 10 == 0:
            print(f'[p047 e1] {gi + 1} mols {time.time() - t0:.0f}s identity {meta["identity_base25"]}/{meta["n_mol"]}', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(OUT, 'e1_cands.parquet'), index=False)
    import rdkit
    meta.update(secs=round(time.time() - t0, 1), rdkit=rdkit.__version__, feat_names=feat_names, n_rows=len(df))
    json.dump(meta, open(os.path.join(OUT, 'e1_meta.json'), 'w'), indent=1)
    print(f'[p047 e1] DONE identity {meta["identity_base25"]}/{meta["n_mol"]} lib_max_diff {meta["lib_max_diff"]:.2e} {meta["secs"]}s', flush=True)
    assert meta['identity_base25'] >= 0.95 * meta['n_mol'], 'μ 後の上位 25 が PROP-033 の routes と合わない (複製の誤り)'


if __name__ == '__main__':
    main()
