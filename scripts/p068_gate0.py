"""PROP-068 gate 0 (記述、CPU のみ): 攻めの本線 p064 の手元の再生に rank2 (scripts/p068_r2.py の文字列) を当て、
「r1 と x1 が食い違う分子の数」「r1 が正解・x1 が正解の数」「差し込みでの MRR の差 (paired)」を panel 別に出す。

stage replay (.venv_fwd = 主 rdkit 2025.3.6、chem.score_key を NB と同じに):
  - 入力 = PROP-064 の再生 `data/processed/p064/local/<panel>/p064_variants.parquet` の `fg+xf:pre` (= XF 後・stereo 除去前の提出) と
    engine 2 の list `data/processed/p059/local/<panel>/kroot/kaggle/working/eng_lists.json` (p060・p064 の再生と同じもの)
  - arm: base (rank2 なし) / rank2 / swap (参照: x1 を 1 位に。移植元の作者の probe で 0.403 だった型)
  - identity control: base に stereo 除去セルを当てた結果が p064 の `fg+xf:post` と全分子一致
  - 順番の照合: XF (PROP-062) で 1 位が動いた分子と rank2 が発火した分子の交わり
stage score (.venv = 公式 rdkit 2026.3.3、casmi.metric の key):
  - 分子ごとに r1・x1 (公式 key)・正解の順位 (base / rank2 / swap)・x1 の元の順位、損得の分解、paired Δ、層、D(f)
出力: data/processed/p068/g0/<panel>/{p068_variants.parquet,p068_meta.json}・experiments/evidence/p068-gate0/{g0.json,per_molecule.parquet}
usage:
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p068_gate0.py --stage replay
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p068_gate0.py --stage score
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
PANELS = ('mb116', 'e180_400', 'e180_rest1172')
OUT = os.path.join(ROOT, 'data/processed/p068/g0')
EV = os.path.join(ROOT, 'experiments/evidence/p068-gate0')
ARMS = ('base', 'rank2', 'swap')


def replay():
    import pandas as pd, numpy as np
    from p060_parts import A, NB59, POST_PREFIX, one_cell
    from p068_r2 import r2_cell
    sys.path.insert(0, os.path.join(A, 'casmi26-v4b-models/code'))
    from casmi import chem
    from functools import lru_cache
    chem.score_key = lru_cache(maxsize=None)(chem.score_key)   # 再生だけの memo (3 arm と診断で共有。値は変わらない)
    from rdkit import Chem
    import rdkit
    assert rdkit.__version__.startswith('2025.03'), rdkit.__version__
    cells = [''.join(c['source']) for c in json.load(open(NB59))['cells'] if c['cell_type'] == 'code']
    post = one_cell(cells, POST_PREFIX)
    # 提出 NB (p064-src) の stereo 除去セルが p059 のものと同じであることを確かめる (再生の post = 本線の post)
    nb64 = [''.join(c['source']) for c in json.load(open(os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p064-src/casmi26-p064.ipynb')))['cells']
            if c['cell_type'] == 'code']
    assert one_cell(nb64, POST_PREFIX) == post
    for panel in PANELS:
        out = os.path.join(OUT, panel)
        os.makedirs(out, exist_ok=True)
        assert not os.path.exists(os.path.join(out, 'p068_variants.parquet')), f'{out} に出力が既にある'
        V64 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_variants.parquet'))
        m64 = json.load(open(os.path.join(ROOT, 'data/processed/p064/local', panel, 'p064_meta.json')))
        assert not any(m64['identity_control'].values())
        ENG = json.load(open(os.path.join(ROOT, 'data/processed/p059/local', panel, 'kroot/kaggle/working/eng_lists.json')))
        pre = V64[V64.variant == 'fg+xf:pre'][['molecule_id', 'smiles']].reset_index(drop=True)
        ref_post = dict(zip(*V64[V64.variant == 'fg+xf:post'][['molecule_id', 'smiles']].values.T))
        assert set(pre.molecule_id) == set(ENG), f'{panel}: 分子集合が ENG と違う'
        os.chdir(out)
        V, meta = [], dict(panel=panel, n_mol=len(pre), xf_moved=m64['fg+xf']['moved'], rdkit_main=rdkit.__version__)
        for arm in ARMS:
            ns = dict(__name__='__main__', pd=pd, np=np, json=json, time=time, os=os, chem=chem, _Ch2=Chem,
                      ENG=json.loads(json.dumps(ENG)))
            pre.to_csv('submission.csv', index=False)
            t = time.time()
            if arm != 'base':
                exec(compile(r2_cell(arm), f'{panel}:{arm}', 'exec'), ns)
                meta[arm] = dict(P68=ns['P68'], changed=sorted(ns['P68_LISTS']), seconds=round(time.time() - t, 1))
            s = pd.read_csv('submission.csv')
            V += [(f'{arm}:pre', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            exec(compile(post, f'{panel}:{arm}:post', 'exec'), ns)
            s = pd.read_csv('submission.csv')
            V += [(f'{arm}:post', str(m), str(x)) for m, x in zip(s.molecule_id, s.smiles)]
            print(f'[p068 g0] {panel} {arm}', json.dumps(meta.get(arm, {}).get('P68', {})), flush=True)
        Vd = pd.DataFrame(V, columns=['variant', 'molecule_id', 'smiles'])
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in Vd.groupby('variant')}
        meta['identity_control'] = dict(
            base_pre_vs_p064=sum(S['base:pre'][m] != x for m, x in zip(pre.molecule_id, pre.smiles)),
            base_post_vs_p064=sum(S['base:post'][m] != ref_post[m] for m in ref_post))
        # rank2 が発火しない分子は base と同じ (post まで)
        fired = set(meta['rank2']['changed'])
        meta['rank2_untouched_ne_base'] = sum(S['rank2:post'][m] != S['base:post'][m] for m in ref_post if m not in fired)
        meta['order_xf_and_rank2'] = sorted(set(meta['xf_moved']) & fired)
        # x1 の元の順位 (NB と同じ chem.score_key で、base:pre の list の中)
        kc = {}

        def k(s):
            if s not in kc:
                try:
                    kc[s] = (chem.score_key(s) or None) if Chem.MolFromSmiles(s) is not None else None
                except Exception:
                    kc[s] = None
            return kc[s]
        diag = []
        for m, s in zip(pre.molecule_id, pre.smiles):
            L = [x for x in s.split(';') if x and x != 'CCO']
            e = ENG.get(str(m)) or {}
            l = [x for x in (e.get('smiles') or []) if x and x != 'CCO']
            x1 = l[0] if l else None
            kx = k(x1) if x1 else None
            pos = next((i + 1 for i, t in enumerate(L) if k(t) == kx), 0) if kx else 0
            diag.append(dict(molecule_id=m, x1=x1, x1_rank_pre=pos, n_list=len(L), fired=m in fired,
                             xf_moved=m in set(meta['xf_moved'])))
        pd.DataFrame(diag).to_parquet('p068_diag.parquet', index=False)
        json.dump(meta, open('p068_meta.json', 'w'), indent=1, default=str)
        Vd.to_parquet('p068_variants.parquet', index=False)
        print('[p068 g0]', panel, json.dumps(dict(identity=meta['identity_control'], untouched_ne=meta['rank2_untouched_ne_base'],
                                                  order=meta['order_xf_and_rank2'])), flush=True)
        assert not any(meta['identity_control'].values()) and meta['rank2_untouched_ne_base'] == 0, meta


def score():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import dedupe_candidates, metric_key, paired_delta_ci, rdkit_version_ok
    from rdkit import Chem
    from p047_analyze import is_peptide
    from concurrent.futures import ProcessPoolExecutor
    assert rdkit_version_ok()
    os.makedirs(EV, exist_ok=True)
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id, tm.tc_max >= 0.7))
    rows = []
    for panel in PANELS:
        w = os.path.join(OUT, panel)
        meta = json.load(open(os.path.join(w, 'p068_meta.json')))
        assert not any(meta['identity_control'].values())
        V = pd.read_parquet(os.path.join(w, 'p068_variants.parquet'))
        D = pd.read_parquet(os.path.join(w, 'p068_diag.parquet')).set_index('molecule_id')
        S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
        tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
        truth = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet')).set_index('molecule_id')
        # 公式 key は重いので一意の SMILES をまとめて並列で
        uniq = set()
        for a in ARMS:
            for m in S[f'{a}:post']:
                uniq.update(x for x in S[f'{a}:post'][m].split(';') if x and x != 'CCO')
        uniq.update(x for x in D.x1.dropna())
        uniq = sorted(uniq)
        with ProcessPoolExecutor(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as ex:
            K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=64)))

        def keys_of(s):
            return [K.get(g) or metric_key(g) for g in dedupe_candidates([x for x in s.split(';') if x and x != 'CCO'], 25)]
        for m in S['base:post']:
            tk = truth.at[m, 'key']
            R = {}
            for a in ARMS:
                L = keys_of(S[f'{a}:post'][m])
                R[a] = L.index(tk) + 1 if tk in L else 26
            Lb = keys_of(S['base:post'][m])
            x1 = D.at[m, 'x1']
            kx1 = K.get(x1) if isinstance(x1, str) else None
            r1k = Lb[0] if Lb else None
            rows.append(dict(panel=panel, molecule_id=m, truth=tk, rank_base=R['base'], rank_rank2=R['rank2'], rank_swap=R['swap'],
                             has_x1=kx1 is not None, disagree=kx1 is not None and kx1 != r1k, fired=bool(D.at[m, 'fired']),
                             r1_correct=r1k == tk, x1_correct=kx1 == tk,
                             x1_rank_base=(Lb.index(kx1) + 1) if kx1 in Lb else 0, xf_moved=bool(D.at[m, 'xf_moved']),
                             pep=bool(is_peptide(Chem.MolFromSmiles(truth.at[m, 'smiles']))) if panel == 'mb116' else None,
                             sib=bool(is_sib.get(m, False)) if panel != 'mb116' else None))
        print('[p068 g0 score]', panel, len(uniq), 'keys', flush=True)
    P = pd.DataFrame(rows)
    rr = lambda r: np.where(r <= 25, 1.0 / r, 0.0)
    for a in ARMS:
        P[f'rr_{a}'] = rr(P[f'rank_{a}'].values)
    P['d_rank2'] = P.rr_rank2 - P.rr_base
    P['d_swap'] = P.rr_swap - P.rr_base

    def summ(df):
        dis = df[df.disagree]
        out = dict(n_mol=int(len(df)), n_has_x1=int(df.has_x1.sum()), n_disagree=int(len(dis)), n_fired_nb=int(df.fired.sum()),
                   frac_disagree=float(len(dis) / max(len(df), 1)),
                   dis_r1_correct=int(dis.r1_correct.sum()), dis_x1_correct=int(dis.x1_correct.sum()),
                   dis_truth_rank2_25=int(((dis.rank_base >= 2) & (dis.rank_base <= 25) & ~dis.x1_correct).sum()),
                   dis_truth_absent=int((dis.rank_base > 25).sum()),
                   x1_rank_base_hist={str(k): int(v) for k, v in dis.x1_rank_base.value_counts().sort_index().items()},
                   x1_correct_rank_base={str(k): int(v) for k, v in dis[dis.x1_correct].x1_rank_base.value_counts().sort_index().items()},
                   mrr={a: float(df[f'rr_{a}'].mean()) for a in ARMS})
        for a in ('rank2', 'swap'):
            d = df[f'd_{a}'].values
            dd, (lo, hi) = paired_delta_ci(df.rr_base.values, df[f'rr_{a}'].values) if len(df) else (0.0, (0.0, 0.0))
            gain = d[df.x1_correct.values].sum()
            loss_r1 = d[df.r1_correct.values].sum()
            loss_other = d[~df.x1_correct.values & ~df.r1_correct.values].sum()
            out[a] = dict(delta=float(dd), ci95=[float(lo), float(hi)], sum_drr=float(d.sum()), n_up=int((d > 0).sum()), n_down=int((d < 0).sum()),
                          sum_gain_x1_correct=float(gain), sum_loss_r1_correct=float(loss_r1), sum_loss_other=float(loss_other),
                          sd_d=float(d.std(ddof=1)) if len(d) > 1 else 0.0)
        return out
    res = dict(rule='記述 (判定に使わない)。判定は LB 1 本 (submission-p068-rule)',
               panels={}, layers={})
    E = P[P.panel != 'mb116']
    M = P[P.panel == 'mb116']
    res['panels'] = {'mb116': summ(M), 'mb116_nonpep': summ(M[M.pep == False]), 'e180_all1572': summ(E),  # noqa: E712
                     'e180_400': summ(P[P.panel == 'e180_400']), 'e180_rest1172': summ(P[P.panel == 'e180_rest1172'])}
    res['layers'] = {'e180_sib': summ(E[E.sib == True]), 'e180_nosib': summ(E[E.sib == False]),  # noqa: E712
                     'e180_xf_moved': summ(E[E.xf_moved]), 'mb116_xf_moved': summ(M[M.xf_moved])}
    # D(f): f = test のうち E180 型 (pool 外・合成寄り) の割合、残りを MB116 非ペプチド型 (pool 内) と置く
    dE = res['panels']['e180_all1572']['rank2']['delta']
    dM = res['panels']['mb116_nonpep']['rank2']['delta']
    res['D_f'] = {f'{f:.1f}': float(f * dE + (1 - f) * dM) for f in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)}
    # NB の発火 (chem.score_key) と公式 key の食い違い
    res['fired_vs_official_disagree'] = dict(fired_not_disagree=int((P.fired & ~P.disagree).sum()), disagree_not_fired=int((~P.fired & P.disagree).sum()))
    json.dump(res, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False)
    P.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    for p in PANELS:
        import shutil
        shutil.copyfile(os.path.join(OUT, p, 'p068_meta.json'), os.path.join(EV, f'replay_meta_{p}.json'))
    for k, v in {**res['panels'], **res['layers']}.items():
        print(k, json.dumps(dict(n=v['n_mol'], dis=v['n_disagree'], r1c=v['dis_r1_correct'], x1c=v['dis_x1_correct'],
                                 rank2=v['rank2']['delta'], ci=v['rank2']['ci95'], up=v['rank2']['n_up'], down=v['rank2']['n_down'],
                                 swap=v['swap']['delta'])), flush=True)
    print('D(f)', json.dumps(res['D_f']), res['fired_vs_official_disagree'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('replay', 'score'))
    a = ap.parse_args()
    replay() if a.stage == 'replay' else score()
