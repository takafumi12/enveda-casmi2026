"""PROP-095 起案時の記述 (ラベルを見ない): PubChem 経路の z を A・B の平均から A・B・full1 の平均に替えたとき、logits がどれだけ動くか。
正解・候補は見ない (gate 0 を開かない)。pc_runner (probe_core2.molecule_logits、spectrum 先頭 16 本・極性ごとの merged) と同じ入力で
A・B・full1 を 1 本ずつの ModelBank で回し、分子ごとに:
  - logits の相関 ρ(A, B) (= 既存の 2 本の違い、seed 違い相当の参照) / ρ(AB, full1) / ρ(AB, ABF)
  - 尺度: SD(z_ABF) / SD(z_AB)、SD(z_full1) / SD(z_A)
  - 確信の bit 数 (sigmoid > 0.5) の比
ModelBank の平均は logits の線形平均なので z_ABF = (z_A + z_B + z_F) / 3 (V3 の code で full1 が読めることの確認を兼ねる)。
出力: experiments/evidence/p095-zstats/zstats.json
usage: CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p095_zstats.py
"""
import json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
A = os.path.join(ROOT, 'data/processed/kaggle_assets')
V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
V3MOD = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models')
FULL1 = os.path.join(A, 'casmi26-p071-assets/casmi26-fpnet-full1/fpnet_full1.pt')
PROBE = os.path.join(ROOT, 'data/processed/p044/g0/k25')
sys.path.insert(0, V3CODE); sys.path.insert(0, PROBE)
import probe_core2 as pc  # noqa: E402


def spectra_of(sub):
    sp = []
    for r in sub.itertuples():
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        sp.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                       mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                       ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
    return sp[:16]


def main():
    import torch
    from casmi import fpnet, chem
    assert torch.cuda.is_available()
    T0 = time.time()
    paths = dict(A=os.path.join(V3MOD, 'fpnet_0.pt'), B=os.path.join(V3MOD, 'fpnet_1.pt'), F=FULL1)
    banks = {k: fpnet.ModelBank([p], device='cuda') for k, p in paths.items()}
    assert all(b.nbits == 10226 for b in banks.values())
    bAB = fpnet.ModelBank([paths['A'], paths['B']], device='cuda')
    out = {}
    for panel in ['e180_400', 'e180_rest1172', 'mb116']:
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
        rows = []
        for mid, sub in te.groupby('molecule_id', sort=False):
            if not np.isfinite(sub.nm.values).any():
                continue
            sp = spectra_of(sub)
            z = {k: pc.molecule_logits(b, sp) for k, b in banks.items()}
            zab_bank = pc.molecule_logits(bAB, sp)
            assert all(v is not None and np.isfinite(v).all() for v in z.values())
            zab = 0.5 * (z['A'] + z['B']); zabf = (z['A'] + z['B'] + z['F']) / 3.0
            c = lambda x, y: float(np.corrcoef(x, y)[0, 1])
            J = lambda x, y: len(set(np.argsort(-x)[:200]) & set(np.argsort(-y)[:200])) / 200.0   # 上位 200 bit の重なりの割合 (考察レビュー R2)
            mh = bool((sub.adduct == '[M+H]+').any())
            rows.append(dict(mh=mh, lin_err=float(np.abs(zab_bank - zab).max()), r_AB=c(z['A'], z['B']), r_AB_F=c(zab, z['F']),
                             r_A_F=c(z['A'], z['F']), r_AB_ABF=c(zab, zabf), sd_ratio_ABF_AB=float(zabf.std() / zab.std()),
                             sd_ratio_F_A=float(z['F'].std() / z['A'].std()),
                             on_ratio_ABF_AB=float((zabf > 0).sum() / max(1, (zab > 0).sum())),
                             top200_jacc_AB_ABF=len(set(np.argsort(-zab)[:200]) & set(np.argsort(-zabf)[:200])) / 200.0,
                             top200_jacc_A_B=J(z['A'], z['B']), top200_jacc_AB_F=J(zab, z['F']), top200_jacc_A_F=J(z['A'], z['F'])))
        d = pd.DataFrame(rows)
        assert len(d) > 0
        q = lambda s: dict(p10=round(float(s.quantile(.1)), 4), med=round(float(s.median()), 4), p90=round(float(s.quantile(.9)), 4))
        out[panel] = dict(n=len(d), n_mh=int(d.mh.sum()), lin_err_max=float(d.lin_err.max()),
                          **{k: q(d[k]) for k in ['r_AB', 'r_AB_F', 'r_A_F', 'r_AB_ABF', 'sd_ratio_ABF_AB', 'sd_ratio_F_A', 'on_ratio_ABF_AB', 'top200_jacc_AB_ABF', 'top200_jacc_A_B', 'top200_jacc_AB_F', 'top200_jacc_A_F']},
                          mh_only={k: q(d[d.mh][k]) for k in ['r_AB', 'r_AB_F', 'sd_ratio_ABF_AB']})
        print(panel, json.dumps(out[panel], ensure_ascii=False), f'{time.time()-T0:.0f}s', flush=True)
    ev = os.path.join(ROOT, 'experiments/evidence/p095-zstats'); os.makedirs(ev, exist_ok=True)
    json.dump(dict(panels=out, models={k: os.path.relpath(os.path.realpath(p), os.path.realpath(ROOT)) for k, p in paths.items()},
                   secs=round(time.time() - T0)), open(os.path.join(ev, 'zstats.json'), 'w'), indent=1, ensure_ascii=False)
    print('DONE')


if __name__ == '__main__':
    main()
