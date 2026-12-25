"""PROP-095 段 0 の採点 (.venv = rdkit 2026.3.3、casmi.metric の key)。入力 = scripts/p095_pcdiag.py の data/processed/p095/g0/<panel>.json。

規則 (PROP-095 §2.3・§3.1、結果の前に固定):
  - 正解の key = metric_key(正解)。枠 25 本の正解の順位 = metric_key(候補) (stereo 除去) が一致する最初の位置
  - 届く分子 = 窓の中に正解と骨格が同じで metric_key も一致する行がある分子 (reach_window)。段 1 の 5,000 に入るかは腕ごと
  - iso RR = 1 / iso 順位 (p095_pcdiag の正解の f·z と同じ式で骨格が違う窓の行の比較)
  - 門の外 = p086-u7 の gate ≠ untouched かつ その腕の枠が空でない。rel = (fz_top か無ければ 0 位の点) − best_pool_fz (best が nan なら 1e9)
  - τ' (腕ごと、A・B・F1・F3): 3 panel をまとめた門の外で、n_k = #{rel_AB > τ_k} (τ_k = 150, 600) と同じ数になるよう、
    その腕の rel の降順の n_k 番目と n_k + 1 番目の中点。F3-raw = F3 を 150・600 のまま
  - 昇格の旗 = (S > 6 ∧ top_pop ≥ 5) ∨ rel > τ'_150 (合意は全段の再生が要るので含めない)。入れ替わり = AB の旗との違い
  - 層: E180_MH / E180_noMH / E180_sibless (p086 の sib = False) / E180_tc085less (p095-leak の Tc < 0.85) /
        MB116 / MB116_nonpep / MB116_nonpep_tc085less / 記述 MB116_tc070 (Tc ≥ 0.70)・MB116_tc070less
  - 主の中間量: E180 は届く分子の iso-MRR、MB116 は全分子の iso-MRR。副: 枠 25 本の MRR (全分子・届く分子)・bit AUC・Tc
  - 害の検査: E180_MH・E180_sibless・MB116_nonpep・MB116_nonpep_tc085less で、主の中間量の F3 − AB が「触った (iso 順位が違う) ≥ 10
    かつ paired 95% CI 上端 < 0」
  - 外挿: 単独 = (A + B)/2 (分子ごとの値の平均)、Δ12 = AB − 単独、Δ23 = F3 − AB、予言 ① = Δ12/3 + (F1 − 単独)/3
  - MDE = 2.8·SD(d)/√n (d = F3 − AB の分子ごとの差、届く分子だけ)
出力: experiments/evidence/p095-g0/g0.json (集計だけ)、data/processed/p095/g0_per_mol.parquet (分子ごと、git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p095_g0_score.py
"""
import json, os, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402

assert metric.rdkit_version_ok()
G0 = os.environ.get('P095_G0_DIR', os.path.join(ROOT, 'data/processed/p095/g0'))          # 試験用の上書き (本番は既定)
EV = os.environ.get('P095_EV_DIR', os.path.join(ROOT, 'experiments/evidence/p095-g0'))
PANELS = tuple(os.environ.get('P095_PANELS', 'e180_400,e180_rest1172,mb116').split(','))
PER_MOL = os.environ.get('P095_PER_MOL', os.path.join(ROOT, 'data/processed/p095/g0_per_mol.parquet'))
ARMS = ('A', 'B', 'AB', 'F1', 'F3')
S_TAU, POP_TAU, TAUS = 6.0, 5.0, (150.0, 600.0)
H_W = -0.06   # 誤った昇格 1 分子あたりの ΔRR (p086-u7 の h̄_w −0.048〜−0.064)


def truths():
    t = {}
    for p, d in (('e180', 'e180_all1572'), ('mb116', 'mb116')):
        x = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', d, 'truth.parquet'))
        t.update(dict(zip(x.molecule_id.astype(str), x.smiles)))
    return t


def pc_rank(lst, tk):
    for i, s in enumerate(lst[:25], 1):
        if metric.metric_key(s) == tk:
            return i
    return None


def main():
    T = truths()
    u7 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p086-u7/per_molecule.parquet'))
    u7 = u7.set_index(u7.molecule_id.astype(str))
    lk = pd.read_parquet(os.path.join(ROOT, 'data/processed/p095/leak_per_mol.parquet'))
    tc = dict(zip(lk.molecule_id.astype(str), lk.max_tc_other))
    rows, meta = [], {}
    for p in PANELS:
        d = json.load(open(os.path.join(G0, f'{p}.json')))
        meta[p] = d['meta']
        assert d['meta']['list_mismatch_AB'] == 0 and d['meta']['rel_mismatch_AB'] == 0, (p, d['meta'])
        for mid, r in d['mol'].items():
            tk = metric.metric_key(T[mid])
            assert tk is not None, mid
            reach_rows = {i for i, s in r.get('skel_smiles', {}).items() if metric.metric_key(s) == tk}
            g = u7.loc[mid] if mid in u7.index else None
            assert g is not None, mid
            row = dict(panel=p, molecule_id=mid, e180=p != 'mb116', has_mh=bool(r['has_mh']), gate=g['gate'], pep=g['pep'],
                       sib=g['sib'], tc=tc.get(mid, np.nan), reach_window=bool(reach_rows), n_iso=r.get('n_iso', 0))
            for a in ARMS:
                v = r['arms'].get(a, {})
                lst = v.get('pc', [])
                rk = pc_rank(lst, tk)
                fz_top = v.get('fz_top')
                if fz_top is None and lst:
                    fz_top = None
                bp = v.get('best_pool_fz', np.nan)
                rel = np.nan
                if lst:
                    rel = 1e9 if not np.isfinite(bp) else ((fz_top if fz_top is not None else np.nan) - bp)
                row.update({f'rr_{a}': 0.0 if rk is None else 1.0 / rk, f'iso_{a}': 1.0 / v['iso_rank'] if v.get('iso_rank') else 0.0,
                            f'isor_{a}': v.get('iso_rank'), f'auc_{a}': v.get('auc'), f'tc_{a}': v.get('tc_sp'),
                            f'top1_{a}': metric.metric_key(lst[0]) if lst else None, f'haspc_{a}': bool(lst),
                            f'rel_{a}': rel, f'S_{a}': v.get('S'), f'pop_{a}': v.get('top_pop'),
                            f'r5000_{a}': any((v.get('skel') or {}).get(i, {}).get('in5000') for i in reach_rows)})
            rows.append(row)
    R = pd.DataFrame(rows)
    # 門の外と τ'
    elig = {a: (R.gate != 'untouched') & R[f'haspc_{a}'] for a in ARMS}
    relAB = R.loc[elig['AB'], 'rel_AB'].fillna(-np.inf).values
    n_k = {t: int((relAB > t).sum()) for t in TAUS}
    tau = {'AB': {str(t): t for t in TAUS}}
    for a in ('A', 'B', 'F1', 'F3'):
        rv = np.sort(R.loc[elig[a], f'rel_{a}'].fillna(-np.inf).values)[::-1]
        tau[a] = {}
        for t in TAUS:
            n = n_k[t]
            tau[a][str(t)] = float('inf') if n == 0 else (float('-inf') if n >= len(rv) else float(0.5 * (rv[n - 1] + rv[n])))
    tau['F3raw'] = {str(t): t for t in TAUS}
    for a in ARMS + ('F3raw',):
        src = 'F3' if a == 'F3raw' else a
        t150, t600 = tau[a]['150.0'], tau[a]['600.0']
        S = R[f'S_{src}'].fillna(-np.inf); pop = R[f'pop_{src}'].fillna(0); rel = R[f'rel_{src}'].fillna(-np.inf)
        R[f'flag_{a}'] = elig[src] & (((S > S_TAU) & (pop >= POP_TAU)) | (rel > t150))
        R[f'agg_{a}'] = elig[src] & (rel > t600)
    cnt = {a: dict(rel150=int((elig['F3' if a == 'F3raw' else a] & (R[f'rel_{"F3" if a == "F3raw" else a}'].fillna(-np.inf) > tau[a]['150.0'])).sum()),
                   flag=int(R[f'flag_{a}'].sum()), agg=int(R[f'agg_{a}'].sum())) for a in ARMS + ('F3raw',)}
    assert cnt['F3']['rel150'] == cnt['AB']['rel150'], cnt     # identity (4)
    os.makedirs(os.path.dirname(PER_MOL), exist_ok=True)
    R.to_parquet(PER_MOL)

    L = {'E180_MH': R.e180 & R.has_mh, 'E180_noMH': R.e180 & ~R.has_mh, 'E180_sibless': R.e180 & (R.sib == False),  # noqa: E712
         'E180_tc085less': R.e180 & (R.tc < 0.85), 'MB116': ~R.e180, 'MB116_nonpep': ~R.e180 & (R.pep == False),  # noqa: E712
         'MB116_nonpep_tc085less': ~R.e180 & (R.pep == False) & (R.tc < 0.85),  # noqa: E712
         'MB116_tc070': ~R.e180 & (R.tc >= 0.70), 'MB116_tc070less': ~R.e180 & (R.tc < 0.70)}

    def summ(m, reach):
        X = R[m & R.reach_window] if reach else R[m]
        o = dict(n=int(len(X)))
        if not len(X):
            return o
        for q in ('iso', 'rr', 'auc', 'tc'):
            o[q] = {a: round(float(X[f'{q}_{a}'].astype(float).mean()), 5) for a in ARMS}
            single = (X[f'{q}_A'].astype(float) + X[f'{q}_B'].astype(float)) / 2
            dd = {}
            for b in ('AB', 'F1', 'F3'):
                mu, ci = metric.paired_delta_ci(X[f'{q}_AB'].astype(float).values if b != 'AB' else single.values,
                                                X[f'{q}_{b}'].astype(float).values)
                dd[f'{b}-{"AB" if b != "AB" else "single"}'] = [round(mu, 5), [round(ci[0], 5), round(ci[1], 5)]]
            d12 = float((X[f'{q}_AB'].astype(float) - single).mean()); d1f = float((X[f'{q}_F1'].astype(float) - single).mean())
            dd['pred_F3-AB'] = round(d12 / 3 + d1f / 3, 5)
            o[f'd_{q}'] = dd
        d = X['iso_F3'].astype(float) - X['iso_AB'].astype(float)
        o['iso_touched'] = int((X['isor_F3'] != X['isor_AB']).sum())
        o['mde_iso'] = round(float(2.8 * d.std() / np.sqrt(len(d))), 5)
        d2 = X['rr_F3'] - X['rr_AB']
        o['mde_rr'] = round(float(2.8 * d2.std() / np.sqrt(len(d2))), 5)
        o['rr_touched'] = int((d2 != 0).sum())
        hp = X.haspc_AB & X.haspc_F3
        o['top1_swap_rate'] = round(float((X.loc[hp, 'top1_F3'] != X.loc[hp, 'top1_AB']).mean()), 4) if hp.any() else None
        sw = hp & (X.top1_F3 != X.top1_AB)
        o['n_swap'] = int(sw.sum())
        o['rr_net_per_swap'] = round(float((X.loc[sw, 'rr_F3'] - X.loc[sw, 'rr_AB']).mean()), 4) if sw.any() else None
        o['reach5000'] = {a: int(X[f'r5000_{a}'].sum()) for a in ARMS}
        for a in ('F3', 'F3raw', 'F1', 'A', 'B'):
            o[f'flag_in_{a}'] = int((X[f'flag_{a}'] & ~X['flag_AB']).sum()); o[f'flag_out_{a}'] = int((~X[f'flag_{a}'] & X['flag_AB']).sum())
        o['flag_AB'] = int(X['flag_AB'].sum())
        return o
    layers = {k: dict(all=summ(m, False), reach=summ(m, True)) for k, m in L.items()}
    # 害の検査 (主の中間量: E180 は届く分子、MB116 は全分子)
    harm = {}
    for k in ('E180_MH', 'E180_sibless', 'MB116_nonpep', 'MB116_nonpep_tc085less'):
        s = layers[k]['reach' if k.startswith('E180') else 'all']
        if s['n'] == 0:
            harm[k] = None; continue
        mu, (lo, hi) = s['d_iso']['F3-AB']
        harm[k] = dict(delta=mu, ci=[lo, hi], touched=s['iso_touched'], fire=bool(s['iso_touched'] >= 10 and hi < 0))
    # 損の量: MB116 の正味の新たな昇格 × h̄_w
    mb = layers['MB116']['all']; mbn = layers['MB116_nonpep']['all']
    loss = {k: dict(net_new_promo=s[f'flag_in_F3'] - s[f'flag_out_F3'], n=s['n'],
                    d_pool=round((s['flag_in_F3'] - s['flag_out_F3']) / max(1, s['n']) * H_W, 5)) for k, s in (('MB116', mb), ('MB116_nonpep', mbn)) if s['n']}
    out = dict(meta=meta, n_k_AB=n_k, tau=tau, counts=cnt, layers=layers, harm=harm, harm_fired=any(v and v['fire'] for v in harm.values()),
               loss=loss, h_w=H_W)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'g0.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(dict(tau=tau['F3'], counts=cnt['F3'], harm=harm, loss=loss), ensure_ascii=False, default=float))
    for k in ('E180_MH', 'E180_noMH', 'MB116_nonpep'):
        s = layers[k]['reach' if k.startswith('E180') else 'all']
        if not s['n']:
            continue
        print(k, json.dumps({q: s.get(q) for q in ('n', 'iso', 'd_iso', 'rr', 'd_rr', 'auc', 'd_auc', 'top1_swap_rate', 'rr_net_per_swap', 'mde_iso', 'mde_rr')}, default=float))
    print('DONE')


if __name__ == '__main__':
    main()
