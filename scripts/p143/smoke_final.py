"""PROP-143 段 2 の smoke の最後 (smk_final、記述 + 族の identity の assert)。

(1) 各区画の p143_health.json (族の上書きの数・self-test の最大の誤差・替わった行)
(2) 族の NB と手元の一致 (panel の区画 mm2a_0・mm2a_1): NB の C の表 (working/p128/ctab.parquet の e1__ 22 列) と、手元の skew の器
    (scripts/p136/hinj_m.py --fzq の qfull、同じ式 scripts/p143/fzq_src.py) を (molecule_id, key) で突き合わせる。候補ごとの値の列
    (fz・fz_single・fz_merged・fz_norm・fp_cos・fp_tan・fp_ll) は候補の集合に依らないので一致した全行で、集合に依る列 (順位・gap・softmax・掛け合わせ) は
    候補の key の集合が NB と手元で同じ分子だけで比べる。線は相対 1e-4 (GPU の forward の揺れ、手元の Q の z と NB の z は同じ venv・同じ重み)
(3) 時間: engine 1 の注入のセル (code 15) の秒を δ_R の smoke (p136/smoke_d) の同じ区画と並べ、1 分子あたりの上乗せ × hidden の ~400 分子
→ experiments/evidence/p143-smoke/smoke_final.json
使い方: smoke_final.py <smoke の dir>
"""
import json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p143-smoke')
sys.path.insert(0, HERE)
FZC = ['fz', 'fz_z', 'fz_rank', 'fz_gap', 'fz_norm', 'fz_top', 'fz_softmax', 'fz_grp_ent', 'fz_grp_gap', 'fz_single', 'fz_single_gap',
       'fz_merged', 'fz_merged_gap', 'fp_cos', 'fp_tan', 'fp_ll', 'fp_ll_gap', 'lib_x_fz', 'ap_x_fz', 'fr_x_fz', 'agree_lib', 'agree_ap']
PER_CAND = ['fz', 'fz_single', 'fz_merged', 'fz_norm', 'fp_cos', 'fp_tan', 'fp_ll']
TOL = 1e-4
N_HIDDEN = 400
ENG_CELL = 15   # code cell の序数 (NB 全体の cell 22、δ の e1 の注入)


def rel(a, b):
    return np.abs(a - b) / np.maximum(1.0, np.abs(b))


def fam_match(sm, lane):
    T = pd.read_parquet(os.path.join(sm, lane, 'kroot/kaggle/working/p128/ctab.parquet'))
    T = T[T.e1_ok.astype(bool)]
    d = pickle.load(open(os.path.join(PR, 'p136/skew_s/hfeat', f'{lane}_inj_s_fzq', 'c0of1.pkl'), 'rb'))
    assert d['meta']['fzq']['cols'] == FZC
    rows, keysets = [], {}
    for q, r in d['rec'].items():
        F = r['FZ']['qfull']
        rows.append(pd.DataFrame(F, columns=['h__' + c for c in FZC]).assign(molecule_id=str(q), key=list(r['key']), h__smiles=list(r['smiles'])))
        keysets[str(q)] = frozenset(r['key'])
    H = pd.concat(rows, ignore_index=True)
    T = T.assign(molecule_id=T.molecule_id.astype(str))
    nb_sets = {m: frozenset(g.key) for m, g in T.groupby('molecule_id')}
    same = {m for m in nb_sets if keysets.get(m) == nb_sets[m]}
    # 手元の列は h__ の接頭辞 (ctab に同名の列 fz 等があり、merge の接尾辞で ctab の列と取り違えた: 1 回目の smk_final の誤り)
    # 同じ分子に同じ key の候補が 2 行ある (SMILES の表記違い) ことがある → 掛け合わせの対は下の SMILES の一致で絞る
    n_dup = int(T.duplicated(['molecule_id', 'key']).sum()) + int(H.duplicated(['molecule_id', 'key']).sum())
    M = T.merge(H, on=['molecule_id', 'key'], how='inner')
    assert len(M) > 0, (lane, 'NB と手元で突き合う行が 0')
    # 候補ごとの列は SMILES が同じ行だけで比べる (同じ key で SMILES の表記が違う候補は指紋が違いうる = 族の式でなく候補の表の差)
    ssmi = (M['smiles'].astype(str) == M['h__smiles'].astype(str)).values
    # 集合に依る列 (順位・gap・z 等) は key の集合が同じで、かつ全行の SMILES が同じ分子だけ (表記違いの 1 行で集合の max が動く)
    same = same - set(M.loc[~ssmi, 'molecule_id'])
    out = dict(nb_rows=int(len(T)), nb_mols=len(nb_sets), matched_rows=int(len(M)), mols_same_set=len(same), dup_key_rows=n_dup,
               rows_same_smiles=int(ssmi.sum()), rows_diff_smiles=int((~ssmi).sum()), cols={})
    worst = 0.0
    for c in FZC:
        sel = ssmi.copy() if c in PER_CAND else (M.molecule_id.isin(same).values & ssmi)
        if not sel.any():
            out['cols'][c] = None; continue
        e = rel(M.loc[sel, 'e1__' + c].values.astype(float), M.loc[sel, 'h__' + c].values.astype(float))
        e = e[np.isfinite(e)]
        out['cols'][c] = dict(n=int(len(e)), max_rel=float(e.max()) if len(e) else None, frac_gt_tol=float((e > TOL).mean()) if len(e) else None)
        worst = max(worst, float(e.max()) if len(e) else 0.0)
    out['worst_max_rel'] = worst
    out['pass_'] = bool(all(v is None or (v['frac_gt_tol'] or 0) <= 0.001 for v in out['cols'].values()))
    return out


def cell_secs(run_json):
    r = json.load(open(run_json))
    return {c['i']: c.get('secs') for c in r.get('cells', [])}


def main():
    sm = sys.argv[1]
    lanes = sorted(x for x in os.listdir(sm) if os.path.isfile(os.path.join(sm, x, 'run.json')))
    res = dict(prop='PROP-143', id='p143-smoke', stage='段 2 smoke の最後 (族の上書きの健全性・NB と手元の一致・時間)', smoke=sm, lanes={})
    for l in lanes:
        w = os.path.join(sm, l, 'kroot/kaggle/working')
        rec = {}
        try:
            h = json.load(open(os.path.join(w, 'p143_health.json'))); rec['p143_health'] = dict(st=h['st'], ok_mols=h['ok_mols'], q_stats=h.get('q_stats'))
        except Exception as e:
            rec['p143_health'] = f'読めない {e!r}'[:200]
        s1 = cell_secs(os.path.join(sm, l, 'run.json'))
        ref = os.path.join(PR, 'p136/smoke_d', l, 'run.json')
        if os.path.exists(ref):
            s0 = cell_secs(ref)
            n = rec['p143_health']['ok_mols'] if isinstance(rec['p143_health'], dict) else None
            a, b = s1.get(ENG_CELL), s0.get(ENG_CELL)
            rec['inject_secs'] = dict(p143=a, p136d=b, n_mols=n)
            if a is not None and b is not None and n:
                rec['inject_secs']['extra_per_mol'] = (a - b) / n
                rec['inject_secs']['extra_hidden_h'] = (a - b) / n * N_HIDDEN / 3600
        if l.startswith('mm2a_'):
            rec['family_vs_local'] = fam_match(sm, l)
        res['lanes'][l] = rec
        print('[p143 smoke_final]', l, json.dumps({k: (v if k != 'family_vs_local' else {kk: vv for kk, vv in v.items() if kk != 'cols'}) for k, v in rec.items()}, default=str), flush=True)
    xs = [r['inject_secs']['extra_hidden_h'] for r in res['lanes'].values() if 'extra_hidden_h' in r.get('inject_secs', {})]
    res['extra_hidden_h_max'] = max(xs) if xs else None
    fm = [r['family_vs_local'] for r in res['lanes'].values() if 'family_vs_local' in r]
    res['pass_'] = dict(family_vs_local=bool(fm) and all(x['pass_'] for x in fm),
                        health=all(isinstance(r['p143_health'], dict) and r['p143_health']['st'].get('self_bad_rows') == 0
                                   for l, r in res['lanes'].items() if l != 'fault'))   # fault は δ の load で止まる区画 (cell 22 に届かない、smoke_lib が発火を見る)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'smoke_final.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p143 smoke_final]', json.dumps(res['pass_']), 'extra_hidden_h_max', res['extra_hidden_h_max'], flush=True)
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
