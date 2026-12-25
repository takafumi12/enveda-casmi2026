"""PROP-108 段 0a・0a′ (.venv = 公式 rdkit 2026.3.3、CPU、読むだけ)。

stage s0a (正解を読まない): 保存の eval 行 (p2/rows_fn_s11 の測る版、mb116・e180_400・jnp_c1) で、engine 1 の rank 5 列
  (mass_ppm_rank・sf_rank・lib_max_rank・fr_rank・ap_rank) の狭い定義の同点 (元の値が同じ かつ float64 mass 1e-6 Da 以内の C 行の組)
  を中点にそろえた X′ を作り、ranker (δ′ の p2nodv_s11、参考に測る版 p2s11) で e1 の list (order_list、μ 0.15) を base と tie で比べる。
  数えるもの: 区間の統計 (狭い・広い定義、質量をまたぐ組)・e1 の上位 25 本 / 1 位 / 上位 2 本が変わる分子・上位 2 位の点の完全同点 (R4)・
  1・2 位の点の差の分布。assert: 同点の組の中の rank の値は行の順に増える (stable argsort)・狭い区間の位置は連続・
  tie0 (区間を空にする) は base と一致・p2s11 の base は保存の list (lists_p2s11) と一致。
  R7 の静的な代わり: 他の rank 列について、元の量が同じ C 行の組の中で値が割られている (= 行の順に依る) かを数える。
stage seen15 (PROP-106 で既に正解を見た 15 分子の id の固定、B3): p106_shap.py と同じ器 (ranker p2nodv_s11・rows_fn_s11・MB32) で
  L4 (4) と対照 (正解が 1 位かつ 2 位が同じ組成、11) の molecule_id を列挙し、保存の shap_l4.json の e1 順位と照合。
出力: experiments/evidence/p108-s0a/s0a.json・seen15.json (集計と id だけ)。分子ごとの表は data/processed/p108/ (git 外)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p108_s0a.py --stage s0a
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p106_e1 as E  # noqa: E402

TIE5 = {'mass_ppm_rank': 'mass_ppm', 'sf_rank': 'sf_int', 'lib_max_rank': 'lib_max', 'fr_rank': 'fr_int', 'ap_rank': 'ap'}
TOL = 1e-6
EV = os.path.join(ROOT, 'experiments/evidence/p108-s0a')
OUT = os.path.join(E.PR, 'p108')
RKP = {'nodv_s11': os.path.join(E.PR, 'p103/s3/nodv/rankers/p2nodv_s11.pkl'), 'p2s11': os.path.join(E.P2, 'rankers', 'p2s11.pkl')}


def pool_meta():
    pm = pd.read_parquet(os.path.join(E.PR, 'p103/s2/tables_v1/pool/pool_meta.parquet'), columns=['pid', 'mass', 'train_sid'])
    assert (pm.pid.values == np.arange(len(pm))).all()
    return pm.mass.values.astype(np.float64), pm.train_sid.values


def umass(r, pos, mass64):
    """mass_ppm_rank の元の量 -|mass − target| を pool の行だけ float64 で (p103_s2_p1tie.umass と同じ)。生成物の行は NaN"""
    ppm = r['M'][:, pos['mass_ppm']].astype(np.float64)
    p = r['pid']; ok = p >= 0
    mm = mass64[p[ok]]
    j = np.argmax(np.abs(ppm[ok]))
    target = mm[j] / (1 + ppm[ok][j] * 1e-6)
    u = np.full(len(p), np.nan)
    u[ok] = -np.abs(mm - target)
    return u


def mass_clusters(ms):
    """float64 mass を昇順に並べ、隣との差 > TOL で切る → 組の番号"""
    o = np.argsort(ms, kind='stable')
    lab = np.empty(len(ms), np.int64)
    lab[o] = np.concatenate([[0], np.cumsum(np.diff(ms[o]) > TOL)])
    return lab


def neutralize(r, pos, MASS, TSID, stat=None, mode='exact'):
    """狭い定義の中立化: rank 5 列それぞれで、元の値が同じ かつ float64 mass が TOL 以内の C 行 (pid ≥ 0 かつ train_sid < 0) の組 (大きさ ≥ 2)
    の rank の値を組の平均 (= 区間の中点) にそろえる。T 行・生成物の行・質量をまたぐ同点は不変。
    mode: 'exact' = float64 mass が完全に同じ C 行の組 (行の順で必ず連続、assert) / 'tol' = 1e-6 Da 以内 (同じ組成でも和の丸めで
    float64 mass が違う行があり、その間に T 行が挟まりうる。そのときは C 行の位置の平均にそろえ、T 行は不変) / 'empty' = 区間を空 (tie0)"""
    M = r['M'].astype(np.float64).copy()
    pid = r['pid']; n = len(pid); g = pid < 0
    isC = np.zeros(n, bool); isC[~g] = TSID[pid[~g]] < 0
    ms = np.full(n, np.nan); ms[~g] = MASS[pid[~g]]
    um = umass(r, pos, MASS)
    step = 1.0 / max(1, n - 1)
    moved = np.zeros(n, bool)
    for c, u in TIE5.items():
        x = um if c == 'mass_ppm_rank' else M[:, pos[u]]
        pool = np.where(~g)[0]
        _, inv, cnt = np.unique(x[pool], return_inverse=True, return_counts=True)
        for gi in np.where(cnt > 1)[0]:
            idx = pool[inv == gi]                              # 行の番号の昇順
            v = M[idx, pos[c]]
            assert (np.diff(v) > 0).all(), (c, '同点が行の順で割られていない')
            ci = idx[isC[idx]]
            if stat is not None and len(ci) >= 2:
                s = stat[c]; s['wide_groups'] += 1; s['wide_C_rows'] += len(ci)
                vc = M[ci, pos[c]]; s['wide_C_move_gt0p05'] += int((np.abs(vc - vc.mean()) > 0.05).sum())
                lab_all = mass_clusters(ms[idx])
                if len(np.unique(lab_all)) > 1:
                    s['multi_mass_groups'] += 1
                    s['multi_mass_groups_with_T'] += int((~isC[idx]).any())
            if len(ci) < 2:
                continue
            lab = np.unique(ms[ci], return_inverse=True)[1].ravel() if mode in ('exact', 'empty') else mass_clusters(ms[ci])
            for L in np.unique(lab):
                sub = ci[lab == L]
                if len(sub) < 2:
                    continue
                vs = M[sub, pos[c]]
                contig = bool(np.allclose(np.diff(vs), step, atol=1e-5))
                assert contig or mode == 'tol', (c, '狭い区間 (exact) の位置が連続でない')
                if stat is not None:
                    s = stat[c]; s['narrow_groups'] += 1; s['narrow_C_rows'] += len(sub); s['narrow_size_max'] = max(s['narrow_size_max'], len(sub))
                    s['narrow_sizes'].append(len(sub))
                    s['narrow_C_move_gt0p05'] += int((np.abs(vs - vs.mean()) > 0.05).sum())
                    s['narrow_rows_contiguous'] += int((np.diff(sub) == 1).all()); s['narrow_pos_noncontig'] += int(not contig)
                    s['narrow_noncontig_has_T_between'] += int((not contig) and (~isC[idx[(idx > sub.min()) & (idx < sub.max())]]).any())
                if mode != 'empty':
                    M[sub, pos[c]] = vs.mean(); moved[sub] = True
    return M, moved


def scores(B, ci, M):
    X = np.ascontiguousarray(M[:, ci], dtype=np.float32)
    return np.mean([b.predict(X, num_threads=E.NTH) for b in B], 0)


def other_rank_cols_check(rec, pos, MASS, TSID):
    """R7 の静的な代わり: 5 列以外の rank 列 c について、元の量 (同じ名前の _gap/_z/本体の列) が同じ C 行 (同じ mass) の組の中で c の値が
    違う組の数 (> 0 なら行の順に依る割りがある)。元の量の列が見つからない列は、値が全部違う (並べ替え型) かだけを数える"""
    cols = list(pos)
    rk = [c for c in cols if c.endswith('_rank') or '_rank_' in c or c.endswith('rank_spread') or c.endswith('rank_worst') or '_rank__' in c]
    rk = [c for c in rk if c not in TIE5]
    out = {}
    for c in rk:
        base = c.replace('_rank', '')
        cand = [base + '_gap', base, base + '_z', base + '_sum', c.replace('_rank', '_gap'), c.replace('rank', 'gap')]
        src = next((s for s in cand if s in pos and s != c), None)
        d = dict(src=src, groups=0, groups_split=0, mols_perm=0, mols=0)
        for m, r in rec.items():
            pid = r['pid']; g = pid < 0
            isC = np.zeros(len(pid), bool); isC[~g] = TSID[pid[~g]] < 0
            v = r['M'][:, pos[c]]
            d['mols'] += 1
            d['mols_perm'] += int(len(np.unique(v)) == len(v) and len(v) > 2)
            if src is None:
                continue
            ci = np.where(isC)[0]
            if len(ci) < 2:
                continue
            key = np.stack([r['M'][ci, pos[src]].astype(np.float64), np.round(MASS[pid[ci]], 6)], 1)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            for gi in np.where(cnt > 1)[0]:
                idx = ci[inv.ravel() == gi]
                d['groups'] += 1
                d['groups_split'] += int(len(np.unique(v[idx])) > 1)
        out[c] = d
    return out


MODES = ('exact', 'tol')


def mol_row(r, pos, MASS, TSID, Mt, moved, BO, ci, P, sb, Lb, pre):
    row = {f'{pre}n_C_rows_moved': int(moved.sum()),
           f'{pre}max_rank_move': float(np.abs(Mt[:, [pos[c] for c in TIE5]] - r['M'][:, [pos[c] for c in TIE5]]).max())}
    kmv, kfirst = {}, {}
    for i, k in enumerate(r['key']):
        kmv[k] = kmv.get(k, False) or bool(moved[i]); kfirst.setdefault(k, i)
    for a in BO:
        st = scores(BO[a], ci[a], Mt)
        Lt = E.order(st, r, P)
        kb, kt = Lb[a]['keys'], Lt['keys']
        q = pre + a + '_'
        row.update({q + 'top25_changed': kb[:25] != kt[:25], q + 'top1_changed': kb[0] != kt[0],
                    q + 'top2set_changed': set(kb[:2]) != set(kt[:2]), q + 'top12_swapped': len(kb) > 1 and kb[0] == kt[1] and kb[1] == kt[0],
                    q + 'top1_in_interval_base': kmv[kb[0]],
                    q + 'gap12_tie': float(Lt['scs'][0] - Lt['scs'][1]) if len(kt) > 1 else None,
                    q + 'score_tie12_tie': len(kt) > 1 and Lt['scs'][0] == Lt['scs'][1],
                    q + 'raw_tie12_tie': len(kt) > 1 and st[kfirst[kt[0]]] == st[kfirst[kt[1]]]})
        pb = {k: i for i, k in enumerate(kb[:25])}; pt = {k: i for i, k in enumerate(kt[:25])}
        ch = [k for k in set(pb) | set(pt) if pb.get(k) != pt.get(k)]
        row[q + 'n_keys_changed25'] = len(ch)
        row[q + 'n_keys_changed25_in_interval'] = int(sum(kmv[k] for k in ch))
        if len(kb) > 1:
            p0, p1 = r['pid'][kfirst[kb[0]]], r['pid'][kfirst[kb[1]]]
            row[q + 'top12_both_C_tol_mass_base'] = bool(p0 >= 0 and p1 >= 0 and TSID[p0] < 0 and TSID[p1] < 0 and abs(MASS[p0] - MASS[p1]) <= TOL)
            row[q + 'top12_both_in_interval_base'] = bool(kmv[kb[0]] and kmv[kb[1]])
    return row


def new_stat():
    return dict(wide_groups=0, wide_C_rows=0, wide_C_move_gt0p05=0, multi_mass_groups=0, multi_mass_groups_with_T=0,
                narrow_groups=0, narrow_C_rows=0, narrow_size_max=0, narrow_sizes=[], narrow_C_move_gt0p05=0, narrow_rows_contiguous=0,
                narrow_pos_noncontig=0, narrow_noncontig_has_T_between=0)


def stage_s0a():
    import lightgbm as lgb
    import p105_score as SC
    MASS, TSID = pool_meta()
    P = E.pop1()
    pep = SC.pepfree()                                     # MB32 の id (正解は読まない、i6 の pep の印だけ)
    RK = {a: pickle.load(open(p, 'rb')) for a, p in RKP.items()}
    BO = {a: [lgb.Booster(model_str=s) for s in rk['boosters']] for a, rk in RK.items()}
    for a, rk in RK.items():
        miss = [c for c in TIE5 if c not in rk['features']]
        print(f'[p108 s0a] ranker {a}: 特徴 {len(rk["features"])}、rank 5 列のうち無い列 {miss}', flush=True)
        assert not miss
    out = dict(stage='s0a', truth_read=False, tol_da=TOL, rank5=list(TIE5), modes=list(MODES), panels={}, other_rank_cols={})
    per = []
    for panel in E.PANELS:
        rec, pos = E.load_eval(os.path.join(E.P2K.rows_dir('p2s11'), 'eval', panel))
        assert len(rec) > 0
        ci = {a: [pos[f] for f in rk['features']] for a, rk in RK.items()}
        L0 = json.load(open(os.path.join(E.P2, 'lists_p2s11', f'{panel}.json')))
        stat = {md: {c: new_stat() for c in TIE5} for md in MODES}
        id_mis = tie0_mis = 0
        for m, r in rec.items():
            M0, _ = neutralize(r, pos, MASS, TSID, mode='empty')
            assert np.array_equal(M0.astype(np.float32), r['M']), 'tie0 が保存の行と違う'
            row = dict(panel=panel, molecule_id=str(m), sub=('mb32' if str(m) in pep else 'pep84') if panel == 'mb116' else panel, n_rows=len(r['pid']))
            sb, Lb = {}, {}
            for a in BO:
                sb[a] = scores(BO[a], ci[a], r['M']); Lb[a] = E.order(sb[a], r, P)
                Lz = E.order(scores(BO[a], ci[a], M0), r, P)
                tie0_mis += int(Lz['keys'] != Lb[a]['keys'])
                if a == 'p2s11':
                    id_mis += int(L0[m]['keys'] != Lb[a]['keys'])
                kb = Lb[a]['keys']
                row[a + '_gap12_base'] = float(Lb[a]['scs'][0] - Lb[a]['scs'][1]) if len(kb) > 1 else None
                row[a + '_score_tie12_base'] = len(kb) > 1 and Lb[a]['scs'][0] == Lb[a]['scs'][1]
            for md in MODES:
                Mt, moved = neutralize(r, pos, MASS, TSID, stat[md], mode=md)
                row.update(mol_row(r, pos, MASS, TSID, Mt, moved, BO, ci, P, sb, Lb, md + '_'))
            per.append(row)
        assert tie0_mis == 0, f'{panel}: tie0 の list が base と違う {tie0_mis}'
        assert id_mis == 0, f'{panel}: p2s11 の base が保存の list と違う {id_mis}'
        for md in MODES:
            for c in stat[md]:
                sz = stat[md][c].pop('narrow_sizes')
                stat[md][c]['narrow_size_median'] = float(np.median(sz)) if sz else None
                stat[md][c]['narrow_size_p90'] = float(np.quantile(sz, 0.9)) if sz else None
        out['panels'][panel] = dict(n=len(rec), interval_stats=stat, identity=dict(p2s11_vs_saved_list_mismatch=id_mis, tie0_vs_base_mismatch=tie0_mis))
        if panel == 'mb116':
            out['other_rank_cols'] = other_rank_cols_check(rec, pos, MASS, TSID)
        print(f'[p108 s0a] {panel} n {len(rec)} 区間 (exact) {json.dumps({c: (s["narrow_groups"], s["narrow_C_rows"]) for c, s in stat["exact"].items()})}', flush=True)
    X = pd.DataFrame(per)
    os.makedirs(OUT, exist_ok=True)
    X.to_parquet(os.path.join(OUT, 's0a_per_molecule.parquet'))
    summ = {}
    for sub, d in X.groupby('sub'):
        s = dict(n=len(d))
        for a in RK:
            gb = d[f'{a}_gap12_base'].dropna()
            s[f'{a}_base'] = dict(gap12_median=float(gb.median()), gap12_lt0p1=int((gb < 0.1).sum()), score_tie12=int(d[f'{a}_score_tie12_base'].sum()))
        for md in MODES:
            q0 = md + '_'
            sm = dict(mols_any_C_row_moved=int((d[q0 + 'n_C_rows_moved'] > 0).sum()), C_rows_moved_median=float(d[q0 + 'n_C_rows_moved'].median()),
                      mols_rank_move_gt0p05=int((d[q0 + 'max_rank_move'] > 0.05).sum()))
            for a in RK:
                q = q0 + a + '_'
                gt = d[q + 'gap12_tie'].dropna(); ch = int(d[q + 'n_keys_changed25'].sum()); t25 = d[q + 'top25_changed'].astype(bool)
                dg = (d[q + 'gap12_tie'] - d[a + '_gap12_base']).abs()
                sm[a] = dict(top25_changed=int(t25.sum()), top1_changed=int(d[q + 'top1_changed'].sum()),
                             top2set_changed=int(d[q + 'top2set_changed'].sum()), top12_swapped=int(d[q + 'top12_swapped'].sum()),
                             top1_in_interval_base=int(d[q + 'top1_in_interval_base'].sum()),
                             top12_both_in_interval_base=int(d[q + 'top12_both_in_interval_base'].fillna(False).astype(bool).sum()),
                             top12_both_C_tol_mass_base=int(d[q + 'top12_both_C_tol_mass_base'].fillna(False).astype(bool).sum()),
                             score_tie12_tie=int(d[q + 'score_tie12_tie'].sum()), raw_tie12_tie=int(d[q + 'raw_tie12_tie'].sum()),
                             keys_changed25=ch, keys_changed25_in_interval_frac=(round(float(d[q + 'n_keys_changed25_in_interval'].sum() / ch), 3) if ch else None),
                             gap12_tie_median=float(gt.median()), gap12_tie_lt0p1=int((gt < 0.1).sum()),
                             abs_gap12_change_median_if_top25_changed=(float(dg[t25].median()) if t25.any() else None))
            s[md] = sm
        summ[sub] = s
    out['summary'] = summ
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 's0a.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print('[p108 s0a] summary', json.dumps(summ, ensure_ascii=False, default=float), flush=True)
    print('[p108 s0a] other rank cols', json.dumps({c: (v['src'], v['groups'], v['groups_split'], v['mols_perm']) for c, v in out['other_rank_cols'].items()}), flush=True)


def stage_seen15():
    """p106_shap.main と同じ選び方 (arm nodv_s11) で L4・対照の id を列挙 (保存の shap_l4.json は上書きしない)"""
    import lightgbm as lgb
    import p105_score as SC
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    T = SC.truth()
    L4, G2, MB32, _, _ = E.l4_g2()
    P = E.pop1()
    rec, pos = E.load_eval(os.path.join(E.P2K.rows_dir('p2s11'), 'eval', 'mb116'))
    rk = pickle.load(open(RKP['nodv_s11'], 'rb'))
    B = [lgb.Booster(model_str=s) for s in rk['boosters']]
    ci = [pos[f] for f in rk['features']]
    ids = {'L4': [], 'ctrl': []}; rks = {'L4': [], 'ctrl': []}
    for m in MB32:                                        # p106_shap と同じ順 (MB32 は sorted)
        r = rec[m]
        sc = scores(B, ci, r['M'])
        L = E.order(sc, r, P)
        Rk = E.S85.Ranker([(m, L['smis'])], T)
        t = Rk.rank(m, L['smis'], n=60)[0]
        if t is None:
            continue
        if m in L4 and t > 1:
            ids['L4'].append(str(m)); rks['L4'].append(int(t))
        elif t == 1 and len(L['keys']) > 1 and L.get('forms') and L['forms'][1] == L['forms'][0]:
            ids['ctrl'].append(str(m)); rks['ctrl'].append(int(t))
    sv = json.load(open(os.path.join(ROOT, 'experiments/evidence/p106-g0/shap_l4.json')))['arms']['nodv_s11']
    assert len(ids['L4']) == sv['L4_summary']['n'] == 4 and rks['L4'] == sv['L4_summary']['e1_rank'], (ids, rks)
    assert len(ids['ctrl']) == sv['ctrl_summary']['n'] == 11, ids
    unseen = sorted(set(MB32) - set(ids['L4']) - set(ids['ctrl']))
    out = dict(stage='seen15', note='PROP-106 の器 (p2nodv_s11・rows_fn_s11) で再計算、shap_l4.json の n・e1 順位と一致を assert',
               L4=ids['L4'], ctrl=ids['ctrl'], n_unseen_mb32=len(unseen), unseen_mb32=unseen)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'seen15.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p108 seen15]', json.dumps(out, ensure_ascii=False), flush=True)


def stage_overlap():
    """MB32 の動く分子を見た 15 (L4・対照) と未見 17 に分ける (正解は読まない: 15 の id は seen15.json、動きは s0a の表)"""
    X = pd.read_parquet(os.path.join(OUT, 's0a_per_molecule.parquet'))
    S = json.load(open(os.path.join(EV, 'seen15.json')))
    grp = {**{m: 'L4' for m in S['L4']}, **{m: 'ctrl' for m in S['ctrl']}, **{m: 'unseen' for m in S['unseen_mb32']}}
    mb = X[X['sub'] == 'mb32'].copy(); mb['g'] = mb.molecule_id.map(grp)
    assert mb.g.notna().all() and len(mb) == 32
    out = {}
    for md in MODES:
        for a in RKP:
            q = f'{md}_{a}_'
            out[f'{md}/{a}'] = {g: dict(n=len(d), top25=int(d[q + 'top25_changed'].sum()), top1=int(d[q + 'top1_changed'].sum()),
                                        top2set=int(d[q + 'top2set_changed'].sum())) for g, d in mb.groupby('g')}
    json.dump(out, open(os.path.join(EV, 'mb32_seen_overlap.json'), 'w'), indent=1)
    print('[p108 overlap]', json.dumps(out), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['s0a', 'seen15', 'overlap'])
    a = ap.parse_args()
    {'s0a': stage_s0a, 'seen15': stage_seen15, 'overlap': stage_overlap}[a.stage]()
