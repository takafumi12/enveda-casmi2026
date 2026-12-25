"""PROP-116 段 0b の集計 (`p116-r0`、.venv = rdkit 2026.3.3、casmi.metric の key)。規則は experiments/evidence/p116-rule/rules.json (動かさない)。

入力: data/processed/p116/r0/<lane>.jsonl (scripts/p116_r0.py の worker 出力) と v5 の保存物
      (e1 = p114/base_v5/<lane>.pkl の tuple[0]、e2 = p112/runs/9c/<lane>/.../eng_lists.json の smiles、PC の 25 本 = pc_lists.json)。
段:
  --stage rule  : L_07 と n_B だけを数えて V2 切り替え規則を当てる (R0 の在否は数えない) → experiments/evidence/p116-r0/v2rule.json
  --stage score : 在否・G_noe2・Δe2_外・G_adj (塊の bootstrap 10,000)・C1 の守り・源の組・L の層・H1/H2/H4・時間
                  → experiments/evidence/p116-r0/score.json、分子ごとの表 data/processed/p116/r0_per_mol.parquet (git 外)
U の在否は metric_key (2026.3.3) で全成分を計算し直して数える。R0 の在否は worker の順位 (正解の key は worker の score_key = 2025.03.6) を使い、
正解の score_key と metric_key が食い違う分子を数える。
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p116_r0_score.py --stage rule
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402
import p115_s0 as S0  # noqa: E402  (layer_of・WBoot・weighted・ci を共用、seed 20261031)

assert metric.rdkit_version_ok()
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
RUNS = os.path.join(PR, 'p112/runs/9c')
R0D = os.path.join(PR, 'p116/r0')
PARTIAL = bool(os.environ.get('P116_PARTIAL'))
EV = os.environ['P116_PARTIAL'] if PARTIAL else os.path.join(ROOT, 'experiments/evidence/p116-r0')
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p116-rule/rules.json')))
WMN = {k: RULES['defs']['w_mhneg'][k] for k in ('MH', 'neg')}
WNP = {'MH': 0.768, 'neg': 0.1072, 'H2O': 0.0232, 'pos_other': 0.1016}
E180 = ('e180_400', 'rest_0', 'rest_1', 'rest_2')
C1L = ('mb32', 'jnp_c1')
MM2A = ('mm2a_0', 'mm2a_1', 'mm2a_2')


def kw_of(l):
    if l in MM2A:   # p114_spec と同じ (U の e2 は p111 の judge の base run)
        return os.path.join(PR, 'p111/judge/runs/base', l, 'kroot/kaggle')
    return os.path.join(RUNS, l, 'kroot/kaggle')
JL = {'j_e180': 'J-e180', 'j_np': 'J-np'}
SEED = S0.SEED
T0 = time.time()


def log(*a):
    print(f'[p116 score {time.time()-T0:.0f}s]', *a, flush=True)


def _mk(s):
    try:
        return metric.metric_key(s)
    except Exception:
        return None


def mk_map(smis, nw):
    cp = os.path.join(PR, 'p116/mk_cache.parquet')
    cache = {}
    if os.path.exists(cp):
        c = pd.read_parquet(cp); cache = dict(zip(c.smiles, c.key))
    need = sorted(set(s for s in smis if s and s not in cache))
    log(f'metric_key: {len(need)} 個を計算 (cache {len(cache)})')
    if need:
        with Pool(nw) as P:
            ks = P.map(_mk, need, chunksize=256)
        cache.update(zip(need, ks))
        pd.DataFrame(dict(smiles=list(cache), key=[cache[s] for s in cache])).to_parquet(cp)
    return cache


def read_lane(lane, tag=''):
    if lane in MM2A and not tag:
        tag = 'mm2a'   # MM2-A は別の起動 (--tag mm2a)
    fn = os.path.join(R0D, f'{lane}{"_" + tag if tag else ""}.jsonl')
    if PARTIAL and not os.path.exists(fn):
        fn = fn + '.tmp'   # 実装の試し (走行中の部分の行)。本番では使わない
    assert os.path.exists(fn), fn
    rows = []
    for x in open(fn):
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            assert PARTIAL, (fn, x[:80])
    for r in rows:
        r['lane'] = lane
    return rows


def lay_of_test(te):
    te = te.copy(); te['molecule_id'] = te.molecule_id.astype(str)
    return te.groupby('molecule_id').apply(lambda d: S0.layer_of(d.adduct, d.ionization_mode)).to_dict()


def load_all(nw, lanes):
    """分子ごとの表: lane, mid, lay, cl, truth_mk (set), e1 (≤20), pc (≤50 の smi), e2 (≤40)、worker の出力"""
    rows = []
    for l in lanes:
        rows += read_lane(l)
    D = pd.DataFrame(rows)
    D['molecule_id'] = D.molecule_id.astype(str)
    # 正解・層・塊
    truth, lay, cl, e1, e2 = {}, {}, {}, {}, {}
    M = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    M['molecule_id'] = M.molecule_id.astype(str)
    s1 = pd.read_parquet(os.path.join(PR, 'p115/s1_per_mol.parquet'))
    s1['molecule_id'] = s1.molecule_id.astype(str)
    s1i = {(a, b): (c, d, e) for a, b, c, d, e in zip(s1.lane, s1.molecule_id, s1.lay, s1.cl, s1.layer)}
    from p110_panel import clusters
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    pn['molecule_id'] = pn.molecule_id.astype(str)
    panel_layer = {}
    for l in lanes:
        sub = D[D.lane == l]
        if l in JL:
            p = pn[pn.panel == JL[l]]
            tsm = {m: str(t).split(',') for m, t in zip(p.molecule_id, p.truth_smiles)}
            gid = dict(zip(p.molecule_id, p.group_id))
            ly = lay_of_test(pd.read_parquet(os.path.join(PR, f'p096/panels/{l}/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode']))
            mids = list(sub.molecule_id)
            for m in mids:
                truth[(l, m)] = tsm[m]; lay[(l, m)] = ly[m]; panel_layer[(l, m)] = JL[l]
            root, _ = clusters(mids, [tsm[m][0] for m in mids], [gid[m] for m in mids])
            for m, c in zip(mids, root):
                cl[(l, m)] = f'{l}_{c}'
        else:
            Ml = M[M.lane == l]
            tsm = dict(zip(Ml.molecule_id, Ml.smiles))
            k = kw_of(l)
            base = pickle.load(open(os.path.join(PR, f'p114/base_v5/{l}.pkl'), 'rb'))
            eng = json.load(open(os.path.join(k, 'working/eng_lists.json')))
            if l in E180:
                for m in sub.molecule_id:
                    a, c, layer = s1i[(l, m)]
                    lay[(l, m)] = a; cl[(l, m)] = c; panel_layer[(l, m)] = layer
            else:
                tp = (os.path.join(PR, f'p111/judge/comp/{l}/test.parquet') if l in MM2A
                      else os.path.join(k, 'input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'))
                ly = lay_of_test(pd.read_parquet(tp, columns=['molecule_id', 'adduct', 'ionization_mode']))
                mids = list(sub.molecule_id)
                if l in MM2A:   # 塊は mm2_split_v1 の cluster (key = 正解の tk)
                    sp = pd.read_parquet(os.path.join(PR, 'p110/mm2_split_v1.parquet'))
                    c_of = dict(zip(sp.key, sp.cluster)); tkm = dict(zip(Ml.molecule_id, Ml.tk))
                    root = [c_of[tkm[m]] for m in mids]
                else:
                    root, _ = clusters(mids, [tsm[m] for m in mids], mids)
                lyr = dict(zip(Ml.molecule_id, Ml.layer))
                for m, c in zip(mids, root):
                    lay[(l, m)] = ly[m]; cl[(l, m)] = f'{l}_{c}'; panel_layer[(l, m)] = lyr[m]
            for m in sub.molecule_id:
                truth[(l, m)] = [tsm[m]]
                e1[(l, m)] = list(base[m][0][:20]) if m in base else []
                e2[(l, m)] = list(eng[m]['smiles'][:40]) if m in eng else []
    smis = set()
    for v in list(truth.values()) + list(e1.values()) + list(e2.values()):
        smis.update(v)
    for v in D.pc_smi:
        smis.update(v or [])
    K = mk_map(smis, nw)
    out = []
    for r in D.itertuples():
        key = (r.lane, r.molecule_id)
        tmk = set(K.get(s) for s in truth[key]) - {None}
        assert tmk, key
        pcs = list(r.pc_smi or [])
        pc_mk = [K.get(s) for s in pcs]
        out.append(dict(lane=r.lane, molecule_id=r.molecule_id, lay=lay[key], cl=cl[key], panel_layer=panel_layer[key],
                        truth_mk=sorted(tmk), truth_sk=list(r.truth_keys),
                        sk_mismatch=set(r.truth_keys) != tmk,
                        e1_mk=[K.get(s) for s in e1.get(key, [])], pc_mk=pc_mk,
                        pc_sk_mismatch=int(sum(a != b for a, b in zip(pc_mk, r.pc_keys or []))),
                        e2_mk=[K.get(s) for s in e2.get(key, [])]))
    X = pd.DataFrame(out).merge(D.drop(columns=['pc_smi', 'pc_S', 'top_keys']), on=['lane', 'molecule_id'])
    return X


def first_pos(lst, tk):
    for i, k in enumerate(lst):
        if k in tk:
            return i + 1
    return 0


def derive(X):
    """U の成分の在否・n_U と J の n_B (o は E180 の C2b)"""
    tk = [set(t) for t in X.truth_mk]
    X['pos_e1'] = [first_pos(a, t) for a, t in zip(X.e1_mk, tk)]
    X['pos_pc'] = [first_pos(a, t) for a, t in zip(X.pc_mk, tk)]
    X['pos_pc25'] = [p if 0 < p <= 25 else 0 for p in X.pos_pc]
    X['pos_e2'] = [first_pos(a, t) for a, t in zip(X.e2_mk, tk)]
    X['U_noe2'] = (X.pos_e1 > 0) | (X.pos_pc > 0)
    X['U'] = X.U_noe2 | (X.pos_e2 > 0)
    X['U_pc25'] = (X.pos_e1 > 0) | (X.pos_pc25 > 0) | (X.pos_e2 > 0)
    noe2 = [set(a) | set(b) - {None} for a, b in zip(X.e1_mk, X.pc_mk)]
    noe2 = [s - {None} for s in noe2]
    allk = [s | (set(c) - {None}) for s, c in zip(noe2, X.e2_mk)]
    X['n_Unoe2'] = [len(s) for s in noe2]
    X['n_U'] = [len(s) for s in allk]
    ov = []
    for s, c, l, pl in zip(noe2, X.e2_mk, X.lane, X.panel_layer):
        c = set(c) - {None}
        if l in E180 and pl == 'C2b' and c:
            ov.append(len(c & s) / len(c))
    o = float(np.mean(ov)) if ov else (0.0 if PARTIAL else float('nan'))
    add = int(round(40 * (1 - o)))
    isJ = X.lane.isin(list(JL))
    X['n_B'] = np.where(isJ, X.n_Unoe2 + add, X.n_U)
    return X, dict(o=o, n_o=len(ov), e2_add=add)


def v2rule(X, o):
    J = X[X.lane == 'j_e180']
    assert PARTIAL or len(J) == 1500, len(J)
    mL, mB = float(J.L_07.median()), float(J.n_B.median())
    sw = mL > 0.2 * mB
    return dict(o=o, L07_median=mL, nB_median=mB, threshold=0.2 * mB, switch_to_V2=bool(sw), main='V2' if sw else 'R0',
                L07_q=[float(x) for x in np.percentile(J.L_07, [10, 25, 50, 75, 90])],
                nB_q=[float(x) for x in np.percentile(J.n_B, [10, 25, 50, 75, 90])],
                L07_layers=dict(le10=int((J.L_07 <= 10).sum()), m10_50=int(((J.L_07 > 10) & (J.L_07 <= 50)).sum()), gt50=int((J.L_07 > 50).sum())))


def hit(r, n):
    return np.array([(x is not None and not (isinstance(x, float) and np.isnan(x)) and x <= k) for x, k in zip(r, n)], bool)


def lm_stats(lm, w=None):
    o = {a: dict(n=v[2], pt=float(v[0][0]), lo=float(np.percentile(v[1][:, 0], 2.5)), hi=float(np.percentile(v[1][:, 0], 97.5))) for a, v in lm.items()}
    return o


def wsum(lm, w):
    ks = [a for a in w if a in lm]
    ws = np.array([w[a] for a in ks]); ws = ws / ws.sum()
    pt = sum(wi * lm[a][0][0] for wi, a in zip(ws, ks)); bt = sum(wi * lm[a][1][:, 0] for wi, a in zip(ws, ks))
    return float(pt), bt


def summ(pt, bt):
    return dict(pt=pt, lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)), se=float(np.std(bt)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['rule', 'score'], required=True)
    ap.add_argument('--lanes', default='j_e180,e180_400,rest_0,rest_1,rest_2,mb32,jnp_c1,j_np')
    a = ap.parse_args()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(EV, exist_ok=True)
    X = load_all(nw, a.lanes.split(','))
    X, od = derive(X)
    log('分子', X.groupby('lane').size().to_dict(), od)
    if a.stage == 'rule':
        res = v2rule(X, od)
        json.dump(res, open(os.path.join(EV, 'v2rule.json'), 'w'), indent=1, ensure_ascii=False)
        print(json.dumps(res, ensure_ascii=False))
        return
    vr = json.load(open(os.path.join(EV, 'v2rule.json')))
    main_col = 'r_V2' if vr['switch_to_V2'] else 'r_R0'
    res = dict(rules='experiments/evidence/p116-rule/rules.json', v2rule=vr, main_rank=main_col, o=od, n=X.groupby('lane').size().to_dict())
    for c in ('r_R0', 'r_V2', 'r_V2p', 'r_fz'):
        if c not in X:
            X[c] = None
    X['R0_in'] = hit(X[main_col], X.n_B)
    for c in ('r_R0', 'r_V2', 'r_V2p', 'r_fz'):
        X[f'{c}_in'] = hit(X[c], X.n_B)
    # ---- 健全性・食い違い
    hl = {}
    hl['sk_vs_mk_truth_mismatch'] = {l: int(X[(X.lane == l)].sk_mismatch.sum()) for l in X.lane.unique()}
    hl['pc_entry_sk_vs_mk_mismatch_rows'] = {l: int(X[X.lane == l].pc_sk_mismatch.sum()) for l in X.lane.unique()}
    # H4
    for l in X.lane.unique():
        s = X[X.lane == l]
        assert (s.n_pc_window > 0).any() and (s.n_cand_entries > 0).any(), (l, '窓の候補 0')
        if l not in JL:
            assert s.L_ref.sum() > 0, (l, 'lib の参照 0')
    hl['H4_window0_mols'] = {l: int((X[X.lane == l].n_cand_entries == 0).sum()) for l in X.lane.unique()}
    hl['H4_libref0_mols'] = {l: int((X[X.lane == l].L_ref == 0).sum()) for l in X.lane.unique()}
    # J: P の外の分子は U も R0 も 0
    pm = pd.read_parquet(os.path.join(PR, 'p116/pop_member.parquet'))
    pm['molecule_id'] = pm.molecule_id.astype(str)
    inP = {(p, m): bool(v) for p, m, v in zip(pm.panel, pm.molecule_id, pm.in_P)}
    jn = {}
    for l, p in JL.items():
        s = X[X.lane == l]
        if not len(s):
            continue
        out = [not inP[(p, m)] for m in s.molecule_id]
        out = np.array(out)
        bad_u = int((s.U_noe2.values & out).sum()); bad_r = int((s.R0_in.values & out).sum())
        jn[l] = dict(not_in_P=int(out.sum()), U_hit_notP=bad_u, R0_hit_notP=bad_r,
                     inP_not_in_cand=int((~out & ~s.truth_in_cand.values.astype(bool)).sum()))
        assert bad_u == 0 and bad_r == 0, (l, jn[l])
    hl['J_notP'] = jn
    # H2 (E180): 先頭 25 本が v5 の pc_lists.json と一致
    h2 = dict(n=0, mismatch=0, mismatch_with_truth=0, ex=[])
    for l in E180:
        if l not in set(X.lane):
            continue
        sv = json.load(open(os.path.join(RUNS, l, 'kroot/kaggle/working/pc_lists.json')))
        for r in X[X.lane == l].itertuples():
            a_ = list(sv[r.molecule_id].get('pc_keys') or []); b_ = list(r.pc_keys or [])[:25]
            h2['n'] += 1
            if a_ != b_:
                h2['mismatch'] += 1
                if len(h2['ex']) < 10:
                    h2['ex'].append(dict(lane=l, mid=r.molecule_id, n_saved=len(a_), n_new=len(b_), same_set=set(a_) == set(b_)))
                if bool(set(r.truth_sk) & set(a_)) != bool(set(r.truth_sk) & set(b_)):
                    h2['mismatch_with_truth'] += 1
    hl['H2_E180_pc25'] = h2
    # H2 (J-e180): R (p096/r0) の 25 本の在否との一致
    J = X[X.lane == 'j_e180'].copy()
    Rr, _ = S0.read_R(os.path.join(PR, 'p096/r0/j_e180.json'), {m: t[0] for m, t in zip(J.molecule_id, J.truth_mk)})
    Rin = np.array([bool(Rr.get(m, {}).get('R_in25', False)) for m in J.molecule_id])
    Oin = (J.pos_pc25 > 0).values
    hl['H2_J_in25_agree'] = dict(agree=float((Rin == Oin).mean()), R_only=int((Rin & ~Oin).sum()), ours_only=int((~Rin & Oin).sum()),
                                 R_in25=int(Rin.sum()), ours_in25=int(Oin.sum()))
    # ---- recall の層 (bootstrap)
    def boot_lane(S_, seed):
        return S0.WBoot(S_.cl.values, seed=seed)

    Jb = boot_lane(J, SEED)
    msk = np.ones(len(J), bool)
    layJ = J.lay.values
    vals = {}
    vals['J_U_noe2'] = S0.WBoot.layer_means(Jb, J.U_noe2.values.astype(float), layJ, msk)
    vals['J_R0'] = S0.WBoot.layer_means(Jb, J.R0_in.values.astype(float), layJ, msk)
    vals['J_G_noe2'] = S0.WBoot.layer_means(Jb, (J.R0_in.values.astype(float) - J.U_noe2.values.astype(float)), layJ, msk)
    E = X[X.lane.isin(E180) & (X.panel_layer == 'C2b')].copy()
    Eb = boot_lane(E, SEED + 1)
    mE = np.ones(len(E), bool); layE = E.lay.values
    vals['E_U'] = S0.WBoot.layer_means(Eb, E.U.values.astype(float), layE, mE)
    vals['E_U_noe2'] = S0.WBoot.layer_means(Eb, E.U_noe2.values.astype(float), layE, mE)
    vals['E_De2'] = S0.WBoot.layer_means(Eb, (E.U.values.astype(float) - E.U_noe2.values.astype(float)), layE, mE)
    vals['E_R0'] = S0.WBoot.layer_means(Eb, E.R0_in.values.astype(float), layE, mE)
    vals['E_G'] = S0.WBoot.layer_means(Eb, (E.R0_in.values.astype(float) - E.U.values.astype(float)), layE, mE)
    res['layers'] = {k: lm_stats(v) for k, v in vals.items()}
    g = {}
    for nm in ('J_U_noe2', 'J_R0', 'J_G_noe2', 'E_U', 'E_U_noe2', 'E_De2', 'E_R0', 'E_G'):
        g[nm] = dict(mhneg=summ(*wsum(vals[nm], WMN)), wnp=summ(*wsum(vals[nm], WNP)))
    pg, bg = wsum(vals['J_G_noe2'], WMN); pe, be = wsum(vals['E_De2'], WMN)
    g['G_adj_mhneg'] = summ(pg - pe, bg - be)
    pg3, bg3 = wsum(vals['J_G_noe2'], WNP); pe3, be3 = wsum(vals['E_De2'], WNP)
    g['G_adj_wnp'] = summ(pg3 - pe3, bg3 - be3)
    # MH だけの Δe2 (§3.4 の注)
    g['G_adj_MHonly'] = summ(float(vals['J_G_noe2']['MH'][0][0] - vals['E_De2']['MH'][0][0]), vals['J_G_noe2']['MH'][1][:, 0] - vals['E_De2']['MH'][1][:, 0])
    g['G_noe2_unweighted'] = float(J.R0_in.mean() - J.U_noe2.mean())
    # 兄弟なしの層 (J-e180: r0_per_mol の sib)
    rp = pd.read_parquet(os.path.join(PR, 'p096/r0_per_mol.parquet'))
    rp = rp[rp.panel == 'j_e180']; sib = dict(zip(rp.molecule_id.astype(str), rp.sib))
    J['sib'] = [sib.get(m) for m in J.molecule_id]
    if J.sib.notna().any():
        ns = ~J.sib.fillna(False).astype(bool).values
        lm = S0.WBoot.layer_means(Jb, (J.R0_in.values.astype(float) - J.U_noe2.values.astype(float)), layJ, ns)
        g['J_G_noe2_nosib'] = dict(n=int(ns.sum()), mhneg=summ(*wsum(lm, WMN)), layers=lm_stats(lm))
    # L の層
    Ll = {}
    for nm, mk in (('le10', J.L_07 <= 10), ('10_50', (J.L_07 > 10) & (J.L_07 <= 50)), ('gt50', J.L_07 > 50)):
        mk = mk.values
        if mk.sum() < 5:
            Ll[nm] = dict(n=int(mk.sum())); continue
        lm = S0.WBoot.layer_means(Jb, (J.R0_in.values.astype(float) - J.U_noe2.values.astype(float)), layJ, mk)
        Ll[nm] = dict(n=int(mk.sum()), mhneg=summ(*wsum(lm, WMN)), U_noe2=float(J.U_noe2[mk].mean()), R0=float(J.R0_in[mk].mean()))
    g['J_L_layers'] = Ll
    # 変種 (J-e180 と E180、同じ n_B、記述)
    var = {}
    for c in ('r_R0', 'r_V2', 'r_V2p', 'r_fz'):
        lmJ = S0.WBoot.layer_means(Jb, X.loc[J.index, f'{c}_in'].values.astype(float) - J.U_noe2.values.astype(float), layJ, msk)
        lmE = S0.WBoot.layer_means(Eb, X.loc[E.index, f'{c}_in'].values.astype(float) - E.U.values.astype(float), layE, mE)
        var[c] = dict(J_G_noe2=summ(*wsum(lmJ, WMN)), E_G=summ(*wsum(lmE, WMN)),
                      J_recall=float(X.loc[J.index, f'{c}_in'].mean()), E_recall=float(X.loc[E.index, f'{c}_in'].mean()))
    res['variants'] = var
    # V1 の曲線 (J-e180、fz の key の順位、全源) と R0 の曲線
    cur = {}
    for c in ('r_fz', main_col):
        cc = {}
        for Kk in (25, 50, 90, 100, 200, 500):
            h = hit(J[c], [Kk] * len(J))
            cc[Kk] = dict(mhneg=sum(WMN[a] * float(h[layJ == a].mean()) for a in WMN) / sum(WMN.values()), raw=float(h.mean()))
        cur[c] = cc
    hit25 = (J.pos_pc > 0).values
    cur['U_PC50_mhneg'] = sum(WMN[a] * float(hit25[layJ == a].mean()) for a in WMN)
    res['J_curves'] = cur
    pcd = json.load(open(os.path.join(ROOT, 'experiments/evidence/p116-pcdepth/pcdepth.json')))
    hl['H2_J_V1_vs_pcdepth'] = dict(ours_50=cur['r_fz'][50]['mhneg'], ours_90=cur['r_fz'][90]['mhneg'],
                                    pcdepth_50=[pcd[k]['50']['w_mhneg'] for k in ('entry', 'n_skel', 'index086')],
                                    pcdepth_90=[pcd[k]['90']['w_mhneg'] for k in ('entry', 'n_skel', 'index086')])
    res['G'] = g
    # ---- H1: E180 の C2b で PC 25 → 50 の増分
    gain = E.U.values & ~E.U_pc25.values
    hl['H1_E180_pc50_gain'] = dict(n_mol=int(gain.sum()), overlap_e2=int((gain & (E.pos_e2 > 0).values).sum()),
                                   wnp=sum(WNP[a] * float(gain[layE == a].mean()) for a in WNP if (layE == a).any()) / sum(WNP[a] for a in WNP if (layE == a).any()),
                                   mhneg=sum(WMN[a] * float(gain[layE == a].mean()) for a in WMN))
    # ---- 源の組 (E180 の C2b)
    src = []
    for r in E.itertuples():
        s = ('e1' if r.pos_e1 else '') + ('PC' if r.pos_pc else '') + ('e2' if r.pos_e2 else '')
        src.append(s or 'none')
    E['src'] = src
    res['E_source_x_R0'] = pd.crosstab(E.src, E.R0_in).rename(columns=str).to_dict()
    # J 系: PC ≤ 50 / fz の 51..n_B / 下 × R0
    jcat = np.where(J.pos_pc > 0, 'PC<=50', np.where(hit(J.r_fz, J.n_B), 'fz51_nB', 'below'))
    res['J_source_x_R0'] = pd.crosstab(jcat, J.R0_in.values).rename(columns=str).to_dict()
    # ---- C1 の守り (e1 ≤ 20 に正解)
    c1 = {}
    for l in [x for x in X.lane.unique() if x not in JL]:
        s = X[X.lane == l]
        if l in E180:
            s = s[s.panel_layer == 'C2b']
        he = s.pos_e1 > 0
        drop = he & ~s.R0_in
        rr_lost = float((1.0 / s.pos_e1[drop]).sum() / len(s)) if drop.any() else 0.0
        rk = np.array([x if x is not None and not (isinstance(x, float) and np.isnan(x)) else 10 ** 6 for x in s[main_col]])
        c1[l] = dict(n=int(len(s)), e1_hit=int(he.sum()), dropped=int(drop.sum()), frac=float(drop.sum() / max(he.sum(), 1)),
                     rr_lost_per_n=rr_lost, R0_top5_among_e1hit=float((rk[he.values] <= 5).mean()) if he.any() else None,
                     e1_top5_among_e1hit=float((s.pos_e1[he] <= 5).mean()) if he.any() else None,
                     U=float(s.U.mean()), R0=float(s.R0_in.mean()), n_U_median=float(s.n_U.median()))
    res['C1_guard'] = c1
    # 変種ごとの C1 の守り (落とす分子の数、記述)
    vg = {}
    for c in ('r_R0', 'r_V2', 'r_V2p', 'r_fz'):
        vg[c] = {}
        for l in ('mb32', 'jnp_c1') + MM2A:
            s = X[X.lane == l]
            if not len(s):
                continue
            he = s.pos_e1 > 0
            vg[c][l] = int((he & ~s[f'{c}_in']).sum())
    res['C1_guard_variants'] = vg
    # G_C1 (MM2-A、同じ予算 n_U での R0 − U、MH + neg) と D(f)
    MA = X[X.lane.isin(MM2A)].copy()
    if len(MA):
        Mb = boot_lane(MA, SEED + 2)
        lmM = S0.WBoot.layer_means(Mb, MA.R0_in.values.astype(float) - MA.U.values.astype(float), MA.lay.values, np.ones(len(MA), bool))
        pc1, bc1 = wsum(lmM, WMN)
        g['G_C1_mhneg'] = summ(pc1, bc1); g['G_C1_layers'] = lm_stats(lmM)
        df = {}
        for f in RULES['defs'].get('D_f_grid', [0.2, 0.35, 0.5, 0.65, 0.8]):
            df[str(f)] = summ(f * pc1 + (1 - f) * (pg - pe), f * bc1 + (1 - f) * (bg - be))
        g['D_f'] = df
        for c in ('r_V2', 'r_V2p', 'r_fz'):
            lm = S0.WBoot.layer_means(Mb, MA[f'{c}_in'].values.astype(float) - MA.U.values.astype(float), MA.lay.values, np.ones(len(MA), bool))
            var[c]['G_C1'] = summ(*wsum(lm, WMN))
    # 感度: J-e180 で pool の COCONUT に残る正解 (pool_after_J、U は e1 が空なので持てない) を除く
    pj = pm[pm.panel == 'J-e180']; paj = dict(zip(pj.molecule_id, pj.pool_after_J))
    keep = ~np.array([bool(paj.get(m, False)) for m in J.molecule_id])
    lm = S0.WBoot.layer_means(Jb, J.R0_in.values.astype(float) - J.U_noe2.values.astype(float), layJ, keep)
    g['J_G_noe2_excl_poolJ'] = dict(n=int(keep.sum()), mhneg=summ(*wsum(lm, WMN)))
    # V4 (前選別なし、J-e180 の先頭 200 分子): 同じ分子で主の R0 と比べる・時間
    fv = os.path.join(R0D, 'j_e180_v4.jsonl')
    if os.path.exists(fv):
        V = pd.DataFrame([json.loads(x) for x in open(fv)])
        V['molecule_id'] = V.molecule_id.astype(str)
        Jm = J.set_index('molecule_id')
        nB = Jm.loc[V.molecule_id, 'n_B'].values
        v4in = hit(V.r_R0, nB); main_in = Jm.loc[V.molecule_id, 'R0_in'].values
        res['V4'] = dict(n=int(len(V)), R0_in_v4=float(v4in.mean()), R0_in_main=float(main_in.mean()),
                         v4_only=int((v4in & ~main_in).sum()), main_only=int((~v4in & main_in).sum()),
                         secs_median=float(V.secs.median()), secs_mean=float(V.secs.mean()),
                         secs_main_same_mols_mean=float(Jm.loc[V.molecule_id, 'secs'].mean()),
                         n_cand_median=float(V.n_cand_entries.median()),
                         est_400mol_4cpu_h=float(V.secs.mean() * 400 / 4 / 3600),
                         T_median={k: float(np.median([t.get(k, 0) for t in V['T']])) for k in ('pc_pass1', 'lib', 'fp', 'keys')})
    # J-np (記述)
    if 'j_np' in set(X.lane):
        s = X[X.lane == 'j_np']
        res['J_np'] = dict(note='J 系は e1 が空 (規則)、J-np の正解は pool の COCONUT に残り PC は pool の key を飛ばすので U_noe2 は構造的に ~0 → R0 の絶対値だけ読む',
                           n=int(len(s)), U_noe2=float(s.U_noe2.mean()), R0=float(s.R0_in.mean()), nB_median=float(s.n_B.median()),
                           layers={a: dict(n=int((s.lay == a).sum()), U_noe2=float(s.U_noe2[s.lay == a].mean()), R0=float(s.R0_in[s.lay == a].mean()))
                                   for a in S0.LAYS if (s.lay == a).any()})
    # ---- 時間・大きさ
    tm = {}
    for l in X.lane.unique():
        s = X[X.lane == l]
        tm[l] = dict(secs_median=float(s.secs.median()), secs_mean=float(s.secs.mean()),
                     n_cand_median=float(s.n_cand_entries.median()), n_pc_window_median=float(s.n_pc_window.median()),
                     n_pool_win_median=float(s.n_pool_win.median()), n_e2_win_median=float(s.n_e2_win.median()),
                     n_B_median=float(s.n_B.median()), L07_median=float(s.L_07.median()),
                     T_median={k: float(np.median([t.get(k, 0) for t in s['T']])) for k in ('pc_pass1', 'lib', 'fp', 'keys')})
    res['time'] = tm
    res['health'] = hl
    X.drop(columns=['T']).to_parquet(os.path.join(EV if PARTIAL else os.path.join(PR, 'p116'), 'r0_per_mol.parquet'))
    json.dump(res, open(os.path.join(EV, 'score.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o))
    log('G_adj', g['G_adj_mhneg'], 'G_noe2', g['J_G_noe2']['mhneg'], 'De2', g['E_De2']['mhneg'], 'E_G', g['E_G']['mhneg'])
    log('G_C1', g.get('G_C1_mhneg'), 'D', {k: round(v['pt'], 4) for k, v in g.get('D_f', {}).items()}, 'V4', res.get('V4'), 'excl', g['J_G_noe2_excl_poolJ'])
    log('C1', {k: (v['e1_hit'], v['dropped']) for k, v in c1.items()}, 'H1', hl['H1_E180_pc50_gain'], 'H2', h2['mismatch'], hl['H2_J_in25_agree'])


if __name__ == '__main__':
    main()
