"""PROP-115 段 0′ (`p115-s0`): 保存物だけの漏斗と A 段の仕様 4 つの出力 (.venv = rdkit 2026.3.3、casmi.metric の key)。

規則は experiments/evidence/p115-rule/rules.json (段 0′ の集計の前に固定)。入力:
  R      = data/processed/p096/r0/<panel>.json (Q の腕: skel{fz_rank,in_pass2,in5000}・iso_rank・iso_n・iso_sub、mol の n_iso・n_window・n_skel・n_formulas)
  v5     = data/processed/p112/runs/9c/<lane>/kroot/kaggle/working/pc_lists.json (25 本) + p114/base_v5・keys・replay (post の連鎖、r_e1・r_post)
  member = data/processed/p114/member.parquet (正解の key・層 C1/C2a/C2b/C3)
出力: experiments/evidence/p115-s0/s0.json (集計だけ)、分子ごとの表は data/processed/p115/s0_per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p115_s0.py
"""
import json, os, pickle, sys, time
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402
import p114_spec as SP  # noqa: E402

assert metric.rdkit_version_ok()
from rdkit import Chem, RDLogger, DataStructs  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
RDLogger.DisableLog('rdApp.*')

RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p115-rule/rules.json')))
EV = os.path.join(ROOT, 'experiments/evidence/p115-s0')
OUTP = os.path.join(PR, 'p115')
NB = int(os.environ.get('P115_NB', RULES['bootstrap']['n'])); SEED = RULES['bootstrap']['seed']
LAYS = RULES['layers']['priority']; WNP = RULES['w_np']['main']; WNP_RAW = RULES['w_np']['raw']
GRID = RULES['specs']['a']['grid']; NMIN = RULES['layers']['n_min']
T0 = time.time()


def log(*a):
    print(f'[p115 s0 {time.time()-T0:.0f}s]', *a, flush=True)


def rr(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def layer_of(adducts, modes):
    a, m = set(adducts), set(modes)
    if '[M+H]+' in a:
        return 'MH'
    if m == {'negative'}:
        return 'neg'
    if '[M-H2O+H]+' in a:
        return 'H2O'
    return 'pos_other'


def formula(s):
    m = Chem.MolFromSmiles(s) if s else None
    return CalcMolFormula(m) if m is not None else None


# ------------------------------------------------------------------ bootstrap (塊、層の重み付き)
class WBoot:
    def __init__(self, groups, n=NB, seed=SEED):
        self.u, self.inv = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
        idx = np.random.default_rng(seed).integers(0, len(self.u), (n, len(self.u)))
        self.M = np.zeros((n, len(self.u)), np.float32)
        for b in range(n):
            self.M[b] = np.bincount(idx[b], minlength=len(self.u))

    def layer_means(self, Y, lay, mask):
        """Y: (n, G)。返り値 dict layer -> (point (G,), boot (NB, G))"""
        Y = np.asarray(Y, float)
        if Y.ndim == 1:
            Y = Y[:, None]
        out = {}
        for a in LAYS:
            mk = mask & (lay == a)
            if not mk.any():
                continue
            C = np.bincount(self.inv[mk], minlength=len(self.u)).astype(np.float32)
            S = np.stack([np.bincount(self.inv[mk], weights=Y[mk, g], minlength=len(self.u)) for g in range(Y.shape[1])], 1).astype(np.float32)
            c = self.M @ C; s = self.M @ S
            pt = Y[mk].mean(0)
            bt = np.where(c[:, None] > 0, s / np.maximum(c[:, None], 1), pt[None, :])
            out[a] = (pt, bt, int(mk.sum()))
        return out


def weighted(lm, w):
    ks = [a for a in lm]
    ws = np.array([w[a] for a in ks]); ws = ws / ws.sum()
    pt = sum(wi * lm[a][0] for wi, a in zip(ws, ks)); bt = sum(wi * lm[a][1] for wi, a in zip(ws, ks))
    return pt, bt


def ci(bt):
    lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
    return lo, hi


def k_at(curve, thr):
    """格子の値の曲線 (G,) で thr 以上になる最小の K (無ければ None)"""
    for K, v in zip(GRID, curve):
        if v >= thr:
            return K
    return None


def knee(curve, step):
    for i in range(len(GRID) - 1):
        if curve[i + 1] - curve[i] < step:
            return GRID[i]
    return GRID[-1]


# ------------------------------------------------------------------ R の読み
def read_R(path, truth_tk, arm='Q'):
    d = json.load(open(path))
    out = {}
    for mid, r in d['mol'].items():
        tk = truth_tk.get(mid)
        if tk is None:
            continue
        a = r['arms'].get(arm, {})
        sk = r.get('skel_smiles', {})
        rows = [i for i, s in sk.items() if metric.metric_key(s) == tk]
        skel = a.get('skel') or {}
        fzr = [skel[i]['fz_rank'] for i in rows if i in skel and skel[i].get('fz_rank') is not None]
        pc_keys = list(a.get('pc_keys') or [])   # R の保存の key (fwd 環境の score_key)。再計算は重いのでしない
        out[mid] = dict(R_has=True, R_rows=len(rows), R_fz_rank=min(fzr) if fzr else np.nan,
                        R_in_pass2=any(skel.get(i, {}).get('in_pass2') for i in rows),
                        R_in5000=any(skel.get(i, {}).get('in5000') for i in rows),
                        R_iso_rank=a.get('iso_rank', np.nan), R_iso_n=a.get('iso_n', 0), R_iso_sub=bool(a.get('iso_sub', False)),
                        R_n_iso=r.get('n_iso', 0), R_n_window=r.get('n_window', 0), R_n_skel=r.get('n_skel', 0),
                        R_n_formulas=r.get('n_formulas', np.nan), R_zsd=a.get('z_sd', np.nan), R_target=r.get('target', np.nan),
                        R_in25=tk in pc_keys, R_pos25=(pc_keys.index(tk) + 1) if tk in pc_keys else 0, R_n_pass2=a.get('n_pass2', 0),
                        R_win_idx=[int(i) for i in rows], R_pc=list(a.get('pc') or []), R_truth_formula=r.get('truth_formula'))
    return out, d['meta']


def pop_of(target, idx):
    """正解の entry の知名度 (p026 pctier の index、b420 の prior)"""
    if not idx or not np.isfinite(target):
        return np.nan
    a0 = int(np.searchsorted(_POP['mass'], float(target) - float(target) * 10 * 1e-6, 'left'))
    return float(max(float(_POP['ls'][a0 + i]) + float(_POP['lp'][a0 + i]) for i in idx))


_POP = {}


def _mk_in(job):
    tk, smis = job
    return tk in {metric.metric_key(x) for x in smis}


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTP, exist_ok=True)
    A = os.path.join(PR, 'kaggle_assets')
    _POP['mass'] = np.load(os.path.join(A, 'casmi26-p026-pctier/pc_mass.npy'), mmap_mode='r')
    PP = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior')
    _POP['ls'] = np.load(os.path.join(PP, 'pc_lsid.npy'), mmap_mode='r'); _POP['lp'] = np.load(os.path.join(PP, 'pc_lpmid.npy'), mmap_mode='r')
    assert len(_POP['ls']) == len(_POP['mass']), (len(_POP['ls']), len(_POP['mass']))
    res = dict(rules='experiments/evidence/p115-rule/rules.json', health={}, notes=[])

    # ---------------------------------------------------------- 主: member + adduct の層
    M = pd.read_parquet(os.path.join(SP.OUT, 'member.parquet'))
    M['molecule_id'] = M.molecule_id.astype(str)
    main = M[M.panel.isin(['e180_400', 'rest1172'])].copy()
    ad = []
    for p in ('e180_400', 'e180_rest1172'):
        t = pd.read_parquet(os.path.join(PR, 'p033/panels', p, 'test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
        ad.append(t)
    ad = pd.concat(ad); ad['molecule_id'] = ad.molecule_id.astype(str)
    L = ad.groupby('molecule_id').apply(lambda g: layer_of(g.adduct, g.ionization_mode))
    main['lay'] = main.molecule_id.map(L)
    assert main.lay.notna().all(), 'adduct の層が欠ける'
    assert (main.lay == 'MH').eq(main.has_mh).all(), 'MH の層と member.has_mh が違う'
    # 塊
    AU = pd.read_parquet(os.path.join(SP.OUT, 'auc_per_molecule.parquet'))[['lane', 'molecule_id', 'cluster']]
    AU['molecule_id'] = AU.molecule_id.astype(str)
    main = main.merge(AU, on=['lane', 'molecule_id'], how='left')
    assert main.cluster.notna().all()
    main['cl'] = 'er_' + main.cluster.astype(int).astype(str)

    # ---------------------------------------------------------- v5: 25 本・post の連鎖
    rows = []
    for s in ['e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'jnp_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2']:
        R = pd.read_parquet(os.path.join(SP.OUT, 'replay', s, 'map', 'rows.parquet'))
        R = R[R.arm.isin(['base', 'noframe'])].copy(); R['lane'] = s
        rows.append(R)
    RW = pd.concat(rows, ignore_index=True); RW['molecule_id'] = RW.molecule_id.astype(str)
    B = RW[RW.arm == 'base'].set_index(['lane', 'molecule_id'])
    main = main.join(B[['r_e1', 'r_post', 'top1']], on=['lane', 'molecule_id'])
    assert main.r_post.notna().all(), 'post の行が欠ける'
    import p114_map as PM
    st_base, st_nof = {}, {}
    pcl_all = {}
    for s in ['e180_400', 'rest_0', 'rest_1', 'rest_2']:
        sp = SP.spec(s)
        keys = pickle.load(open(os.path.join(SP.OUT, 'keys', f'{s}.pkl'), 'rb'))
        base = pickle.load(open(os.path.join(SP.OUT, 'base_v5', f'{s}.pkl'), 'rb'))
        pc = json.load(open(os.path.join(sp['kw'], 'pc_lists.json')))
        eng = json.load(open(os.path.join(sp['kw'], 'eng_lists.json')))
        pcl_all.update({(s, m): v for m, v in pc.items()})
        for arm, D in (('base', st_base), ('noframe', st_nof)):
            X = RW[(RW.lane == s) & (RW.arm == arm)].set_index('molecule_id')
            D.update({(s, m): v for m, v in zip(X.index, PM.loss_states(s, keys, base, pc, eng, X.r_post, X.top1, arm, 0.9))})
    main['state'] = [st_base[(l, m)] for l, m in zip(main.lane, main.molecule_id)]
    main['state_nof'] = [st_nof[(l, m)] for l, m in zip(main.lane, main.molecule_id)]
    c2b = main.layer == 'C2b'
    h1 = dict(Counter(main.state[c2b]))
    res['health']['1_states_C2b'] = h1
    assert h1 == {'hit': 170, 'isomer': 257, 'formula': 17, 'pool_out': 1083}, h1
    # 25 本
    in25, pos25, f_top, forms25, nfk_mis = [], [], [], [], 0
    for l, m, tk in zip(main.lane, main.molecule_id, main.tk):
        v = pcl_all.get((l, m)) or {}
        ks = v.get('pc_keys') or []
        p = (ks.index(tk) + 1) if tk in ks else 0
        in25.append(p > 0); pos25.append(p)
        smis = v.get('pc') or []
        fs = [formula(x) for x in smis]
        forms25.append(fs); f_top.append(fs[0] if fs else None)
    main['in25'] = in25; main['pos25'] = pos25; main['f_top'] = f_top
    # pc_keys (2025.03.6) と metric_key (2026.3.3) の食い違い: C2b の 25 本を並列で
    from multiprocessing import Pool
    jobs = [(tk, (pcl_all.get((l, m)) or {}).get('pc') or []) for l, m, tk, ly in zip(main.lane, main.molecule_id, main.tk, main.layer) if ly == 'C2b']
    with Pool(int(os.environ.get('CASMI_MAX_WORKERS', '8'))) as P:
        mk_in = P.map(_mk_in, jobs, chunksize=8)
    nfk_mis = int(sum(int(a_ != b_) for a_, b_ in zip(mk_in, main.in25[main.layer == 'C2b'])))
    res['health']['2b_pckeys_vs_metric_key_mismatch'] = nfk_mis
    gain = (main.state_nof == 'pool_out') & (main.state != 'pool_out')
    h2 = dict(n_frame_gain=int(gain[c2b].sum()), n_gain_not_in25=int((gain & ~main.in25 & c2b).sum()))
    res['health']['2_frame_gain_in25'] = h2
    log('health 1・2', h1, h2)
    # 25 本 ⊂ 窓 w0
    bad3 = int((main.in25 & ~main.pc).sum())
    res['health']['3_in25_not_w0'] = bad3
    assert bad3 == 0, bad3

    # ---------------------------------------------------------- R
    Rm = {}
    for p, fn in (('e180_400', 'e180_400'), ('rest1172', 'e180_rest1172')):
        sub = main[main.panel == p]
        x, meta = read_R(os.path.join(PR, 'p096/r0', f'{fn}.json'), dict(zip(sub.molecule_id, sub.tk)))
        Rm.update(x)
    Rdf = pd.DataFrame.from_dict(Rm, orient='index')
    main = main.join(Rdf, on='molecule_id')
    main['R_has'] = main.R_has.fillna(False).astype(bool)
    rp = pd.read_parquet(os.path.join(PR, 'p096/r0_per_mol.parquet'))
    rp = rp[rp.panel.isin(['e180_400', 'e180_rest1172'])].set_index('molecule_id')
    main['reach'] = main.molecule_id.map(rp.reach_window).fillna(False).astype(bool)
    main['sibR'] = main.molecule_id.map(rp.sib)
    main['tc_train'] = main.molecule_id.map(rp.tc)
    # reach の定義と R_rows の一致 (R の reach_window = rows あり かつ pool に無い)
    res['health']['4_R_missing'] = int((~main.R_has).sum())
    res['health']['4_reach_vs_rows'] = int((main.reach & ~(main.R_rows.fillna(0) > 0)).sum())
    res['health']['4_zsd0'] = int((main.R_zsd.fillna(0) <= 0).sum())
    res['health']['4_reach_no_fzrank_but_inpass2'] = int((main.reach & main.R_in_pass2.fillna(False).astype(bool) & main.R_fz_rank.isna()).sum())
    # funnel の上書き (実物の通過が優先)
    main['pass_win'] = main.reach | main.in25 | (main.r_post > 0)
    main['pass_pre'] = (main.reach & main.R_in_pass2.fillna(False).astype(bool)) | main.in25 | (main.r_post > 0)
    res['version'] = dict(
        n_in25_not_Rreach=int((main.in25 & ~main.reach).sum()), n_in25_not_Rpass2=int((main.in25 & ~main.R_in_pass2.fillna(False).astype(bool)).sum()),
        n_post_not_in25=int(((main.r_post > 0) & ~main.in25).sum()),
        in25_agree_v5_R={p: float((main.in25 == main.R_in25.fillna(False))[main.panel == p].mean()) for p in ('e180_400', 'rest1172')},
        in25_agree_v5_R_C2b={p: float((main.in25 == main.R_in25.fillna(False))[(main.panel == p) & c2b].mean()) for p in ('e180_400', 'rest1172')})
    main['pop'] = [pop_of(t, ix if isinstance(ix, list) else []) for t, ix in zip(main.R_target, main.R_win_idx)]
    log('R 結合', res['health'], res['version'])

    # ---------------------------------------------------------- 仕様: 主 C2b
    X = main[c2b].reset_index(drop=True)
    lay = X.lay.values
    res['n'] = dict(C2b=int(len(X)), by_layer={a: int((lay == a).sum()) for a in LAYS}, reach_by_layer={a: int((X.reach & (lay == a)).sum()) for a in LAYS},
                    C3=int((main.layer == 'C3').sum()), C3_reach=int((main.reach & (main.layer == 'C3')).sum()))
    wE = {a: (lay == a).mean() for a in LAYS}
    res['w_E180'] = wE
    WB = WBoot(X.cl.values)
    reach = X.reach.values
    inp2 = X.R_in_pass2.fillna(False).astype(bool).values & reach
    fz = X.R_fz_rank.values.astype(float); iso = X.R_iso_rank.values.astype(float)
    win_drop = {a: float(1 - X.reach[lay == a].mean()) for a in LAYS}
    res['window_drop_by_layer'] = win_drop

    def spec_report(lm, w, thr_lab):
        pt, bt = weighted(lm, w)
        lo, hi = ci(bt)
        return dict(point=pt.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                    by_layer={a: dict(n=lm[a][2], point=lm[a][0].tolist(), lo=ci(lm[a][1])[0].tolist(), hi=ci(lm[a][1])[1].tolist(),
                                      nshort=lm[a][2] < NMIN) for a in lm}), bt

    # (b)
    d1 = (~inp2).astype(float)
    rb = ((~inp2) & np.isfinite(iso) & (iso <= RULES['specs']['b']['thr']['iso_cut'])).astype(float)
    lm_b = WB.layer_means(np.stack([d1, rb], 1), lay, reach)
    b = {}
    for wn, w in (('w_np', WNP), ('w_E180', wE), ('w_np_raw', WNP_RAW)):
        r_, _ = spec_report(lm_b, w, 'b')
        b[wn] = dict(d1=dict(point=r_['point'][0], lo=r_['lo'][0], hi=r_['hi'][0]), r_b=dict(point=r_['point'][1], lo=r_['lo'][1], hi=r_['hi'][1]),
                     by_layer={a: dict(n=v['n'], d1=v['point'][0], r_b=v['point'][1], nshort=v['nshort']) for a, v in r_['by_layer'].items()})
    d1w, rbw = b['w_np']['d1']['point'], b['w_np']['r_b']['point']
    tb = RULES['specs']['b']['thr']
    out_b = 'keep' if d1w < tb['d1'] else ('switch' if rbw >= tb['r_b'] else 'keep_z_weak')
    border_b = abs(d1w - tb['d1']) <= RULES['specs']['b']['border']['d1'] or (d1w >= tb['d1'] and abs(rbw - tb['r_b']) <= RULES['specs']['b']['border']['r_b'])
    # 落ちた分子の損の向き (MH か非 MH か) と p の分布
    dropped = reach & ~inp2
    p_iso = np.where(X.R_iso_n.values > 0, (iso - 1) / np.maximum(X.R_iso_n.values, 1), np.nan)
    b['dropped'] = dict(n=int(dropped.sum()), n_MH=int((dropped & (lay == 'MH')).sum()),
                        w_share_MH=float(WNP['MH'] * lm_b['MH'][0][0] / max(d1w, 1e-12)) if 'MH' in lm_b else None,
                        p_quantiles_by_layer={a: (np.nanpercentile(p_iso[dropped & (lay == a)], [10, 25, 50, 75, 90]).round(4).tolist()
                                                  if (dropped & (lay == a)).sum() else None) for a in LAYS},
                        iso_le1000_by_layer={a: int((dropped & (lay == a) & (iso <= 1000)).sum()) for a in LAYS},
                        iso_sub=int((dropped & X.R_iso_sub.fillna(False).astype(bool).values).sum()))
    b['output'] = out_b; b['border'] = bool(border_b)
    res['spec_b'] = b
    log('(b)', out_b, 'd1_w', round(d1w, 4), 'r_b', round(rbw, 4), 'border', border_b)

    # (a) 条件付きの recall
    def curve(rank):
        return np.stack([(np.isfinite(rank) & (rank <= K)).astype(float) for K in GRID], 1)
    Ycr = curve(fz)
    lm_a = WB.layer_means(Ycr, lay, inp2)
    a_out = {}
    for wn, w in (('w_np', WNP), ('w_E180', wE), ('w_np_raw', WNP_RAW)):
        r_, bt = spec_report(lm_a, w, 'a')
        ck80 = k_at(np.array(r_['point']), 0.80); ck50 = k_at(np.array(r_['point']), 0.50)
        ck80_b = [k_at(bt[i], 0.80) for i in range(len(bt))]
        ck80_b = np.array([x if x is not None else 10 ** 6 for x in ck80_b])
        a_out[wn] = dict(cr=r_, CK80=ck80, CK50=ck50, CK80_ci=np.percentile(ck80_b, [2.5, 97.5]).tolist(), knee=knee(np.array(r_['point']), 0.02),
                         CK80_by_layer={a: k_at(lm_a[a][0], 0.80) for a in lm_a})
    # 絶対の recall
    Yab = Ycr * inp2[:, None]
    lm_abs = WB.layer_means(Yab, lay, reach)
    pt_abs, bt_abs = weighted(lm_abs, WNP)
    a_out['abs_recall_w_np'] = dict(point=pt_abs.tolist(), by_layer={a: lm_abs[a][0].tolist() for a in lm_abs})
    # v5 の recall@25 (正確、参考): 窓に届く分子のうち v5 の 25 本
    a_out['v5_recall25_by_layer'] = {a: float(X.in25[reach & (lay == a)].mean()) for a in LAYS if (reach & (lay == a)).any()}
    a_out['v5_recall25_cond_by_layer'] = {a: float(X.in25[inp2 & (lay == a)].mean()) for a in LAYS if (inp2 & (lay == a)).any()}
    # 感度
    nsk = np.maximum(X.R_n_skel.fillna(1).values.astype(float), 1)
    for nm, rk in (('n_skel', np.ceil(fz / nsk)), ('index086', np.ceil(fz * 0.86))):
        lm_s = WB.layer_means(curve(rk), lay, inp2)
        pt_s, _ = weighted(lm_s, WNP)
        a_out[f'sens_{nm}'] = dict(cr=pt_s.tolist(), CK80=k_at(pt_s, 0.80), knee=knee(pt_s, 0.02), CK80_by_layer={a: k_at(lm_s[a][0], 0.80) for a in lm_s})
    crw = np.array(a_out['w_np']['cr']['point'])
    assert np.all(np.diff(crw) >= -1e-12) and np.all(np.diff(pt_abs) >= -1e-12), '単調でない'
    assert pt_abs[-1] <= 1 - d1w + 1e-9, (pt_abs[-1], d1w)
    if crw[0] >= 0.80:
        K_out, a_rule = 25, 'K=25'
    elif crw[-1] >= 0.80:
        K_out, a_rule = a_out['w_np']['CK80'], 'K=CK80_w'
    else:
        K_out, a_rule = a_out['w_np']['knee'], 'knee (80% に届かない)'
    gi = GRID.index(K_out)
    ci80 = a_out['w_np']['CK80_ci']
    span = (GRID.index(int(ci80[1])) - GRID.index(int(ci80[0]))) if (ci80[0] in GRID and ci80[1] in GRID) else 99
    # 考察レビュー B1: K=25 の枝も CK80_w の点で境を読む (段 0′ は K=CK80_w の枝で出力に影響なし)
    border_a = a_rule in ('K=25', 'K=CK80_w') and (crw[gi] < 0.85 or (gi > 0 and crw[gi - 1] >= 0.75) or span >= 2)
    a_out.update(output_K=K_out, rule=a_rule, border=bool(border_a), ci_span_steps=span)
    res['spec_a'] = a_out
    log('(a)', a_rule, K_out, 'cr_w', np.round(crw, 3).tolist(), 'border', border_a)

    # (c) 式の神託の天井
    Yiso = curve(iso)
    lm_i = WB.layer_means(Yiso, lay, inp2)
    pti, bti = weighted(lm_i, WNP); ptf, btf = weighted(lm_a, WNP)
    dlt = pti - ptf; dlo, dhi = ci(bti - btf)
    c = dict(delta_form={str(K): dict(point=float(dlt[GRID.index(K)]), lo=float(dlo[GRID.index(K)]), hi=float(dhi[GRID.index(K)])) for K in GRID},
             delta_by_layer={a: (lm_i[a][0] - lm_a[a][0]).round(4).tolist() for a in lm_i},
             n_negative=int((inp2 & np.isfinite(iso) & (iso > fz)).sum()))
    dK = dlt[GRID.index(K_out)]
    tc_ = RULES['specs']['c']['thr']
    c['output'] = 'not_needed' if dK < tc_['delta_form'] else 'candidate'
    c['border'] = bool(abs(dK - tc_['delta_form']) <= RULES['specs']['c']['border'])
    # ρ・ρ0・κ
    tform = X.R_truth_formula.values
    tgt = reach & ~X.in25.values & np.array([f is not None for f in X.f_top])
    rho_ok = np.array([ft == tf for ft, tf in zip(X.f_top, tform)])
    rho0 = np.where(X.R_n_window.values > 0, X.R_n_iso.values / np.maximum(X.R_n_window.values, 1), np.nan)
    kap = {}
    for a in LAYS + ['all']:
        mk = tgt & ((lay == a) if a != 'all' else True)
        if mk.sum() == 0:
            continue
        r0, r1 = float(np.nanmean(rho0[mk])), float(rho_ok[mk].mean())
        kap[a] = dict(n=int(mk.sum()), rho=r1, rho0=r0, kappa=(r1 - r0) / (1 - r0))
    kw = sum(WNP[a] * kap[a]['kappa'] for a in LAYS if a in kap) / sum(WNP[a] for a in LAYS if a in kap)
    c['kappa'] = kap; c['kappa_w_np'] = kw
    c['rho0_bins'] = {}
    for lo_, hi_ in ((0, 0.1), (0.1, 0.5), (0.5, 1.01)):
        mk = tgt & (rho0 >= lo_) & (rho0 < hi_)
        if mk.sum():
            r0, r1 = float(np.nanmean(rho0[mk])), float(rho_ok[mk].mean())
            c['rho0_bins'][f'{lo_}-{hi_}'] = dict(n=int(mk.sum()), rho=r1, rho0=r0, kappa=(r1 - r0) / (1 - r0))
    res['spec_c'] = c
    log('(c)', c['output'], 'Δ_form@K', round(float(dK), 4), 'κ_w', round(kw, 3))

    # ---------------------------------------------------------- 式の位置 (初出の順)
    F25 = [f for f, c_ in zip(forms25, c2b) if c_]
    pos_form, none_form = [], 0
    for fs, tf, rc, i25 in zip(F25, tform, reach, X.in25.values):
        if not rc or i25 or not fs:
            continue
        seen = []
        for f in fs:
            if f not in seen:
                seen.append(f)
        if tf in seen:
            pos_form.append(seen.index(tf) + 1)
        else:
            none_form += 1
    res['spec_c']['truth_formula_pos_in25'] = dict(n=len(pos_form) + none_form, dist=dict(Counter(pos_form).most_common(10)), none=none_form,
                                                   none_frac=none_form / max(1, len(pos_form) + none_form))

    # ---------------------------------------------------------- (d) engine 1 の K の下限
    E = RW[(RW.arm == 'base') & RW.lane.isin(['mb32', 'jnp_c1', 'mm2a_0', 'mm2a_1', 'mm2a_2'])].copy()
    E['panel'] = E.lane.map(SP.LAYER)
    E['rr'] = rr(E.r_post)
    Mx = PM.load_mol()[['lane', 'molecule_id', 'cl']]
    Mx['molecule_id'] = Mx.molecule_id.astype(str)
    E = E.merge(Mx, on=['lane', 'molecule_id'], how='left')
    assert E.cl.notna().all()
    dd = {}
    for p in ['mb32', 'jnp_c1', 'mm2a', 'all']:
        Z = E if p == 'all' else E[E.panel == p]
        n = len(Z); out = {}
        for k in RULES['specs']['d']['grid']:
            mk = (Z.r_e1 > k) & (Z.r_e1 <= 60)
            loss = Z.rr[mk].sum() / n
            boot = PM.Boot(Z.cl.values, seed=SEED).mean(np.where(mk, Z.rr, 0.0))
            out[str(k)] = dict(loss=float(loss), frac=float(mk.mean()), n_mol=int(mk.sum()), loss_hi=float(np.percentile(boot, 97.5)),
                               n_rr_pos=int((mk & (Z.rr > 0)).sum()))
        dd[p] = dict(n=n, by_k=out, r_e1_hist=np.histogram(Z.r_e1[Z.r_e1 > 0], bins=[0, 5, 10, 15, 20, 25, 30, 40, 50, 60])[0].tolist(),
                     n_e1_miss=int((Z.r_e1 == 0).sum()), mean_rr_e1=float(rr(Z.r_e1).mean()), mean_rr_post=float(Z.rr.mean()))
    td = RULES['specs']['d']['thr']

    def lower(panels, key='loss'):
        for k in RULES['specs']['d']['grid']:
            if all(dd[p]['by_k'][str(k)][key] <= td['loss'] and dd[p]['by_k'][str(k)]['frac'] <= td['frac'] for p in panels):
                return k
        return None
    dd['lower_3panel'] = lower(['mb32', 'jnp_c1', 'mm2a'])
    dd['lower_excl_mb32'] = lower(['jnp_c1', 'mm2a'])
    dd['lower_all'] = lower(['all'])
    dd['lower_all_cihi'] = lower(['all'], 'loss_hi')
    # 決めた panel と 1 分子の旗
    k0 = dd['lower_3panel']
    if k0 is not None:
        gi = RULES['specs']['d']['grid'].index(k0)
        prev = RULES['specs']['d']['grid'][gi - 1] if gi > 0 else None
        if prev is not None:
            dd['binding'] = {p: dict(loss=dd[p]['by_k'][str(prev)]['loss'], frac=dd[p]['by_k'][str(prev)]['frac'], n_mol=dd[p]['by_k'][str(prev)]['n_mol'])
                             for p in ['mb32', 'jnp_c1', 'mm2a']}
    # health 5: p114-map の level
    mp = json.load(open(os.path.join(ROOT, 'experiments/evidence/p114-map/map.json')))
    h5 = {}
    for cell, p in (('C1', 'mm2a'), ('C2a', 'mb32'), ('jnp_c1', 'jnp_c1')):
        lv = mp['chain'][cell]['level']
        h5[p] = dict(e1=(round(dd[p]['mean_rr_e1'], 6), round(lv['e1'], 6)), post=(round(dd[p]['mean_rr_post'], 6), round(lv['post'], 6)))
        assert abs(dd[p]['mean_rr_e1'] - lv['e1']) < 1e-9 and abs(dd[p]['mean_rr_post'] - lv['post']) < 1e-9, (p, h5[p])
    res['health']['5_e1_levels'] = h5
    res['spec_d'] = dd
    log('(d)', 'lower', dd['lower_3panel'], 'excl_mb32', dd['lower_excl_mb32'], 'all', dd['lower_all'], 'ci_hi', dd['lower_all_cihi'])

    # ---------------------------------------------------------- (e) 段の損 (記述)
    rrp = rr(X.r_post.values)
    stage = np.where(~X.pass_win.values, 'window', np.where(~X.pass_pre.values, 'prefilter',
                     np.where(~(X.in25.values | (X.r_post.values > 0)), 'pc25', np.where(X.r_post.values == 0, 'frame', np.where(X.r_post.values > 1, 'top1', 'hit')))))
    X['stage'] = stage
    e = {}
    order = ['window', 'prefilter', 'pc25', 'frame', 'top1']
    passed = {'window': X.pass_win.values, 'prefilter': X.pass_pre.values, 'pc25': X.in25.values | (X.r_post.values > 0), 'frame': X.r_post.values > 0}
    border = {'window': X.pass_win.values, 'prefilter': X.pass_pre.values & (fz > 4000) & (fz <= 5000),
              'pc25': (X.pos25.values >= 16), 'frame': (X.pos25.values >= 6) & (X.r_post.values > 0)}
    for a in LAYS + ['all']:
        mk = (lay == a) if a != 'all' else np.ones(len(X), bool)
        na = int(mk.sum()); row = dict(n=na, counts=dict(Counter(stage[mk])))
        for s_ in order[:-1]:
            fell = (stage == s_) & mk
            up = rrp[passed[s_] & mk].mean() if (passed[s_] & mk).any() else np.nan
            lo_ = rrp[border[s_] & mk].mean() if (border[s_] & mk).any() else np.nan
            row[s_] = dict(n_fell=int(fell.sum()), L_up=float(fell.sum() / na * up), L_lo=float(fell.sum() / na * lo_) if np.isfinite(lo_) else None,
                           rr_up=float(up), rr_lo=float(lo_) if np.isfinite(lo_) else None, n_border=int((border[s_] & mk).sum()))
        inpost = (X.r_post.values > 0) & mk
        row['top1'] = dict(n_fell=int(((X.r_post.values > 1) & mk).sum()), L=float((1 - rrp[inpost]).sum() / na))
        row['mean_rr_post'] = float(rrp[mk].mean())
        e[a] = row
    nz = lambda v: 0.0 if (v is None or not np.isfinite(v)) else v  # noqa: E731  (通った分子が 0 の層は RR̄ を 0 に)
    e['w_np'] = {s_: dict(L_up=sum(WNP[a] * nz(e[a][s_]['L_up']) for a in LAYS),
                          L_lo=sum(WNP[a] * (e[a][s_]['L_lo'] or 0) for a in LAYS)) for s_ in order[:-1]}
    e['w_np']['top1'] = dict(L=sum(WNP[a] * e[a]['top1']['L'] for a in LAYS))
    res['describe_e'] = e

    # ---------------------------------------------------------- 副の記述
    side = {}
    # PROP-017 の定義: 25 本で正解より上に同じ式が 1 つでも (25 本に居ない分子は 25 本全部)
    f017 = []
    for fs, tf, i25, p25, rc in zip(F25, tform, X.in25.values, X.pos25.values, reach):
        if not rc or (i25 and p25 == 1) or not fs:
            continue
        above = fs[:p25 - 1] if i25 else fs
        f017.append(tf in above)
    side['p017_share'] = dict(n=len(f017), share=float(np.mean(f017)) if f017 else None)
    side['n_formulas_quantiles'] = {a: np.nanpercentile(X.R_n_formulas[(lay == a) & reach].astype(float), [10, 25, 50, 75, 90]).tolist()
                                    for a in LAYS if ((lay == a) & reach).any()}
    pop = X['pop'].values.astype(float)
    top10 = np.nanpercentile(pop[np.isfinite(pop)], 90) if np.isfinite(pop).any() else np.inf
    pb = np.where(~np.isfinite(pop), 'NA', np.where(pop <= 0, '0', np.where(pop >= top10, 'top10', '>0')))
    side['pop_recall25'] = {k: dict(n=int(((pb == k) & reach).sum()), recall25=float(X.in25[(pb == k) & reach].mean()) if ((pb == k) & reach).any() else None)
                            for k in ('0', '>0', 'top10', 'NA')}
    side['pop_top10_cut'] = float(top10)
    # PROP-044 の照らし
    mh = (lay == 'MH') & inp2
    top5 = [set(fs[:5]) for fs in F25]
    g2 = [bool(m_ and 26 <= r_ <= 100 and tf in t5) for m_, r_, tf, t5 in zip(mh, fz, tform, top5)]
    side['p044_g2'] = dict(n=int(sum(g2)), n_fz26_100=int((mh & (fz >= 26) & (fz <= 100)).sum()), ref_p044=17,
                           e180_400_only=int(sum(g for g, p in zip(g2, X.panel) if p == 'e180_400')))
    # 版の差: E180 400 の r2pc_p1 と R の fz_rank
    sub = X[X.panel == 'e180_400']
    x2, meta2 = read_R(os.path.join(PR, 'p103/s2/r2pc_p1/e180_400.json'), dict(zip(sub.molecule_id, sub.tk)))
    side['r2pc_p1_meta'] = dict(pcdir=meta2.get('pcdir'), pool=meta2.get('pool'))
    f1 = sub.set_index('molecule_id').R_fz_rank; f2 = pd.Series({m: v['R_fz_rank'] for m, v in x2.items()})
    j = pd.concat([f1, f2], axis=1, keys=['R', 'p1']).dropna()
    from scipy.stats import spearmanr
    i1 = sub.set_index('molecule_id').R_in_pass2.fillna(False).astype(bool); i2 = pd.Series({m: v['R_in_pass2'] for m, v in x2.items()})
    jj = pd.concat([i1, i2], axis=1, keys=['R', 'p1']).dropna()
    side['depth_version'] = dict(n=int(len(j)), ratio_median=float((j.p1 / j.R).median()) if len(j) else None,
                                 spearman=float(spearmanr(j.R, j.p1).correlation) if len(j) > 2 else None,
                                 in_pass2_agree=float((jj.R == jj.p1).mean()) if len(jj) else None, n_pass2=int(len(jj)))
    # NP の比較 (主: 25 本の正解より上 / 25 本全部)
    import rdkit
    p_np = os.path.join(os.path.dirname(rdkit.__file__), 'Contrib', 'NP_Score'); sys.path.insert(0, p_np)
    import npscorer
    NPM = npscorer.readNPModel(os.path.join(p_np, 'publicnp.model.gz'))
    _npc = {}

    def nps(s):
        if s not in _npc:
            m = Chem.MolFromSmiles(s) if s else None
            _npc[s] = float(npscorer.scoreMol(m, NPM)) if m is not None else np.nan
        return _npc[s]
    lowfrac, tnp = [], []
    for l_, m_, smi, i25, p25, rc in zip(X.lane, X.molecule_id, X.smiles, X.in25.values, X.pos25.values, reach):
        if not rc or (i25 and p25 == 1):
            continue
        cand = (pcl_all.get((l_, m_)) or {}).get('pc') or []
        above = cand[:p25 - 1] if i25 else cand
        if not above:
            continue
        t = nps(smi); tnp.append(t)
        lowfrac.append(float(np.mean([nps(s) < t for s in above])))
    side['np_main'] = dict(n=len(lowfrac), mean_frac_above_lower_np=float(np.mean(lowfrac)) if lowfrac else None,
                           truth_np_quantiles=np.nanpercentile(tnp, [10, 50, 90]).tolist() if tnp else None)
    res['describe_side'] = side
    log('side', json.dumps({k: side[k] for k in ('p017_share', 'p044_g2', 'depth_version', 'np_main')}, ensure_ascii=False))

    # ---------------------------------------------------------- 参照 C2b-NP
    res['reference'] = reference(X, lay, inp2, fz, res['spec_a']['w_np']['CK80_by_layer'].get('MH'), nps)

    # ---------------------------------------------------------- 発動条件
    trig = {}
    va = res['version']['in25_agree_v5_R_C2b']
    trig['i'] = bool(min(va.values()) < 0.90 or (side['depth_version']['ratio_median'] is not None and abs(side['depth_version']['ratio_median'] - 1) > 0.3))
    trig['ii'] = bool(res['spec_b']['border'] or res['spec_a']['border'] or res['spec_c']['border'])
    trig['iii'] = res['spec_b']['output'] == 'switch'
    trig['iv'] = bool(K_out != 25 and K_out <= 1000)
    trig['v'] = bool(K_out > 1000 or (a_out['w_np']['CK80'] or 10 ** 6) > 1000)
    trig['vi'] = res['spec_c']['output'] == 'candidate'
    res['stage1_triggers'] = trig
    res['stage1'] = any(trig.values())
    log('triggers', trig)
    keep = ['panel', 'lane', 'molecule_id', 'layer', 'lay', 'cl', 'reach', 'R_in_pass2', 'R_in5000', 'R_fz_rank', 'R_iso_rank', 'R_iso_n', 'R_n_iso',
            'R_n_window', 'R_n_skel', 'R_n_formulas', 'in25', 'pos25', 'r_post', 'r_e1', 'state', 'pop', 'sibR', 'tc_train']
    main[keep].to_parquet(os.path.join(OUTP, 's0_per_mol.parquet'))
    X[['lane', 'molecule_id', 'stage']].to_parquet(os.path.join(OUTP, 's0_stage.parquet'))
    json.dump(res, open(os.path.join(EV, 's0.json'), 'w'), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, 'item') else (None if o is None else str(o)))
    log('done', os.path.join(EV, 's0.json'))


def reference(X, lay, inp2, fz, ck80_mh, nps):
    """J-e180 (timsTOF・MH・兄弟なし) vs 主の E180 の MH。J-alt・H は記述 (層ごとの d1・cr@25)"""
    out = {}
    pv = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['normalized_smiles', 'metric_key'])
    rp = pd.read_parquet(os.path.join(PR, 'p096/r0_per_mol.parquet'))
    tr_all = {}
    for p in ('j_e180', 'j_alt', 'h'):
        tt = pd.read_parquet(os.path.join(PR, 'p096/panels', p, 'truth.parquet'))
        tr_all[p] = dict(zip(tt.molecule_id.astype(str), tt.smiles))
    excl = set()
    for p in tr_all:
        excl |= {metric.metric_key(s) for s in tr_all[p].values()}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    gtr = g[g.metric_key.notna() & ~g.metric_key.isin(excl)]
    fps = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in gtr.normalized_smiles) if m is not None]
    log('参照の train FP', len(fps))
    for p in ('j_e180', 'j_alt', 'h'):
        T = {m: metric.metric_key(s) for m, s in tr_all[p].items()}
        Rr, _ = read_R(os.path.join(PR, 'p096/r0', f'{p}.json'), T)
        te = pd.read_parquet(os.path.join(PR, 'p096/panels', p, 'test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode', 'instrument_type'])
        te['molecule_id'] = te.molecule_id.astype(str)
        gg = te.groupby('molecule_id')
        lay_r = gg.apply(lambda d: layer_of(d.adduct, d.ionization_mode)); tims = gg.instrument_type.apply(lambda s: set(s) == {'timsTOF'})
        reach = rp[rp.panel == p].set_index(rp[rp.panel == p].molecule_id.astype(str)).reach_window
        D = pd.DataFrame.from_dict(Rr, orient='index')
        D['lay'] = lay_r.reindex(D.index); D['tims'] = tims.reindex(D.index); D['reach'] = reach.reindex(D.index).fillna(False).astype(bool)
        D = D[D.reach]
        D['smiles'] = [tr_all[p][m] for m in D.index]
        if p == 'j_e180':
            tc = []
            for m_, s in zip(D.index, D.smiles):
                if D.loc[m_, 'lay'] != 'MH':
                    tc.append(np.nan); continue
                sims = np.asarray(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(Chem.MolFromSmiles(s)), fps))
                tc.append(float(sims.max()))
            D['tc'] = tc
        from p110_panel import clusters
        root, _ = clusters(list(D.index), D.smiles.tolist(), list(D.index))
        D['cl'] = [f'{p}_{r}' for r in root]
        D['in5000'] = D.R_in5000.astype(bool); D['inp2'] = D.R_in_pass2.astype(bool)
        desc = {}
        for a in LAYS:
            Z = D[D.lay == a]
            if not len(Z):
                continue
            Zp = Z[Z.inp2]
            desc[a] = dict(n_reach=int(len(Z)), d1=float(1 - Z.inp2.mean()), d1_5000=float(1 - Z.in5000.mean()),
                           cr25=float((Zp.R_fz_rank <= 25).mean()) if len(Zp) else None, n_tims=int(Z.tims.sum()),
                           cr_curve=[float((Zp.R_fz_rank <= K).mean()) for K in GRID] if len(Zp) else None,
                           CK80=k_at([float((Zp.R_fz_rank <= K).mean()) for K in GRID], 0.80) if len(Zp) else None, nshort=len(Z) < NMIN)
        lw = [a for a in desc if desc[a]['cr_curve'] is not None]
        ww = np.array([WNP[a] for a in lw]); ww = ww / ww.sum()
        cw = sum(w_ * np.array(desc[a]['cr_curve']) for w_, a in zip(ww, lw))
        desc['w_np_renorm'] = dict(layers=lw, cr_curve=cw.tolist(), CK80=k_at(cw, 0.80), knee=knee(cw, 0.02))
        out[p] = dict(by_layer=desc, n_reach=int(len(D)), n_window_frac=float(rp[rp.panel == p].reach_window.mean()))
        if p == 'j_e180':
            Jm = D[(D.lay == 'MH') & D.tims & (D.tc < 0.85)]
            out[p]['n_mh_tims_sibless'] = int(len(Jm)); out[p]['n_mh'] = int((D.lay == 'MH').sum())
            Jp_ = Jm[Jm.inp2]
            cc = [float((Jp_.R_fz_rank <= K).mean()) for K in GRID]
            out[p]['mh_aligned_cr_curve'] = cc; out[p]['mh_aligned_CK80'] = k_at(cc, 0.80)
            Em = X[(X.lay.values == 'MH') & X.reach.values & X.panel.isin(['e180_400', 'rest1172']).values]
            Em_tc = Em[Em.tc_train < 0.85]
            cmp = {}
            for nm, fj, fe in (
                ('d1_5000', lambda Z: (~Z.in5000).astype(float).values, lambda Z: (~Z.R_in5000.fillna(False).astype(bool)).astype(float).values),
                ('cr25', None, None), ('crCK80MH', None, None)):
                for Ename, EE in (('E180_MH', Em), ('E180_MH_tc085less', Em_tc)):
                    if nm == 'd1_5000':
                        a_, b_ = fj(Jm), fe(EE); ga, gb = Jm.cl.values, EE.cl.values
                    else:
                        K = 25 if nm == 'cr25' else (ck80_mh or 25)
                        Jp = Jm[Jm.inp2]; Ep = EE[EE.R_in_pass2.fillna(False).astype(bool)]
                        a_ = (Jp.R_fz_rank <= K).astype(float).values; b_ = (Ep.R_fz_rank <= K).astype(float).values
                        ga, gb = Jp.cl.values, Ep.cl.values
                    if len(a_) < NMIN or len(b_) < NMIN:
                        cmp[f'{nm}|{Ename}'] = dict(nJ=int(len(a_)), nE=int(len(b_)), verdict='n不足'); continue
                    import p114_map as PM
                    ba = PM.Boot(ga, seed=11).mean(a_); bb = PM.Boot(gb, seed=12).mean(b_)
                    dif = ba - bb; lo, hi = np.percentile(dif, [2.5, 97.5])
                    cmp[f'{nm}|{Ename}'] = dict(nJ=int(len(a_)), nE=int(len(b_)), J=float(a_.mean()), E=float(b_.mean()), d=float(a_.mean() - b_.mean()),
                                                lo=float(lo), hi=float(hi), verdict='同じ' if lo <= 0 <= hi else '違う')
            out[p]['compare'] = cmp
            # NP の比較 (揃えたマス、R の Q の 25 本)
            lf = []
            for s, pc_, pos in zip(Jm.smiles, Jm.R_pc, Jm.R_pos25):
                if pos == 1 or not pc_:
                    continue
                above = pc_[:pos - 1] if pos else pc_
                t = nps(s); lf.append(float(np.mean([nps(x) < t for x in above])))
            out[p]['np_aligned'] = dict(n=len(lf), mean_frac_above_lower_np=float(np.mean(lf)) if lf else None)
        log('参照', p, json.dumps(out[p].get('compare', out[p]['by_layer']), ensure_ascii=False)[:600])
    return out


if __name__ == '__main__':
    main()
