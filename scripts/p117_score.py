"""PROP-117 の集計 (.venv = rdkit 2026.3.3、lightgbm 4.7)。規則は experiments/evidence/p117-rule/rules.json (凍結、動かさない)。

入力: data/processed/p117/feat/<lane>.parquet (key ごとの特徴の表) と <lane>.jsonl (分子ごと) = scripts/p117_feat.py の出力、
      data/processed/p116/r0_per_mol.parquet (U・pos_e1・n_U・lay・cl、MM2-A・E180・MB32・jnp_c1)、p116/r0/*.jsonl (H1 の照合)。
段:
  --stage gate  : 健全性 H1・H2・H4・H5 と関門 g2〜g6、登録し直しの材料 → experiments/evidence/p117-g0/gate.json
  --stage train : 学習 (H′ 2 seed・τ の bootstrap 4 本・記述の腕) と判定 (D3・c1・c2・§3.4 の行) → experiments/evidence/p117-s1/score.json
実装の決め (rules.json の範囲で、結果を見る前にここに固定):
  - 順位は表の key (worker の score_key) で、同点は悲観 (正解を同点の後ろに置く並び)。表の cap の外の正解の骨格の PC の entry
    (rank_fz > 1000・正解・旗なし) は表から外す (cap の外の PC だけの key は表に無いので、残すと「cap の外 = 正解」を覚える。rules の arms.rank と同じ扱い)
  - 学習の行の重み = 問いの重み / 問いの行数、全体を平均 1 に定数倍 (LightGBM の min_sum_hessian が効かないように。比は rules のまま)
  - H′ の点 = 2 seed の予測確率の平均。τ の seed の項は seed ごとの D3 中心の差
  - g3 の「最良の AUC」= 帯で点の AUC が最大の特徴 (単独 4 + logistic) の 95% 上端
  - J-alt の C2a = 正解の key (score_key ∪ metric_key) が pool の COCONUT の部分 (src 2・3・4) に居る (panels.json の 878 と照合)
  - b (g6) は MH + neg の重みで (G と同じ尺度)。補正の行は b の MB32 と MM2-A の大きい方
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p117_score.py --stage gate [--tag smoke]
"""
import argparse, json, os, sys, time, zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
from casmi import metric  # noqa: E402
from srcload import load as _p132_load, guard as _p132_guard  # noqa: E402  (PROP-132 R1)
_J = _p132_load('judge')   # 判定の統計 (src/casmi/judge.py、_v117)

assert metric.rdkit_version_ok()
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
FEAT = os.path.join(PR, 'p117/feat')
RULES = json.load(open(os.path.join(ROOT, 'experiments/evidence/p117-rule/rules.json')))
WMN = {'MH': 0.878, 'neg': 0.122}
NB = 10000
KEY_CAP = 1000
JL = {'j_alt': 'J-alt', 'j_e180': 'J-e180', 'j_np': 'J-np', 'j_c1': 'J-c1'}
MM2A = ('mm2a_0', 'mm2a_1', 'mm2a_2')
E180 = ('e180_400', 'rest_0', 'rest_1', 'rest_2')
NONJ = MM2A + E180 + ('mb32', 'jnp_c1')
SEEDS = dict(j_e180=20261031, j_alt=20261032, mm2a=20261033, j_np=20261034, j_c1=20261035, e180=20261036, mb32=20261037, jnp_c1=20261038)
FC = dict(fC1=0.2, fC3=0.2, r=0.5)
W_GRID = [0.0, 0.002, 0.004, 0.008, 0.016, float('inf')]
TAG = ''
# PROP-134 (up1): p117_feat --up1 は J の除きを roles_v1 の excl_keys に置き換えた (up1_patch)。H3 の「J の key に f_train・f_lib なし」も
#   excl_keys で数える (split_v2 の J の key は up1 では upstream・dev/query として library に居てよい)。h_c1 の正解は readd で戻すので数えない
H3_UP1 = False
T0 = time.time()


def log(*a):
    print(f'[p117 score {time.time()-T0:.0f}s]', *a, flush=True)


def jdump(o, fn):
    def d(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (set, tuple)):
            return list(x)
        return str(x)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(o, open(fn, 'w'), indent=1, ensure_ascii=False, default=d)


# ---------------------------------------------------------------- 読み込み
def fpath(lane, ext):
    return os.path.join(FEAT, f'{lane}{"_" + TAG if TAG else ""}.{ext}')


def have(lane):
    return os.path.exists(fpath(lane, 'parquet')) and os.path.exists(fpath(lane, 'jsonl'))


def read_jsonl(fn):
    return pd.DataFrame([json.loads(x) for x in open(fn)])


def lay_from_test(te):
    import p115_s0 as S0
    te = te.copy(); te['molecule_id'] = te.molecule_id.astype(str)
    return {m: S0.layer_of(d.adduct, d.ionization_mode) for m, d in te.groupby('molecule_id')}


_LAY = {}


def lane_lay(lane):
    if lane in _LAY:
        return _LAY[lane]
    cols = ['molecule_id', 'adduct', 'ionization_mode']
    if lane == 'j_c1':
        te = pd.concat([pd.read_parquet(os.path.join(PR, f'p096/panels/{s}/test.parquet'), columns=cols) for s in ('j_np', 'j_e180')])
    elif lane in JL or lane in ('h', 'h_c1'):
        te = pd.read_parquet(os.path.join(PR, f'p096/panels/{"h" if lane.startswith("h") else lane}/test.parquet'), columns=cols)
    else:
        rp = R0PM()
        s = rp[rp.lane == lane]
        _LAY[lane] = dict(zip(s.molecule_id, s.lay)); return _LAY[lane]
    _LAY[lane] = lay_from_test(te)
    return _LAY[lane]


_RP = []


def R0PM():
    if not _RP:
        rp = pd.read_parquet(os.path.join(PR, 'p116/r0_per_mol.parquet'))
        rp['molecule_id'] = rp.molecule_id.astype(str)
        _RP.append(rp)
    return _RP[0]


LAYCODE = {'MH': 0, 'neg': 1}


def load_lane(lane):
    """表 T (特徴つき、分子ごとに連続) と分子の表 M"""
    T = pd.read_parquet(fpath(lane, 'parquet'))
    M = read_jsonl(fpath(lane, 'jsonl'))
    T['molecule_id'] = T.molecule_id.astype(str); M['molecule_id'] = M.molecule_id.astype(str)
    T['key'] = T.key.astype(str)
    n0 = len(T)
    unk = (T.rank_fz > KEY_CAP) & T.y & ~(T.f_pool | T.f_e2 | T.f_lib | T.f_train | T.f_coco)
    T = T[~unk.values].reset_index(drop=True)
    ly = lane_lay(lane)
    M['lay'] = [ly.get(m) for m in M.molecule_id]
    # 分子ごとに連続 (worker は分子ごとに concat)
    first = T.molecule_id.ne(T.molecule_id.shift()).cumsum()
    assert first.max() == T.molecule_id.nunique(), (lane, '表が分子ごとに連続でない')
    g = T.groupby('molecule_id', sort=False)
    T['rank_fz'] = np.minimum(T.rank_fz.values, KEY_CAP + 1).astype(np.int32)
    mu = g.fz.transform('mean'); sd = g.fz.transform(lambda x: x.std(ddof=0))
    T['fz_z'] = ((T.fz - mu) / (sd + 1e-9)).astype(np.float32)
    T['fz_gap'] = (T.fz - g.fz.transform('max')).astype(np.float32)
    pos = T.lib > 0
    lr = T.lib.where(pos).groupby(T.molecule_id, sort=False).rank(method='min', ascending=False)
    T['lib_rank'] = lr.fillna(KEY_CAP + 1).astype(np.int32)
    m1 = g.lib.transform('max'); is1 = T.lib == m1
    c1 = is1.groupby(T.molecule_id, sort=False).transform('sum')
    m2 = T.lib.where(~is1).groupby(T.molecule_id, sort=False).transform('max').fillna(0.0)
    other = np.where(is1 & (c1 == 1), m2, m1)
    T['lib_gap'] = (T.lib - other).astype(np.float32)
    p7 = T.lib >= 0.7
    r7 = T.lib.where(p7).groupby(T.molecule_id, sort=False).rank(method='min', ascending=False)
    T['s_R0'] = 1.0 / (60 + T.rank_fz) + np.where(p7, 1.0 / (60 + r7.fillna(1e9)), 0.0)
    T['f_pconly'] = T.from_pc & ~T.f_pool & ~T.f_e2 & ~T.f_lib
    mi = M.set_index('molecule_id')
    T['ctx_logwin'] = np.log1p(T.molecule_id.map(mi.n_pc_window).astype(float)).astype(np.float32)
    T['ctx_lay'] = T.molecule_id.map(lambda m: LAYCODE.get(ly.get(m), 2)).astype(np.int8)
    T['ctx_nq'] = T.molecule_id.map(mi.n_query_used).astype(np.int16)
    T['ctx_libmax'] = T.molecule_id.map(mi.lib_max).astype(np.float32)
    T['log_pop'] = T['pop']
    for c in ('f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly', 'f_pool', 'from_pc', 'y'):
        T[c] = T[c].astype(bool)
    log(f'{lane}: 分子 {len(M)}・表 {len(T)} 行 (cap の外の正解の骨格の entry {int(unk.sum())} 行を外す、元 {n0})')
    return T, M


def bounds(T):
    """分子ごとの [a, b) の行範囲"""
    mid = T.molecule_id.values
    br = np.r_[0, np.where(mid[1:] != mid[:-1])[0] + 1, len(mid)]
    return {mid[a]: (a, b) for a, b in zip(br[:-1], br[1:])}


# ---------------------------------------------------------------- 腕の在否
def in_set(s, y, pool, n, kind):
    """1 分子: 点 s で上位 n (異なる key) に正解が居るか。同点は悲観 (正解を後ろに)。kind = top / mix (上位 n−20 ∪ pool の上位 20、埋め)"""
    if not y.any() or n <= 0:
        return False
    o = np.lexsort((y, -s))
    if kind == 'top':
        return bool(y[o[:n]].any())
    k = max(0, n - 20)
    A = o[:k]
    po = o[pool[o]]
    Bp = po[:20]
    S = set(A.tolist()) | set(Bp.tolist())
    if len(S) < n:
        for i in o[k:]:
            if i not in S:
                S.add(int(i))
                if len(S) >= n:
                    break
    return bool(y[list(S)].any())


def arm_eval(T, B, mols, ns, score, kind='top'):
    sv = T[score].values if isinstance(score, str) else score
    yv = T.y.values; pv = T.f_pool.values
    out = np.zeros(len(mols), bool)
    for i, (m, n) in enumerate(zip(mols, ns)):
        if m not in B:
            continue
        a, b = B[m]
        out[i] = in_set(sv[a:b], yv[a:b], pv[a:b], int(n), kind)
    return out


def hitv(r, k):
    r = pd.to_numeric(pd.Series(list(r)), errors='coerce').values.astype(float)
    k = np.broadcast_to(np.asarray(k, float), r.shape)
    return np.isfinite(r) & (r <= k)


# ---------------------------------------------------------------- 分子の表 (panel ごと: 層・塊・対照・予算)
def per_mol(lane, M):
    from p110_panel import clusters
    P = M[['molecule_id', 'lay']].copy()
    if lane in JL:
        pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
        pn['molecule_id'] = pn.molecule_id.astype(str)
        p = pn[pn.panel == JL[lane]]
        tsm = {m: str(t).split(',') for m, t in zip(p.molecule_id, p.truth_smiles)}
        gid = dict(zip(p.molecule_id, p.group_id))
        mids = list(P.molecule_id)
        root, _ = clusters(mids, [tsm[m][0] for m in mids], [gid[m] for m in mids])
        P['cl'] = [f'{lane}_{c}' for c in root]
        npc = M.pc_keys.map(lambda x: len(x or [])).values
        P['n'] = npc + 29
        npk = pd.to_numeric(M.get('n_pool_keys', pd.Series([np.nan] * len(M))), errors='coerce').fillna(20).values
        P['n_sd'] = np.minimum(20, npk).astype(int) + npc
        P['pool20'] = hitv(M.get('r_R0_pool', pd.Series([None] * len(M))), 20)
        P['ctrl'] = (M.truth_pc_pos.values > 0) | P.pool20.values
        P['c1ref'] = P.pool20.values           # J-c1 の C1 の守りの参照 (U_J の pool の 20)
        P['truth_smiles'] = [tsm[m] for m in mids]
    else:
        rp = R0PM(); s = rp[rp.lane == lane].set_index('molecule_id')
        miss = set(P.molecule_id) - set(s.index)
        assert not miss, (lane, 'r0_per_mol に無い分子', list(miss)[:5])
        s = s.loc[P.molecule_id]
        P['lay'] = s.lay.values; P['cl'] = s.cl.values; P['panel_layer'] = s.panel_layer.values
        P['n'] = s.n_U.values.astype(int); P['n_sd'] = P.n.values
        P['ctrl'] = s.U.values.astype(bool); P['pos_e1'] = s.pos_e1.values
        P['c1ref'] = (s.pos_e1.values > 0) & (s.pos_e1.values <= 20)
    P['R0w'] = hitv(M.r_R0, P.n.values) if 'r_R0' in M else False
    return P.reset_index(drop=True)


# ---------------------------------------------------------------- bootstrap (塊、MH + neg)
class Boot(_J.BootV117):
    """塊の bootstrap (MH + neg)。G は呼んだ時点の WMN で。class path は p117_score.Boot のまま"""
    def __init__(self, cl, lay, seed, nb=NB):
        super().__init__(cl, lay, seed, nb)

    def G(self, v, mask=None):
        """分子ごとの値 v → (点, bootstrap の列)、層 MH・neg の平均を WMN で"""
        return self.G_wmn(v, mask, WMN)


summ = _J.summ_v117


d3 = _J.d3_v117


def d3_grid(g1, g2a, g2b, tau=None):
    out = {}
    for f1 in (0.1, 0.2, 0.3):
        for f3 in (0.1, 0.2, 0.3):
            for r in (0.2, 0.5, 0.8):
                out[f'fC1={f1},fC3={f3},r={r}'] = summ(*d3(g1, g2a, g2b, f1, f3, r), tau=tau)
    pts = [v['pt'] for v in out.values()]
    return dict(cells=out, min=min(pts), max=max(pts), n_pos=int(sum(p > 0 for p in pts)))


def c1_guard(P, arm_in, seed):
    """U の e1 ≤ 20 (J-c1 は U_J の pool の 20) に正解が居て腕の上位 n に居ない割合。上端は塊の bootstrap の 97.5%"""
    ref = P.c1ref.values.astype(bool)
    drop = ref & ~np.asarray(arm_in, bool)
    if not ref.any():
        return dict(n_ref=0)
    u, inv = np.unique(P.cl.values.astype(str), return_inverse=True)
    R = np.bincount(inv[ref], minlength=len(u)).astype(float); D = np.bincount(inv[drop], minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed); bs = np.empty(NB)
    for b in range(NB):
        c = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        bs[b] = (c @ D) / max(c @ R, 1)
    return dict(n_ref=int(ref.sum()), dropped=int(drop.sum()), frac=float(drop.sum() / ref.sum()), hi=float(np.percentile(bs, 97.5)))


# ---------------------------------------------------------------- 共通の読み込み (判定の panel)
def load_judge(lanes):
    D = {}
    for l in lanes:
        if not have(l):
            log(f'{l}: 無い (飛ばす)'); continue
        T, M = load_lane(l)
        P = per_mol(l, M)
        D[l] = dict(T=T, M=M, P=P, B=bounds(T))
    if all(l in D for l in MM2A):           # MM2-A は 1 つの panel に
        T = pd.concat([D[l]['T'] for l in MM2A], ignore_index=True)
        M = pd.concat([D[l]['M'] for l in MM2A], ignore_index=True)
        P = pd.concat([D[l]['P'] for l in MM2A], ignore_index=True)
        for l in MM2A:
            del D[l]
        D['mm2a'] = dict(T=T, M=M, P=P, B=bounds(T))
    if all(l in D for l in E180):
        T = pd.concat([D[l]['T'] for l in E180], ignore_index=True)
        M = pd.concat([D[l]['M'] for l in E180], ignore_index=True)
        P = pd.concat([D[l]['P'] for l in E180], ignore_index=True)
        keep = (P.panel_layer == 'C2b').values
        for l in E180:
            del D[l]
        D['e180'] = dict(T=T, M=M[keep].reset_index(drop=True), P=P[keep].reset_index(drop=True), B=bounds(T))
    for k, d in D.items():
        d['boot'] = Boot(d['P'].cl.values, d['P'].lay.values, SEEDS.get(k, 20261039))
    return D


def jalt_layers(d):
    """J-alt の層: C2a = 正解の key が pool の COCONUT の部分 (src 2・3・4)、C2b = 正解が候補に居る、C3 = 他"""
    pm = pd.read_parquet(os.path.join(PR, 'p112/runs/9c/e180_400/kroot/kaggle/input/casmi26-p103-assets/casmi26-v2-pool/pool_meta.parquet'),
                         columns=['key', 'src'])
    coco = set(pm.key[pm.src.isin([2, 3, 4])].astype(str))
    M, P = d['M'], d['P']
    lay = []
    for tks, ts, tic in zip(M.truth_keys, P.truth_smiles, M.truth_in_cand):
        ks = set(tks) | set(k for k in (metric.metric_key(s) for s in ts) if k)
        lay.append('C2a' if ks & coco else ('C2b' if tic else 'C3'))
    P['jlay'] = lay
    P['in_cand'] = M.truth_in_cand.values.astype(bool)
    return P


def armset(d, score, kind='top', depth='n'):
    P = d['P']
    return arm_eval(d['T'], d['B'], P.molecule_id.values, P[depth].values, score, kind)


def G_of(d, arm, ctrl=None, mask=None):
    c = d['P'].ctrl.values if ctrl is None else ctrl
    return d['boot'].G(np.asarray(arm, float) - np.asarray(c, float), mask)


# ---------------------------------------------------------------- 関門
def stage_gate(nw):
    ev = os.path.join(ROOT, 'experiments/evidence/p117-g0' + ('_' + TAG if TAG else ''))
    res = dict(rules='experiments/evidence/p117-rule/rules.json', tag=TAG)
    lanes = ['j_alt', 'j_e180', 'j_np', 'j_c1', 'mb32', 'jnp_c1'] + list(MM2A) + list(E180)
    D = load_judge(lanes)
    res['n'] = {k: int(len(d['P'])) for k, d in D.items()}
    hl = {}
    # ---- H1: worker の r_R0・r_R0_pool が PROP-116 と一致
    r0d = os.path.join(PR, 'p116/r0')
    h1 = {}
    for l in ['j_e180', 'j_np', 'mb32', 'jnp_c1'] + list(MM2A) + list(E180):
        if not have(l):
            continue
        M = read_jsonl(fpath(l, 'jsonl')); M['molecule_id'] = M.molecule_id.astype(str)
        old = read_jsonl(os.path.join(r0d, f'{l}{"_mm2a" if l in MM2A else ""}.jsonl')); old['molecule_id'] = old.molecule_id.astype(str)
        m = M.merge(old[['molecule_id', 'r_R0']], on='molecule_id', suffixes=('', '_116'))
        same = (pd.to_numeric(m.r_R0, errors='coerce').fillna(-1) == pd.to_numeric(m.r_R0_116, errors='coerce').fillna(-1))
        o = dict(n=int(len(m)), n_116=int(len(old)), r_R0_same=int(same.sum()), ex=m[~same.values].molecule_id.head(5).tolist())
        fp_ = os.path.join(r0d, f'{l}_pool.jsonl')
        if os.path.exists(fp_):
            op = read_jsonl(fp_); op['molecule_id'] = op.molecule_id.astype(str)
            mp = M.merge(op[['molecule_id', 'r_R0_pool']], on='molecule_id', suffixes=('', '_116'))
            sp = (pd.to_numeric(mp.r_R0_pool, errors='coerce').fillna(-1) == pd.to_numeric(mp.r_R0_pool_116, errors='coerce').fillna(-1))
            o.update(pool_n=int(len(mp)), r_R0_pool_same=int(sp.sum()))
        h1[l] = o
    hl['H1'] = h1
    hl['H1_pass'] = bool(all(v['r_R0_same'] == v['n'] and v.get('pool_n', 0) == v.get('r_R0_pool_same', 0) for v in h1.values())) if h1 else None
    # H1b: 表から作り直した R0 の上位 n の在否 = worker の r_R0 の在否
    h1b = {}
    for k, d in D.items():
        rt = armset(d, 's_R0')
        w = d['P'].R0w.values.astype(bool)
        h1b[k] = dict(n=int(len(rt)), agree=int((rt == w).sum()), table_only=int((rt & ~w).sum()), worker_only=int((~rt & w).sum()))
        d['P']['R0'] = rt
    hl['H1b_table_R0'] = h1b
    # ---- H2: J-c1 の全群で正解に cos > 0 の参照
    if 'j_c1' in D:
        M = D['j_c1']['M']
        tl = pd.to_numeric(M.get('truth_lib'), errors='coerce').fillna(0).values
        hl['H2'] = dict(n=int(len(M)), truth_lib_pos=int((tl > 0).sum()), missing=M.molecule_id[tl <= 0].tolist()[:30])
    # ---- 腕 (学習なし): R0・H-mix・H′-fixed(w)・U
    for k, d in D.items():
        T = d['T']
        d['P']['Hmix'] = armset(d, 's_R0', 'mix')
        if k in JL:
            d['P']['R0_sd'] = armset(d, 's_R0', 'top', 'n_sd'); d['P']['Hmix_sd'] = armset(d, 's_R0', 'mix', 'n_sd')
        for w in W_GRID:
            sc = T.s_R0.values + (1e3 if np.isinf(w) else w) * T.f_pool.values
            d['P'][f'Hf_{w}'] = armset(d, sc)
            if k in JL:
                d['P'][f'Hf_{w}_sd'] = armset(d, sc, 'top', 'n_sd')
    # ---- H4: PROP-116 の事後の試算 (J-np +0.004・MM2-A −0.014) を同じ式 (埋めなし) で
    h4 = {}
    if 'j_np' in D:
        d = D['j_np']; P = d['P']; M = d['M']
        hp = hitv(M.r_R0, P.n.values - 20) | P.pool20.values
        h4['J_np_posthoc'] = summ(*G_of(d, hp)); h4['J_np_fill'] = summ(*G_of(d, P.Hmix.values))
        h4['J_np_fill_minus_posthoc_mols'] = int((P.Hmix.values & ~hp).sum())
    if 'mm2a' in D:
        d = D['mm2a']; P = d['P']; M = d['M']
        hp = hitv(M.r_R0, P.n.values - 20) | hitv(M.r_R0_pool, 20)
        h4['MM2A_posthoc'] = summ(*G_of(d, hp)); h4['MM2A_fill'] = summ(*G_of(d, P.Hmix.values))
    hl['H4'] = h4
    # ---- H5: 参照の本数の分布、fz・lib の全ゼロ
    h5 = {}
    for k, d in D.items():
        T = d['T']
        assert (T.fz.abs() > 0).any(), (k, 'fz 全ゼロ')
        if k not in ('j_np', 'j_alt', 'j_e180'):
            assert (T.lib > 0).any(), (k, 'lib 全ゼロ')
        q = lambda x: [float(v) for v in np.percentile(x, [10, 25, 50, 75, 90])] if len(x) else None
        h5[k] = dict(truth_nref_raw=q(T.nref_raw[T.y & (T.nref_raw > 0)].values),
                     neg_ref_nref_raw=q(T.nref_raw[~T.y & (T.nref_raw > 0)].values))
    hl['H5_nref_raw_q10_25_50_75_90'] = h5
    res['health'] = hl
    # ---- g2: J-alt の層ごと
    if 'j_alt' in D:
        d = D['j_alt']; P = jalt_layers(d)
        g2 = dict(layer_n=P.jlay.value_counts().to_dict(),
                  C2a_in_cand=int(((P.jlay == 'C2a') & P.in_cand).sum()),
                  C2a_truth_in_pool_worker=int(pd.to_numeric(d['M'].get('truth_in_pool'), errors='coerce').fillna(0).astype(bool)[(P.jlay == 'C2a').values].sum()))
        rec = {}
        for ly in ('C2a', 'C2b', 'C3'):
            mk = (P.jlay == ly).values
            if not mk.any():
                continue
            rec[ly] = {a: float(P[a].values[mk].mean()) for a in ['ctrl', 'R0', 'Hmix', 'R0_sd', 'Hmix_sd'] + [f'Hf_{w}' for w in W_GRID] + [f'Hf_{w}_sd' for w in W_GRID]}
            rec[ly]['n'] = int(mk.sum())
        g2['recall_raw'] = rec
        mk = (P.jlay == 'C2a').values
        g2['G_C2a'] = {a: summ(*G_of(d, P[a].values, mask=mk)) for a in ['R0', 'Hmix'] + [f'Hf_{w}' for w in W_GRID]}
        g2['G_C2a_same_depth'] = {a: summ(*G_of(d, P[f'{a}_sd'].values, mask=mk)) for a in ['R0', 'Hmix'] + [f'Hf_{w}' for w in W_GRID]}
        g2['note'] = 'H-mix − U_J は共有しない部分 (R0 の上位 n−20 vs PC ≤ 50) の差で、C2a の強さの証拠にしない (B1)'
        res['g2'] = g2
    # ---- g3: lib の弱い一致の分離 (J-c1 ∪ J-np の lib の 1 位)
    if 'j_c1' in D and 'j_np' in D:
        res['g3'] = g3(D, nw)
    # ---- g5: H′-fixed の床 (半分で選び半分で読む)
    if all(k in D for k in ('mm2a', 'j_alt', 'j_e180')):
        res['g5'] = g5(D)
        wstar = res['g5']['w_star']
    else:
        wstar = 0.0
    # ---- g4: J-c1 の C1 の守り
    if 'j_c1' in D:
        P = D['j_c1']['P']; ref = P.ctrl.values.astype(bool)
        res['g4'] = dict(n=int(len(P)), U_J_hit=int(ref.sum()), w_star=wstar,
                         dropped={a: int((ref & ~P[a].values).sum()) for a in ('R0', 'Hmix', f'Hf_{wstar}')},
                         frac={a: float((ref & ~P[a].values).sum() / max(ref.sum(), 1)) for a in ('R0', 'Hmix', f'Hf_{wstar}')})
    # C1 の守り (記述): MM2-A・MB32・jnp_c1 の e1、J-c1 の pool の 20
    res['c1_guard_gate'] = {k: {a: c1_guard(D[k]['P'], D[k]['P'][a].values, 20261040) for a in ('R0', 'Hmix', f'Hf_{wstar}')}
                            for k in ('mm2a', 'mb32', 'jnp_c1', 'j_c1') if k in D}
    # ---- 腕の G (記述: 全 panel、n と同じ深さ)
    gg = {}
    for k, d in D.items():
        mk = (d['P'].jlay == 'C2a').values if k == 'j_alt' else None
        gg[k] = {a: summ(*G_of(d, d['P'][a].values, mask=mk)) for a in ['R0', 'Hmix', f'Hf_{wstar}']}
        if k in JL:
            gg[k].update({a + '_sd': summ(*G_of(d, d['P'][a + '_sd'].values, mask=mk)) for a in ['R0', 'Hmix', f'Hf_{wstar}']})
    res['G_arms'] = gg
    # D3 中心 (学習なしの腕、記述 = 登録し直しの材料)
    if all(k in D for k in ('mm2a', 'j_alt', 'j_e180')):
        mk = (D['j_alt']['P'].jlay == 'C2a').values
        dd = {}
        for a in ['R0', 'Hmix', f'Hf_{wstar}']:
            g1 = G_of(D['mm2a'], D['mm2a']['P'][a].values)
            for dep in ('', '_sd'):
                g2a = G_of(D['j_alt'], D['j_alt']['P'][a + dep].values, mask=mk)
                g2b = G_of(D['j_e180'], D['j_e180']['P'][a + dep].values)
                dd[a + (dep or '_nB')] = summ(*d3(g1, g2a, g2b))
        # H′-fixed − H-mix (paired、選択の s の代わり)
        g1 = G_of(D['mm2a'], D['mm2a']['P'][f'Hf_{wstar}'].values, D['mm2a']['P'].Hmix.values)
        g2a = G_of(D['j_alt'], D['j_alt']['P'][f'Hf_{wstar}'].values, D['j_alt']['P'].Hmix.values, mask=mk)
        g2b = G_of(D['j_e180'], D['j_e180']['P'][f'Hf_{wstar}'].values, D['j_e180']['P'].Hmix.values)
        dd['Hf_minus_Hmix'] = summ(*d3(g1, g2a, g2b))
        res['D3_gate'] = dd
    # ---- g6
    res['g6'] = g6(D)
    # ---- 登録し直しの材料 (§2.1 の最後)
    if 'D3_gate' in res:
        res['rereg'] = rereg(res)
    jdump(res, os.path.join(ev, 'gate.json'))
    for k, d in D.items():
        cols = [c for c in d['P'].columns if c not in ('truth_smiles',)]
        d['P'][cols].assign(panel=k).to_parquet(os.path.join(PR, f'p117/gate_per_mol_{k}{"_" + TAG if TAG else ""}.parquet'))
    log('gate', json.dumps({k: res.get(k) for k in ('n', 'D3_gate', 'rereg')}, ensure_ascii=False, default=str)[:3000])
    log('health', json.dumps(hl, ensure_ascii=False, default=str)[:3000])


def lib_top(T, M):
    """分子ごとの lib の 1 位の候補 (lib > 0 の最大の key)"""
    t = T[T.lib > 0]
    i = t.groupby('molecule_id', sort=False).lib.idxmax()
    X = T.loc[i.values, ['molecule_id', 'key', 'lib', 'lib_gap', 'nq03', 'rank_fz', 'y']].copy()
    X['neg_rank_fz'] = -X.rank_fz.astype(float)
    return X.reset_index(drop=True)


def g3(D, nw):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    X = pd.concat([lib_top(D['j_c1']['T'], D['j_c1']['M']).assign(src='j_c1'), lib_top(D['j_np']['T'], D['j_np']['M']).assign(src='j_np')], ignore_index=True)
    F = ['lib', 'lib_gap', 'nq03', 'neg_rank_fz']
    # logistic を H の lib の 1 位で当てる (判定の panel を見ない)
    Hs = []
    for l in ('h', 'h_c1'):
        if have(l):
            T, M = load_lane(l); Hs.append(lib_top(T, M))
    out = dict(n=int(len(X)), n_pos=int(X.y.sum()), n_band=int(((X.lib >= 0.3) & (X.lib <= 0.7)).sum()),
               n_band_pos=int((X.y & (X.lib >= 0.3) & (X.lib <= 0.7)).sum()))
    if Hs:
        H = pd.concat(Hs, ignore_index=True)
        mu, sd = H[F].mean(), H[F].std() + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(((H[F] - mu) / sd).values, H.y.values.astype(int))
        X['logit'] = lr.decision_function(((X[F] - mu) / sd).values)
        out['logit_coef'] = dict(zip(F, lr.coef_[0].tolist())); out['H_n'] = int(len(H)); out['H_pos'] = int(H.y.sum())
        F2 = F + ['logit']
    else:
        F2 = F
    mids = X.molecule_id.values; um, inv = np.unique(mids, return_inverse=True)
    rng = np.random.default_rng(20261041)
    BS = [rng.integers(0, len(um), len(um)) for _ in range(2000)]

    def auc_ci(sub):
        r = {}
        y = sub.y.values.astype(int)
        if y.min() == y.max():
            return {f: None for f in F2}
        iv = inv[sub.index.values]
        rows_of = [np.where(iv == j)[0] for j in range(len(um))]
        for f in F2:
            x = sub[f].values.astype(float)
            pt = roc_auc_score(y, x); bs = []
            for b in BS:
                ii = np.concatenate([rows_of[j] for j in b])
                if len(ii) == 0 or y[ii].min() == y[ii].max():
                    continue
                bs.append(roc_auc_score(y[ii], x[ii]))
            r[f] = dict(auc=float(pt), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
        return r
    band = X[(X.lib >= 0.3) & (X.lib <= 0.7)]
    out['band'] = auc_ci(band); out['all'] = auc_ci(X)
    bb = {f: v for f, v in out['band'].items() if v}
    best = max(bb, key=lambda f: bb[f]['auc']) if bb else None
    out['best_band'] = best
    out['best_band_hi'] = bb[best]['hi'] if best else None
    out['branch'] = bool(best is not None and bb[best]['hi'] < 0.60)
    out['branch_rule'] = RULES['features']['g3_branch']
    return out


def g5(D):
    mk = (D['j_alt']['P'].jlay == 'C2a').values
    half = {k: np.array([zlib.crc32(c.encode()) % 2 for c in D[k]['P'].cl.values.astype(str)]) for k in ('mm2a', 'j_alt', 'j_e180')}
    sel = {}
    for w in W_GRID:
        a = f'Hf_{w}'
        g1 = G_of(D['mm2a'], D['mm2a']['P'][a].values, mask=half['mm2a'] == 0)
        g2a = G_of(D['j_alt'], D['j_alt']['P'][a].values, mask=mk & (half['j_alt'] == 0))
        g2b = G_of(D['j_e180'], D['j_e180']['P'][a].values, mask=half['j_e180'] == 0)
        sel[str(w)] = float(d3(g1, g2a, g2b)[0])
    ws = max(W_GRID, key=lambda w: sel[str(w)])
    a = f'Hf_{ws}'
    rd = {}
    for nm, ctrl in (('vs_U', None), ('vs_Hmix', 'Hmix')):
        g1 = G_of(D['mm2a'], D['mm2a']['P'][a].values, None if ctrl is None else D['mm2a']['P'][ctrl].values, mask=half['mm2a'] == 1)
        g2a = G_of(D['j_alt'], D['j_alt']['P'][a].values, None if ctrl is None else D['j_alt']['P'][ctrl].values, mask=mk & (half['j_alt'] == 1))
        g2b = G_of(D['j_e180'], D['j_e180']['P'][a].values, None if ctrl is None else D['j_e180']['P'][ctrl].values, mask=half['j_e180'] == 1)
        rd[nm] = summ(*d3(g1, g2a, g2b))
    return dict(select_half_D3=sel, w_star=ws, read_half=rd, n_half={k: [int((h == 0).sum()), int((h == 1).sum())] for k, h in half.items()})


def g6(D):
    o = {}
    # b = 本物の e1 ≤ 20 − pool の R0 ≤ 20 (MB32・MM2-A)
    b = {}
    for k in ('mb32', 'mm2a'):
        if k not in D:
            continue
        d = D[k]; P = d['P']
        e1 = P.c1ref.values.astype(float); pr = hitv(d['M'].r_R0_pool, 20).astype(float)
        b[k] = dict(raw=float(e1.mean() - pr.mean()), mhneg=summ(*d['boot'].G(e1 - pr)))
    o['b'] = b
    o['b_used'] = max([v['mhneg']['pt'] for v in b.values()]) if b else None
    # panel ごとの正解の log 知名度 (表の pop、PC に居ない正解は NaN)
    pop = {}
    for k, d in D.items():
        T = d['T']; t = T[T.y].groupby('molecule_id').log_pop.max()
        v = t.dropna().values
        pop[k] = dict(n_truth_in_table=int(len(t)), n_pop=int(len(v)), q=[float(x) for x in np.percentile(v, [10, 25, 50, 75, 90])] if len(v) else None)
    o['truth_log_pop'] = pop
    # H の層ごとの問いの数・MM2-A と重なる H・train だけの正解の PC の索引 (from_pc)
    o['H'] = h_queries(D.get('mm2a'), report_only=True) if have('h') else None
    if 'j_alt' in D:
        M = D['j_alt']['M']; P = D['j_alt']['P']
        tf = M.truth_flags
        fpc = np.array([bool(x and x.get('from_pc')) for x in tf])
        o['j_alt_trainonly_from_pc'] = dict(n_trainonly=int((P.jlay != 'C2a').sum()), from_pc=int((fpc & (P.jlay != 'C2a').values).sum()))
    return o


# ---------------------------------------------------------------- 学習の問い (H)
def h_queries(mm2a=None, report_only=False):
    """H の学習の問い: 層・MM2-A との重なりの除外・兄弟の塊の割り"""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from p110_panel import clusters
    tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')); tr['molecule_id'] = tr.molecule_id.astype(str)
    smi = dict(zip(tr.molecule_id, tr.smiles))
    Q = []
    for l, cls in (('h', 2), ('h_c1', 1)):
        if not have(l):
            continue
        M = read_jsonl(fpath(l, 'jsonl')); M['molecule_id'] = M.molecule_id.astype(str)
        for r in M.itertuples():
            tf = r.truth_flags if isinstance(r.truth_flags, dict) else None
            lay = None
            if tf is not None:
                lay = 'C1' if cls == 1 else ('C2a' if tf.get('f_pool') else 'C2b')
            Q.append(dict(lane=l, molecule_id=r.molecule_id, cls=cls, layer=lay or 'none'))
    Q = pd.DataFrame(Q)
    mids = sorted(set(Q.molecule_id))
    # MM2-A の正解との重なり (metric key か ECFP4 Tc ≥ 0.85)
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    msmi = mem[mem.lane.isin(MM2A)].smiles.astype(str).tolist()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(s):
        m = Chem.MolFromSmiles(s)
        return gen.GetFingerprint(m) if m is not None else None
    mfp = [f for f in (fp(s) for s in msmi) if f is not None]
    mkeys = set(k for k in (metric.metric_key(s) for s in msmi) if k)
    over = set()
    for m in mids:
        f = fp(smi[m])
        k = metric.metric_key(smi[m])
        if (k and k in mkeys) or (f is not None and max(DataStructs.BulkTanimotoSimilarity(f, mfp)) >= 0.85):
            over.add(m)
    root, _ = clusters(mids, [smi[m] for m in mids], mids)
    comp = {}
    for m, r in zip(mids, root):
        comp.setdefault(r, []).append(m)
    cid = {m: min(comp[r]) for m, r in zip(mids, root)}
    Q['cid'] = Q.molecule_id.map(cid)
    Q['valid'] = Q.cid.map(lambda c: zlib.crc32(c.encode()) % 5 == 0)
    Q['mm2a_overlap'] = Q.molecule_id.isin(over)
    Q['use'] = (Q.layer != 'none') & ~Q.mm2a_overlap
    # 同じ構造の class 1・2 が同じ側
    chk = Q.groupby('molecule_id').valid.nunique()
    assert (chk == 1).all(), 'H3: 同じ構造の class 1・2 が早期停止の割りで別の側'
    rep = dict(n_queries=Q.groupby('lane').size().to_dict(), mm2a_overlap_structs=len(over),
               layer_all={f'{a}:{b}': int(v) for (a, b), v in Q.groupby(['lane', 'layer']).size().items()},
               used_train=Q[Q.use & ~Q.valid].layer.value_counts().to_dict(), used_valid=Q[Q.use & Q.valid].layer.value_counts().to_dict(),
               n_clusters=len(comp))
    if report_only:
        return rep
    return Q, rep


# ---------------------------------------------------------------- 登録し直し
def phi(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def rereg(res):
    dd = res['D3_gate']; tau = 0.003
    se_nb = max(dd['Hmix_nB']['se'], dd[f"Hf_{res['g5']['w_star']}_nB"]['se'])
    se_sd = max(dd['Hmix_sd']['se'], dd[f"Hf_{res['g5']['w_star']}_sd"]['se'])
    o = {}
    for nm, se in (('nB', se_nb), ('same_depth', se_sd)):
        s = float(np.sqrt(se ** 2 + tau ** 2))
        o[nm] = dict(se_gate=se, tau_assumed=tau, s=s, needed_pt=float(-0.02 + 1.96 * s),
                     p_false_close={str(D): float(phi((-0.02 - 1.96 * s - D) / s)) for D in (0.01, 0.0, -0.01, -0.02, -0.03)})
    sp = float(np.sqrt(dd['Hf_minus_Hmix']['se'] ** 2 + 2 * tau ** 2))
    o['Hprime_vs_Hmix'] = dict(s_paired=sp, p_switch_to_Hmix={str(D): float(phi((-1.96 * sp - D) / sp)) for D in (0.005, 0.0)},
                               p_keep_Hprime_wrongly={str(D): float(1 - phi((-1.96 * sp - D) / sp)) for D in (-0.005, -0.01)})
    o['b'] = res['g6'].get('b_used')
    return o


# ---------------------------------------------------------------- 本体
FEATS = RULES['features']['main_H_prime']
FMAIN = [f.split(' ')[0] for f in FEATS]
FLAGS = ['f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pconly']


def feats_for(arm, branch):
    f = list(FMAIN)
    if branch:   # g3 の分岐 (rules.features.g3_branch)
        f = [x for x in f if x not in ('lib_rank', 'lib_gap', 'nq03')]
        f = ['lib07' if x == 'lib' else x for x in f]
    if arm.startswith('H0'):
        f = [x for x in f if x not in FLAGS]
    if arm == 'Hpop':
        f = f + ['log_pop']
    return f


def mono(f):
    return [1 if x in ('fz', 'fz_z', 'fz_gap', 'lib', 'lib07') else (-1 if x == 'rank_fz' else 0) for x in f]


def build_train(Q, layer_w, mult=None):
    """学習と早期停止の表。mult = 塊 → 重複数 (τ の bootstrap)"""
    parts = []
    for l in ('h', 'h_c1'):
        T, M = load_lane(l)
        q = Q[(Q.lane == l) & Q.use]
        T = T[T.molecule_id.isin(set(q.molecule_id))].copy()
        qi = q.set_index('molecule_id')
        T['qid'] = l + ':' + T.molecule_id
        T['layer'] = T.molecule_id.map(qi.layer); T['valid'] = T.molecule_id.map(qi.valid).astype(bool); T['cid'] = T.molecule_id.map(qi.cid)
        parts.append(T)
    X = pd.concat(parts, ignore_index=True)
    X['lib07'] = np.where(X.lib >= 0.7, X.lib, 0.0).astype(np.float32)
    # H3: J の key が学習の表の f_train・f_lib に 0 件、class 2 の正解に f_train・f_lib なし、class 1 は両方
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'), columns=['panel', 'group_id'])
    jk = set(g[g.group_id.isin(set(pn[pn.panel.isin(['J-e180', 'J-alt', 'J-np', 'J-c1'])].group_id))].metric_key.dropna().astype(str))
    jflag = X.key.isin(jk) & (X.f_train | X.f_lib)
    h3_info = {}
    if H3_UP1:
        ek = set(pd.read_parquet(os.path.join(PR, 'splits/roles_v1/excl_keys.parquet')).key.astype(str))
        readd = X.y & X.qid.str.startswith('h_c1:')
        h3_info = dict(split_v2_J_key_rows_flag_info=int(jflag.sum()), excl_key_truth_readd_h_c1=int((X.key.isin(ek) & (X.f_train | X.f_lib) & readd).sum()))
        jflag = X.key.isin(ek) & (X.f_train | X.f_lib) & ~readd
    h3 = dict(J_key_rows_f_train_or_lib=int(jflag.sum()),
              c2_truth_flag=int((X.y & X.qid.str.startswith('h:') & (X.f_train | X.f_lib)).sum()),
              c1_truth_missing=int(X[X.qid.str.startswith('h_c1:') & X.y].groupby('qid').apply(lambda d: not (d.f_train.any() and d.f_lib.any())).sum()))
    assert h3['J_key_rows_f_train_or_lib'] == 0 and h3['c2_truth_flag'] == 0 and h3['c1_truth_missing'] == 0, ('H3', h3)
    h3.update(h3_info)
    # 問いの重み (層の和 = 層の重み、R7 は呼び出し側で layer_w に反映済み)
    m = np.ones(len(X)) if mult is None else X.cid.map(mult).fillna(0).values
    X['mult'] = m
    X = X[X.mult > 0].reset_index(drop=True)
    nrow = X.groupby('qid').qid.transform('size').values
    w = np.zeros(len(X))
    for side in (False, True):
        sk = (X.valid.values == side)
        for ly, wl in layer_w.items():
            mk = sk & (X.layer.values == ly)
            if not mk.any():
                continue
            qm = X[mk].groupby('qid').mult.first()
            w[mk] = wl * X.mult.values[mk] / qm.sum() / nrow[mk]
    X['w'] = w / w.mean()
    return X, h3


def layer_weights(n_train, base):
    """R7: 層の問いの数 < 150 ならその層の重みを半分にし、残りを他の層に比例で配る"""
    w = dict(base); low = [k for k in w if n_train.get(k, 0) < 150]
    if low:
        give = sum(w[k] / 2 for k in low)
        for k in low:
            w[k] = w[k] / 2
        hi = [k for k in w if k not in low]
        s = sum(base[k] for k in hi)
        for k in hi:
            w[k] = w[k] + give * base[k] / s
    return w, low


def fit(X, feats, seed, objective='binary'):
    import lightgbm as lgb
    L = RULES['train']['lgbm']
    prm = dict(objective=objective, num_leaves=L['num_leaves'], learning_rate=L['learning_rate'], min_data_in_leaf=L['min_data_in_leaf'],
               feature_fraction=L['feature_fraction'], bagging_fraction=L['bagging_fraction'], bagging_freq=L['bagging_freq'],
               deterministic=True, force_row_wise=True, seed=seed, num_threads=L['num_threads'], verbose=-1,
               monotone_constraints=mono(feats))
    tr = X[~X.valid]; va = X[X.valid]
    if objective == 'lambdarank':
        prm.update(lambdarank_truncation_level=100, metric='ndcg', eval_at=[100])
        gtr = tr.groupby('qid', sort=False).size().values; gva = va.groupby('qid', sort=False).size().values
        dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=tr.w, group=gtr)
        dva = lgb.Dataset(va[feats], va.y.astype(int), weight=va.w, group=gva, reference=dtr)
    else:
        prm['metric'] = 'binary_logloss'
        dtr = lgb.Dataset(tr[feats], tr.y.astype(int), weight=tr.w)
        dva = lgb.Dataset(va[feats], va.y.astype(int), weight=va.w, reference=dtr)
    bst = lgb.train(prm, dtr, num_boost_round=L['num_boost_round_max'], valid_sets=[dva],
                    callbacks=[lgb.early_stopping(L['early_stopping_rounds'], verbose=False)])
    return bst


def stage_train(nw):
    ev = os.path.join(ROOT, 'experiments/evidence/p117-s1' + ('_' + TAG if TAG else ''))
    gate = json.load(open(os.path.join(ROOT, 'experiments/evidence/p117-g0' + ('_' + TAG if TAG else ''), 'gate.json')))
    branch = bool(gate.get('g3', {}).get('branch', False))
    res = dict(rules='experiments/evidence/p117-rule/rules.json', g3_branch=branch, tag=TAG)
    Q, rep = h_queries()
    base = {'C1': 0.25, 'C2a': 0.375, 'C2b': 0.375}
    ntr = Q[Q.use & ~Q.valid].layer.value_counts().to_dict()
    lw, low = layer_weights(ntr, base)
    res['train_queries'] = rep; res['layer_w'] = lw; res['R7_low_layers'] = low
    X, h3 = build_train(Q, lw)
    res['H3'] = h3; res['train_rows'] = dict(train=int((~X.valid).sum()), valid=int(X.valid.sum()), pos=int(X.y.sum()))
    log('学習の表', res['train_rows'], 'layer_w', lw, 'low', low, 'H3', h3)
    lanes = ['j_alt', 'j_e180', 'j_np', 'j_c1', 'mb32', 'jnp_c1'] + list(MM2A) + list(E180)
    D = load_judge(lanes)
    for d in D.values():
        d['T']['lib07'] = np.where(d['T'].lib >= 0.7, d['T'].lib, 0.0).astype(np.float32)
    if TAG == 'smoke':                     # 実装の試しだけ: 足りない判定の panel を別の panel で代える
        for need, alt in (('mm2a', 'mm2a_0'), ('j_e180', 'j_np')):
            if need not in D and alt in D:
                D[need] = D[alt]
    jalt_layers(D['j_alt'])
    wstar = gate.get('g5', {}).get('w_star', 0.0)

    def score_arm(name, feats, seeds, objective='binary', Xtr=None, prefix=None):
        Xtr = X if Xtr is None else Xtr
        preds = {k: [] for k in D}
        info = []
        for sd in seeds:
            bst = fit(Xtr, feats, sd, objective)
            info.append(dict(seed=sd, best_iter=int(bst.best_iteration), imp=dict(zip(feats, bst.feature_importance('gain').round(1).tolist()))))
            for k, d in D.items():
                preds[k].append(bst.predict(d['T'][feats], num_iteration=bst.best_iteration))
        pre = prefix or name
        for k, d in D.items():
            for i, sd in enumerate(seeds):
                d['T'][f'{pre}_s{sd}'] = preds[k][i]
            d['T'][pre] = np.mean(preds[k], 0)
        log(name, info)
        return info
    # 学習なしの腕
    for k, d in D.items():
        d['P']['R0'] = armset(d, 's_R0'); d['P']['Hmix'] = armset(d, 's_R0', 'mix')
        sc = d['T'].s_R0.values + (1e3 if np.isinf(wstar) else wstar) * d['T'].f_pool.values
        d['P']['Hf'] = armset(d, sc)
        if k in JL:
            d['P']['Hmix_sd'] = armset(d, 's_R0', 'mix', 'n_sd'); d['P']['Hf_sd'] = armset(d, sc, 'top', 'n_sd')
            d['P']['R0_sd'] = armset(d, 's_R0', 'top', 'n_sd')
    # 主 H′ (2 seed)
    seeds = RULES['train']['lgbm']['seeds']
    res['fit'] = {'Hp': score_arm('Hp', feats_for('Hp', branch), seeds)}
    arms = ['Hp'] + [f'Hp_s{s}' for s in seeds]
    # 記述の腕
    desc = [('H0', feats_for('H0', branch), 'binary', None), ('Hpop', feats_for('Hpop', branch), 'binary', None),
            ('Hrank', feats_for('Hp', branch), 'lambdarank', None)]
    for nm, rr in (('Hr02', 0.2), ('Hr08', 0.8)):
        lw_r, _ = layer_weights(ntr, {'C1': 0.25, 'C2a': 0.75 * rr, 'C2b': 0.75 * (1 - rr)})
        Xr, _ = build_train(Q, lw_r)
        desc.append((nm, feats_for('Hp', branch), 'binary', Xr))
    for nm, f, obj, Xr in desc:
        res['fit'][nm] = score_arm(nm, f, seeds, obj, Xr)
        arms.append(nm)
    # τ の bootstrap (H の塊を引き直す、seed 7、bootstrap seed 1〜4)
    cids = sorted(set(Q[Q.use & ~Q.valid].cid))
    for bsd in (1, 2, 3, 4):
        rng = np.random.default_rng(bsd)
        pick = rng.integers(0, len(cids), len(cids))
        mult = pd.Series(np.bincount(pick, minlength=len(cids)), index=cids)
        mult = mult.reindex(sorted(set(Q.cid))).fillna(0)
        mult[sorted(set(Q[Q.use & Q.valid].cid))] = 1          # 早期停止の側は引き直さない
        Xb, _ = build_train(Q, lw, mult.to_dict())
        score_arm(f'Hb{bsd}', feats_for('Hp', branch), [7], 'binary', Xb, prefix=f'Hb{bsd}')
        arms.append(f'Hb{bsd}')
    # 在否
    for k, d in D.items():
        for a in arms:
            d['P'][a] = armset(d, a)
            if k in JL:
                d['P'][a + '_sd'] = armset(d, a, 'top', 'n_sd')
        d['P']['H0mix'] = armset(d, 'H0', 'mix')
        if k in JL:
            d['P']['H0mix_sd'] = armset(d, 'H0', 'mix', 'n_sd')
    arms += ['H0mix']
    mk = (D['j_alt']['P'].jlay == 'C2a').values

    def D3arm(a, ctrl=None, dep='', fc=FC):
        def cc(k):
            return None if ctrl is None else D[k]['P'][ctrl + (dep if k in JL else '')].values
        g1 = G_of(D['mm2a'], D['mm2a']['P'][a].values, cc('mm2a'))
        g2a = G_of(D['j_alt'], D['j_alt']['P'][a + dep].values, cc('j_alt'), mask=mk)
        g2b = G_of(D['j_e180'], D['j_e180']['P'][a + dep].values, cc('j_e180'))
        return g1, g2a, g2b
    # τ
    d7 = d3(*D3arm('Hp_s7'))[0]; d17 = d3(*D3arm('Hp_s17'))[0]
    bsv = [d3(*D3arm(f'Hb{b}'))[0] for b in (1, 2, 3, 4)]
    tau = max(abs(d7 - d17) / 2, float(np.std(bsv, ddof=1)) / np.sqrt(2), 0.003)
    res['tau'] = dict(tau=tau, D3_s7=d7, D3_s17=d17, D3_boot=bsv, seed_term=abs(d7 - d17) / 2, boot_term=float(np.std(bsv, ddof=1)) / np.sqrt(2))
    learned = set(arms) - {'R0', 'Hmix', 'Hf'}
    # D3 (H′ − U、同じ深さ、補正の行、r の角、27 マス、D3w)
    out = {}
    for a in ['Hp', 'Hmix', 'Hf', 'R0', 'H0', 'H0mix', 'Hpop', 'Hrank', 'Hr02', 'Hr08']:
        t = tau if a in learned else None
        g = D3arm(a); gs = D3arm(a, dep='_sd')
        o = dict(nB=summ(*d3(*g), tau=t), same_depth=summ(*d3(*gs), tau=t),
                 parts_nB={n_: summ(*x) for n_, x in zip(('G_C1', 'G_C2a', 'G_C2b'), g)},
                 parts_sd={n_: summ(*x) for n_, x in zip(('G_C1', 'G_C2a', 'G_C2b'), gs)},
                 r02=summ(*d3(*g, r=0.2), tau=t), r08=summ(*d3(*g, r=0.8), tau=t), grid=d3_grid(*g, tau=t))
        b_ = gate['g6'].get('b_used') or 0.0
        gc = (g[1][0] - b_, g[1][1] - b_)
        o['corr_row'] = summ(*d3(g[0], gc, g[2]), tau=t)
        out[a] = o
    res['D3'] = out
    # H′ − H-mix (paired)、角でも
    sel = {}
    for a, c in (('Hp', 'Hmix'), ('Hp', 'H0mix'), ('Hp', 'H0'), ('H0', 'Hmix')):
        g = D3arm(a, c); gs = D3arm(a, c, '_sd')
        t = float(np.sqrt(2) * tau)
        sel[f'{a}-{c}'] = dict(nB=summ(*d3(*g), tau=t), same_depth=summ(*d3(*gs), tau=t), r02=summ(*d3(*g, r=0.2), tau=t), r08=summ(*d3(*g, r=0.8), tau=t))
    res['paired'] = sel
    # D3w (層の換算率)
    res['D3w'] = d3w(D, out, D3arm, tau)
    # 条件 c1 (MM2-A の C1 の守り)・c2 (J-np)
    c1 = {}
    for k in [x for x in ('mm2a', 'mb32', 'jnp_c1', 'j_c1') if x in D]:
        c1[k] = {a: c1_guard(D[k]['P'], D[k]['P'][a].values, 20261042) for a in ('Hp', 'Hmix', 'Hf', 'R0', 'H0')}
    res['c1_guard'] = c1
    c2 = {a: summ(*G_of(D['j_np'], D['j_np']['P'][a].values), tau=tau if a in learned else None) for a in ('Hp', 'Hmix', 'Hf', 'R0', 'H0')}
    res['c2_jnp'] = c2
    # 記述の panel (G、n と同じ深さ)
    gdesc = {}
    for k, d in D.items():
        m_ = (d['P'].jlay == 'C2a').values if k == 'j_alt' else None
        gdesc[k] = {a: summ(*G_of(d, d['P'][a].values, mask=m_), tau=tau if a in learned else None) for a in ('Hp', 'Hmix', 'Hf', 'R0', 'H0', 'Hpop')}
        if k == 'j_alt':
            gdesc['j_alt_C2b'] = {a: summ(*G_of(d, d['P'][a].values, mask=(d['P'].jlay == 'C2b').values)) for a in ('Hp', 'Hmix', 'R0', 'H0')}
        if k in JL:
            gdesc[k + '_sd'] = {a: summ(*G_of(d, d['P'][a + '_sd'].values, mask=m_)) for a in ('Hp', 'Hmix', 'H0')}
        gdesc[k]['recall_raw'] = {a: float(d['P'][a].mean()) for a in ('ctrl', 'Hp', 'Hmix', 'Hf', 'R0', 'H0')}
    res['G_desc'] = gdesc
    # 正解の知名度の panel ごと (H′+pop の解釈用) は gate の g6
    res['line'] = line(res, tau)
    jdump(res, os.path.join(ev, 'score.json'))
    for k, d in D.items():
        cols = [c for c in d['P'].columns if c not in ('truth_smiles',)]
        d['P'][cols].assign(panel=k).to_parquet(os.path.join(PR, f'p117/s1_per_mol_{k}{"_" + TAG if TAG else ""}.parquet'))
    log('D3', json.dumps({a: (round(v['nB']['pt'], 4), round(v['nB'].get('hi_s', v['nB']['hi']), 4), round(v['same_depth']['pt'], 4)) for a, v in out.items()}))
    log('line', json.dumps(res['line'], ensure_ascii=False))


def d3w(D, out, D3arm, tau):
    """層の換算率 = v5 の e1 (tuple[0] の 60 本) の上位 25 の RR の、正解が 60 本に居る分子の平均"""
    import pickle
    if not _MKC:
        c = pd.read_parquet(os.path.join(PR, 'p116/mk_cache.parquet')); _MKC.update(zip(c.smiles, c.key))
    rates = {}
    for nm, lanes, filt in (('C1', MM2A, None), ('C2a', ('mb32',), None), ('C2b', E180, 'C2b')):
        rr = []
        rp = R0PM()
        for l in lanes:
            if TAG == 'smoke' and l not in ('mm2a_0', 'mb32'):
                continue
            base = pickle.load(open(os.path.join(PR, f'p114/base_v5/{l}.pkl'), 'rb'))
            s = rp[rp.lane == l]
            if filt:
                s = s[s.panel_layer == filt]
            for m, tk in zip(s.molecule_id, s.truth_mk):
                if m not in base:
                    continue
                lst = list(base[m][0][:60]); tks = set(tk)
                pos = next((i + 1 for i, x in enumerate(lst) if _mk(x) in tks), 0)
                if pos:
                    rr.append(1.0 / pos if pos <= 25 else 0.0)
        rates[nm] = dict(rate=float(np.mean(rr)) if rr else None, n=len(rr))
    o = dict(rates=rates)
    c = {k: v['rate'] for k, v in rates.items()}
    if TAG == 'smoke':
        c = {k: (v if v is not None else 1.0) for k, v in c.items()}
    assert all(v is not None for v in c.values()), rates
    for a in out:
        g1, g2a, g2b = D3arm(a)
        o[a] = summ(*d3((c['C1'] * g1[0], c['C1'] * g1[1]), (c['C2a'] * g2a[0], c['C2a'] * g2a[1]), (c['C2b'] * g2b[0], c['C2b'] * g2b[1])))
    return o


_MKC = {}


def _mk(s):
    if s not in _MKC:
        try:
            _MKC[s] = metric.metric_key(s)
        except Exception:
            _MKC[s] = None
    return _MKC[s]


def line(res, tau):
    """§3.4 の行 (rules.lines)"""
    D = res['D3']; P = res['paired']
    hp_nb = D['Hp']['nB']['hi_s'] >= -0.02; hp_sd = D['Hp']['same_depth']['hi_s'] >= -0.02
    hm_nb = D['Hmix']['nB']['hi'] >= -0.02; hm_sd = D['Hmix']['same_depth']['hi'] >= -0.02
    c1 = res['c1_guard']['mm2a']['Hp']['hi'] <= 0.03; c2 = res['c2_jnp']['Hp']['hi_s'] >= 0
    c1m = res['c1_guard']['mm2a']['Hmix']['hi'] <= 0.03; c2m = res['c2_jnp']['Hmix']['hi'] >= 0
    sel_ok = P['Hp-Hmix']['nB']['hi_s'] >= 0
    if hp_nb and hp_sd and c1 and c2 and sel_ok:
        row = 1; read = 'H′ を A に' + (' (U より上)' if D['Hp']['nB']['lo_s'] > 0 else '')
    elif hp_nb and not hp_sd and c1 and c2:
        row = 2; read = 'n_B だけ通り同じ深さで届かない → e2 の枠の価値 = 0 の仮定に依存、ユーザーに確かめる'
    elif hp_nb and hp_sd and not (c1 and c2):
        row = 3; read = f'H′ − U は通るが c1={c1} c2={c2} → ユーザーへ (H-mix c1={c1m} c2={c2m})'
    elif hp_nb and hp_sd and not sel_ok:
        row = 4; read = 'H-mix が明確に良い → H-mix を A に (ユーザーへ)'
    elif not (hp_nb and hp_sd) and hm_nb and hm_sd and c1m and c2m:
        row = 5; read = 'H′ は届かず H-mix は届く → H-mix を A に (ユーザーへ)'
    elif not (hp_nb and hp_sd) and not (hm_nb and hm_sd):
        row = 6; read = '1 本の点の形では U に届かない → 3 源に戻すか・二塔で続けるかをユーザーに確かめる'
    else:
        row = 0; read = '規則の行に当たらない組 (要確認)'
    side = dict(corr_row_hi=D['Hp']['corr_row']['hi_s'], corr_row_changes=bool((D['Hp']['corr_row']['hi_s'] >= -0.02) != hp_nb),
                r_corner_Hp_vs_Hmix_hi={'r02': P['Hp-Hmix']['r02']['hi_s'], 'r08': P['Hp-Hmix']['r08']['hi_s']},
                mix_dependent=bool(P['Hp-Hmix']['r02']['hi_s'] < 0 or P['Hp-Hmix']['r08']['hi_s'] < 0),
                D3w_order=sorted(['Hp', 'Hmix'], key=lambda a: -res['D3w'][a]['pt']), D3_order=sorted(['Hp', 'Hmix'], key=lambda a: -D[a]['nB']['pt']))
    return dict(row=row, read=read, flags=dict(Hp_nB=hp_nb, Hp_sd=hp_sd, Hmix_nB=hm_nb, Hmix_sd=hm_sd, c1=c1, c2=c2, c1_Hmix=c1m, c2_Hmix=c2m, sel_ok=sel_ok),
                side=side, ambiguous=bool(D['Hp']['nB']['lo_s'] < 0 < D['Hp']['nB']['hi_s']))


def main():
    global TAG
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['gate', 'train'], required=True)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    TAG = a.tag
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    if a.stage == 'gate':
        stage_gate(nw)
    else:
        stage_train(nw)


_p132_guard(__name__, {'Boot', 'summ', 'd3'})   # load_lane は外から書かれる (p118_score) ので元に残す

if __name__ == '__main__':
    main()
