"""PROP-149 起案の検査 (提出なし・学習なし): 知名度だけの list の LB から test の正解の知名度をどこまで読めるかを、EV1 の保存物で模擬する。

知名度の傾き λ: 分子 i の重み v_i = w_i^λ (w_i = ZPOPW の重み、評価プロトコル §4.0.4、casmi.zpopw.load_w で sha を照合)。
  λ = 0 は EV1 のまま、λ = 1 は ZPOPW の目標の分布 (D_EV1^w)、λ = 2 は目標よりさらに無名の側。重み直しの対象 (kind = reweighted) の中で平均 1 に直す。
  C1 と正解の pop が無い分子は 1 (ZPOPW と同じ)。感度として「C1 も動く」(C1 の正解の帯を C2a の目標へ寄せる) を並べる。
知名度だけの list (P_pop): 分子ごとに A の集合 (feat_r の行) を pop の降順、同点は sha256(key) の昇順 (NB でも同じ規則)、pop の欠けは最下位。
  RR = 1 / 順位 (25 位まで)。比べに同点を不利・有利に数えた RR も並べる。
読む量: r = LB(知名度だけ) / LB(δ_R)。どこにも無い分子 (正解が A に居ない) は両方 0 なので r から消える。
判断の量 (λ ごとの D = 0.2·C1 + 0.3·C2a + 0.3·C2b): 守り (R − R_off)・ROUTER (守りの置き換え、送り先 = ranker の点の順、線 0.5)・PROP-145 の off (δ_R の土台、4 seed)。
  λ = 1 で ZPOPW の既知の値 (ROUTER +0.0110・守りの C2a +0.049・off D^w +0.0019) を再現することを確かめる (identity)。
出力: experiments/evidence/p149-sim/sim.json (集計だけ。分子ごとの表は書かない)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p149/sim.py
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, 'src'))
from casmi import zpopw  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(WT, 'data')), 'processed')
SP = os.path.join(PR, 'p149/router_pr.parquet')        # scripts/p149/rawrr.py → router2.py (偵察の写し、設計レビュー B4)
OUT = os.path.join(WT, 'experiments/evidence/p149-sim'); os.makedirs(OUT, exist_ok=True)
LAY = ('C1', 'C2a', 'C2b'); WD = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}

F = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'key', 'y', 'pop'])
assert len(F) > 100000 and F['pop'].notna().mean() > 0.8
F['molecule_id'] = F.molecule_id.astype(str)
F['h'] = [hashlib.sha256(k.encode()).hexdigest() for k in F.key]
F['p'] = F['pop'].fillna(-9.0)

def rr_pop(g):
    """(hash の同点の規則, 不利, 有利) の RR"""
    t = g[g.y]
    if len(t) == 0:
        return 0.0, 0.0, 0.0
    s = g.sort_values(['p', 'h'], ascending=[False, True]).reset_index(drop=True)
    r_h = int(s.index[s.y].min()) + 1
    tp = t.p.max(); r_o = 1 + int((g.p > tp).sum()); r_p = int((g.p >= tp).sum())
    f = lambda r: 1.0 / r if r <= 25 else 0.0
    return f(r_h), f(r_p), f(r_o)

rows = [(m, *rr_pop(g)) for m, g in F.groupby('molecule_id', sort=False)]
P = pd.DataFrame(rows, columns=['molecule_id', 'P_pop', 'P_pop_pess', 'P_pop_opt'])
L = pd.read_parquet(os.path.join(PR, 'p136/s3_e1alone/ev1_e1alone.parquet'), columns=['molecule_id', 'layer', 'R', 'R_off'])
L['molecule_id'] = L.molecule_id.astype(str)
Wt = zpopw.load_w(L.molecule_id).rename_axis('molecule_id').reset_index()   # sha を照合
Wt['molecule_id'] = Wt.molecule_id.astype(str)
RT = pd.read_parquet(SP, columns=['molecule_id', 'pr', 'e1raw']); RT['molecule_id'] = RT.molecule_id.astype(str)
OF = pd.read_parquet(os.path.join(PR, 'p145/zpopw/ev1_pair_r.parquet'), columns=['molecule_id', 'off_g', 'base_g'])
OF['molecule_id'] = OF.molecule_id.astype(str)
M = (L.merge(Wt[['molecule_id', 'w', 'kind', 'tpop', 'band']], on='molecule_id', validate='one_to_one')
      .merge(P, on='molecule_id', how='left', validate='one_to_one')
      .merge(RT, on='molecule_id', how='left', validate='one_to_one')
      .merge(OF, on='molecule_id', how='left', validate='one_to_one'))
assert len(M) == 1571
M[['P_pop', 'P_pop_pess', 'P_pop_opt']] = M[['P_pop', 'P_pop_pess', 'P_pop_opt']].fillna(0.0)   # feat_r に行の無い 3 分子 = 正解が A に居ない
M['d_guard'] = M.R - M.R_off
M['RT'] = np.where(M.pr > 0.5, M.e1raw, M.R_off)
M['d_router'] = M.RT - M.R                              # router_pr に行の無い 3 分子は NaN (除いて平均、scout と同じ 1,568)
M['d_off'] = M.off_g - M.base_g
FL = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'lib']); FL['molecule_id'] = FL.molecule_id.astype(str)
M['lmax'] = M.molecule_id.map(FL.groupby('molecule_id').lib.max()).fillna(0.0)
LIB_T = 0.7                                             # C1 らしい分子の印 (max lib ≥ 0.7: EV1 で C1 の 80%・C2 の 17%)
M['flag'] = M.lmax >= LIB_T
M['P_v2'] = np.where(M.flag, M.R, M.P_pop)               # 案 V2: 印の分子は δ の list、他は知名度だけ
M['P_v3'] = np.where(M.flag, 0.0, M.P_pop)               # 案 V3: 印の分子は空、他は知名度だけ
E1 = pd.read_parquet(os.path.join(PR, 'p136/s3_e1alone/ev1_e1alone.parquet'), columns=['molecule_id', 'e1rr_R']); E1['molecule_id'] = E1.molecule_id.astype(str)
M = M.merge(E1, on='molecule_id', validate='one_to_one')
M['d_e1pop'] = M.e1rr_R - M.e1raw                        # engine 1 の list (知名度 μ 0.15 で並べ替えた後) − ranker の点の順
M['d_router_list'] = np.where(M.pr > 0.5, M.e1rr_R, M.R_off) - M.R
assert M.P_pop.sum() > 100 and (M.R > 0).sum() > 500

# C1 も動く感度: C1 の正解の帯の割合を C2a の目標の割合へ寄せる重み
c1 = M[(M.layer == 'C1') & M.tpop.notna()]
bi = zpopw.band_index(c1.tpop.values)

def weights(lam, c1move=False):
    v = np.ones(len(M))
    for l in ('C2a', 'C2b'):
        mk = ((M.layer == l) & (M.kind == 'reweighted')).values
        x = M.w.values[mk] ** lam; v[mk] = x / x.mean()
    if c1move and lam != 0:
        tgt = TGT_C2A
        own = np.bincount(bi, minlength=9) / len(bi)
        raw = np.where(own > 0, tgt / np.where(own > 0, own, 1), 0.0)[bi] ** lam
        idx = np.where((M.layer == 'C1') & M.tpop.notna())[0]; v[idx] = raw / raw.mean()
    return v

# C2a の目標の割合 (評価プロトコル §4.0.4 の表と同じ物を weights.json から、無ければ表の値)
TGT_C2A = np.array([0.036, 0.314, 0.301, 0.168, 0.082, 0.060, 0.027, 0.009, 0.004])
TGT_C2A = TGT_C2A / TGT_C2A.sum()

def lay_means(v, cols):
    out = {}
    for l in LAY:
        mk = (M.layer == l).values
        out[l] = {c: float(np.nansum(M[c].values[mk] * v[mk]) / np.sum(v[mk] * ~np.isnan(M[c].values[mk]))) for c in cols}
    return out

LAMS = [0.0, 0.5, 1.0, 1.5, 2.0]
COLS = ['P_pop', 'P_pop_pess', 'P_pop_opt', 'P_v2', 'P_v3', 'R', 'R_off', 'd_guard', 'd_router', 'd_router_list', 'd_off', 'd_e1pop']
res = {'tie_rule': 'pop 降順・同点は sha256(key) 昇順・欠けは最下位', 'lams': LAMS, 'by_lam': {}, 'by_lam_c1move': {}}
for lam in LAMS:
    for nm, cm in (('by_lam', False), ('by_lam_c1move', True)):
        m = lay_means(weights(lam, cm), COLS)
        D = {c: sum(WD[l] * m[l][c] for l in LAY) for c in ('d_guard', 'd_router', 'd_router_list', 'd_off', 'd_e1pop')}
        res[nm][str(lam)] = dict(layers=m, D=D)
idn = res['by_lam']['1.0']
res['identity_lam1'] = dict(router_D=idn['D']['d_router'], guard_C2a=idn['layers']['C2a']['d_guard'], off_D=idn['D']['d_off'],
                           expect=dict(router_D=0.0110, guard_C2a=0.049, off_D=0.0019))
assert abs(idn['D']['d_off'] - 0.0019) < 0.0006, idn['D']['d_off']
assert abs(res['by_lam']['0.0']['D']['d_router'] - 0.0214) < 0.0005 and abs(idn['D']['d_router'] - 0.0110) < 0.0005   # 偵察・§4.0.4 の値
# 守りの C2a は 0.0459 で §4.0.4 の 0.049 と合わない (定義の違いを未確認、設計レビュー N1)。assert しない

# 124 分子の模擬: 層を多項で引き、層の中で v に比例して分子を復元抽出。r = mean(P_pop) / mean(R)
rng = np.random.default_rng(20261114)
# 組 (C1, C2a, C2b, 残り)。δ の強さ κ は組と λ ごとに LB 0.401 から決め (設計レビュー N4)、その ×0.9・×1.1 も並べる
MIX = {'中央': [0.12, 0.30, 0.28, 0.30], 'C2a 多': [0.10, 0.37, 0.35, 0.18], 'C2a 少': [0.12, 0.12, 0.40, 0.36], 'C1 多': [0.16, 0.28, 0.26, 0.30]}
KEEP = [1.0, 0.75, 0.5]   # test で印 (lib の最大 ≥ 0.7) が残る割合 (timsTOF で照合の点が下がる分、設計レビュー B2)
NS = 3000
VAR = ('P_pop', 'P_v3')
arr = {l: M[M.layer == l][['P_pop', 'flag', 'R']].astype(float).values for l in LAY}
def kappa_fit(lam, mix, c1move):
    v = weights(lam, c1move); m = {l: np.sum(M.R.values[(M.layer == l).values] * v[(M.layer == l).values]) / v[(M.layer == l).values].sum() for l in LAY}
    return 0.401 / sum(mix[i] * m[l] for i, l in enumerate(LAY))
def sim(lam, mix, kfac, keep, c1move, ns=NS):
    v = weights(lam, c1move); kp = kappa_fit(lam, mix, c1move) * kfac; o = np.empty((ns, 2))
    pr = {l: v[(M.layer == l).values] / v[(M.layer == l).values].sum() for l in LAY}
    for i in range(ns):
        n = rng.multinomial(124, mix)
        X = np.vstack([arr[l][rng.choice(len(arr[l]), k, p=pr[l])] for l, k in zip(LAY, n[:3])] + [np.zeros((n[3], 3))])
        fl = (X[:, 1] > 0.5) & (rng.random(len(X)) < keep)
        o[i] = (X[:, 0].mean(), np.where(fl, 0.0, X[:, 0]).mean()); o[i] /= max(kp * X[:, 2].mean(), 1e-9)
    return o, kp
c0 = sim(0.0, MIX['中央'], 1.0, 1.0, False)[0].mean(0); c1_ = sim(1.0, MIX['中央'], 1.0, 1.0, False)[0].mean(0)
CUT = (c0 + c1_) / 2; AMB = 0.01
res['cuts'] = dict(P2=float(CUT[0]), P1=float(CUT[1]), amb=AMB, note='中央の組・κ を LB に合わせ・印は全部残る の λ 0 と λ 1 の平均。r ≥ 線 + 0.01 → Z0、線 − 0.01 ≤ r < 線 + 0.01 → 曖昧、r < 線 − 0.01 → Z1')
rows = []
for mn, mix in MIX.items():
    for kf in (0.9, 1.0, 1.1):
        for keep in KEEP:
            for lam in (0.0, 0.5, 1.0, 2.0):
                for cm in (False, True):
                    if cm and lam == 0.0:
                        continue
                    o, kp = sim(lam, mix, kf, keep, cm)
                    Dd = res['by_lam_c1move' if cm else 'by_lam'][str(lam)]['D']
                    r = dict(mix=mn, kfac=kf, kappa=float(kp), keep=keep, lam=lam, c1move=cm, D_off=Dd['d_off'], D_router=Dd['d_router'], D_e1pop=Dd['d_e1pop'])
                    for j, vn in enumerate(('P2', 'P1')):
                        x = o[:, j]; c = CUT[j]
                        r[vn] = dict(mean=float(x.mean()), sd=float(x.std()), Z0=float((x >= c + AMB).mean()), amb=float(((x >= c - AMB) & (x < c + AMB)).mean()), Z1=float((x < c - AMB).mean()))
                    rows.append(r)
res['scen'] = rows
def agg(vn, lam, keep=None, cm=False):
    xs = [r[vn] for r in rows if r['lam'] == lam and r['c1move'] == cm and (keep is None or r['keep'] == keep)]
    return {k: (round(float(np.mean([x[k] for x in xs])), 3), round(float(np.min([x[k] for x in xs])), 3), round(float(np.max([x[k] for x in xs])), 3)) for k in ('Z0', 'amb', 'Z1')}
res['agg'] = {f'{vn}|λ{lam}|keep{keep}|c1m{cm}': agg(vn, lam, keep, cm) for vn in ('P1', 'P2') for lam in (0.0, 0.5, 1.0, 2.0) for keep in KEEP for cm in (False, True) if not (cm and lam == 0.0)}
# r の帯 → 判断の量の区間 (設計レビュー N2): 各シナリオの r の平均を帯に入れ、D の最小・最大
bins = [0, 0.10, 0.15, 0.20, 0.25, 0.30, 1.0]
res['r_to_D'] = {}
for vn in ('P1', 'P2'):
    bb = [0, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 1.0] if vn == 'P2' else bins
    t = {}
    for lo, hi in zip(bb[:-1], bb[1:]):
        xs = [r for r in rows if lo <= r[vn]['mean'] < hi]
        if xs:
            t[f'[{lo}, {hi})'] = {k: (round(min(r[k] for r in xs), 4), round(max(r[k] for r in xs), 4)) for k in ('D_off', 'D_router', 'D_e1pop')} | dict(n=len(xs), lams=sorted({r['lam'] for r in xs}))
    res['r_to_D'][vn] = t
json.dump(res, open(os.path.join(OUT, 'sim.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(dict(identity=res['identity_lam1'], cuts=res['cuts']), ensure_ascii=False))
for k, v in res['agg'].items():
    print(k, v)
for vn, t in res['r_to_D'].items():
    for b_, x in t.items():
        print(vn, b_, x)
