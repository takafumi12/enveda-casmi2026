"""PROP-149 の smoke の後の置き直し (submission-p149-rule の reset_rule): NB の印の率・pop の欠けの率が手元と 2 pt 以上違った (p149-smoke の
smoke_final: mm2a_1 の印 +2.5 pt・pop の欠け −2.1 pt) ので、NB と手元の違いを EV1 の feat_r に写して scripts/p149/sim.py の模擬を回し直し、線を置き直す。

NB と手元の違い (mm2a_0・mm2a_1 の smoke の p149/p1_in.parquet と data/processed/p136/feat_r/<区画> を突き合わせて測る):
  印: 手元で印の無い分子が NB で印になる率 q_on (分子ごと)・逆の q_off
  pop: (molecule_id, mkey) の共通の行で、手元で欠けの行が NB で値を持つ率 / 手元で値の行が NB で欠ける率 p_loss。行の全体の欠けの率の差
       (共通でない行 = 版の違う rdkit の mkey の違いを含む) に合わせて p_gain を決める: na_f·(1 − p_gain) + (1 − na_f)·p_loss = na_nb。
       値を得た行の値は共通の行で NB が値を持った行の値から復元抽出 (float16)
写し: EV1 の feat_r の行ごと・分子ごとに乱数で同じ率を当てた版を K 本作り、124 分子の各回の抽出で版を順に使う。他は sim.py のまま
  (組 4 つ × κ の ×0.9・1・1.1 × 印の残り率 × λ、線 = 中央の組・κ 1・残り率 1 の λ 0 と λ 1 の平均)。
mode: none (写さない = sim.py の再現の確かめ、乱数の流れが違うので MC の揺れだけ違う) / pooled (2 区画を合わせた率、主) / mm2a_1 (差の大きい区画だけ、感度)
      / near (考察レビュー 2 巡目 S7、記述: 2 区画を合わせ、印の無い分子を手元の lib の最大で閾値の近く [0.5, 0.7) と遠く (< 0.5) に分けて
        q_on を帯ごとに測り、EV1 の印の無い分子にも帯ごとに当てる。pop の写しは pooled と同じ)
      / nearonly (S7 の文字どおりの端、記述: 印になった分子を全部閾値の近くの分で起きたとみなし、q_on = 全部の on / 近くの印の無い分子、遠くは 0)
      / near_flo・near_fhi (考察レビュー 3 巡目 T1、記述: near の遠くの率 q_on_far (3/32) を Wilson 95% 区間の下端・上端に置く。近くの率は near のまま)
出力: experiments/evidence/p149-smoke/resim_<mode>.json (集計だけ)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p149/resim.py <mode>
"""
import hashlib, json, os, sys
import numpy as np, pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, 'src'))
from casmi import zpopw  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(WT, 'data')), 'processed')
SP = os.path.join(PR, 'p149/router_pr.parquet')        # scripts/p149/rawrr.py → router2.py (偵察の写し、設計レビュー B4)
OUT = os.path.join(WT, 'experiments/evidence/p149-smoke'); os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1]; assert MODE in ('none', 'pooled', 'mm2a_1', 'near', 'nearonly', 'near_flo', 'near_fhi'), MODE
KR = 1 if MODE == 'none' else 5
from casmi import popprobe  # noqa: E402
LAY = ('C1', 'C2a', 'C2b'); WD = {'C1': 0.2, 'C2a': 0.3, 'C2b': 0.3}

F = pd.read_parquet(os.path.join(PR, 'p136/feat_r/ev1.parquet'), columns=['molecule_id', 'key', 'y', 'pop'])
assert len(F) > 100000 and F['pop'].notna().mean() > 0.8
F['molecule_id'] = F.molecule_id.astype(str)
F['h'] = [hashlib.sha256(k.encode()).hexdigest() for k in F.key]
F['p'] = F['pop'].fillna(-9.0)


def measure(lanes):
    """NB (smoke の p1_in) と手元 (feat_r) の印・pop の違いの率"""
    NEAR_LO = 0.5; on_b = {'near': 0, 'far': 0}; un_b = {'near': 0, 'far': 0}
    on = off = n_un = n_fl = 0; g_x = []; n_fna = n_fhas = n_gain = n_loss = 0; na_nb = []; na_f = []; nr_nb = []; nr_f = []
    for l in lanes:
        I = pd.read_parquet(os.path.join(PR, 'p149/smoke', l, 'kroot/kaggle/working/p149/p1_in.parquet')); I['molecule_id'] = I.molecule_id.astype(str)
        G = pd.read_parquet(os.path.join(PR, 'p136/feat_r', f'{l}.parquet'), columns=['molecule_id', 'key', 'mkey', 'pop', 'lib']); G['molecule_id'] = G.molecule_id.astype(str)
        o, of = popprobe.order(I), popprobe.order(G); ms = sorted(set(o) & set(of))
        assert len(ms) > 300
        a = np.array([o[m][0] for m in ms]); b = np.array([of[m][0] for m in ms])
        on += int((a & ~b).sum()); off += int((~a & b).sum()); n_un += int((~b).sum()); n_fl += int(b.sum())
        lm = G.groupby('molecule_id').lib.max().reindex(ms).fillna(0.0).values; nr = lm >= NEAR_LO
        assert ((lm >= popprobe.LIB_T) == b).all()
        for nm_, mk_ in (('near', nr), ('far', ~nr)):
            on_b[nm_] += int((a & ~b & mk_).sum()); un_b[nm_] += int((~b & mk_).sum())
        a_ = I.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey']); f_ = G.dropna(subset=['mkey']).drop_duplicates(['molecule_id', 'mkey'])
        J = a_[['molecule_id', 'mkey', 'pop']].merge(f_[['molecule_id', 'mkey', 'pop']], on=['molecule_id', 'mkey'], suffixes=('_nb', '_f'))
        x = pd.to_numeric(J.pop_nb, errors='coerce').values.astype(np.float16).astype(float)
        y = pd.to_numeric(J.pop_f, errors='coerce').values.astype(np.float16).astype(float)
        n_fna += int(np.isnan(y).sum()); n_fhas += int((~np.isnan(y)).sum())
        gm = np.isnan(y) & ~np.isnan(x); n_gain += int(gm.sum()); n_loss += int((~np.isnan(y) & np.isnan(x)).sum()); g_x += list(x[gm])
        na_nb.append(pd.to_numeric(I['pop'], errors='coerce').isna().sum()); nr_nb.append(len(I)); na_f.append(G['pop'].isna().sum()); nr_f.append(len(G))
    q_on, q_off = on / n_un, off / n_fl
    p_loss = n_loss / n_fhas
    nb_, f_ = sum(na_nb) / sum(nr_nb), sum(na_f) / sum(nr_f)
    p_gain = (f_ - nb_ + (1 - f_) * p_loss) / f_
    assert 0 <= p_gain < 0.5 and len(g_x) > 50, (p_gain, len(g_x))
    assert un_b['near'] > 0 and un_b['far'] > 0 and on_b['near'] + on_b['far'] == on
    return dict(lanes=lanes, q_on=q_on, q_off=q_off, near_lo=NEAR_LO, q_on_near=on_b['near'] / un_b['near'], q_on_far=on_b['far'] / un_b['far'],
                n_on_near=on_b['near'], n_un_near=un_b['near'], n_on_far=on_b['far'], n_un_far=un_b['far'], n_on=on, n_un=n_un, n_off=off, n_fl=n_fl, p_loss=p_loss, p_gain=p_gain,
                p_gain_shared=n_gain / n_fna, na_rows_nb=nb_, na_rows_f=f_, n_gain_vals=len(g_x)), np.array(g_x)


if MODE == 'none':
    PAR, GX = dict(q_on=0.0, q_off=0.0, p_loss=0.0, p_gain=0.0), np.array([0.0])
else:
    PAR, GX = measure(['mm2a_1'] if MODE == 'mm2a_1' else ['mm2a_0', 'mm2a_1'])
    if MODE == 'nearonly':
        PAR['q_on_near'], PAR['q_on_far'] = PAR['n_on'] / PAR['n_un_near'], 0.0
    if MODE in ('near_flo', 'near_fhi'):
        k_, n_, z_ = PAR['n_on_far'], PAR['n_un_far'], 1.959964
        c_ = (k_ / n_ + z_ ** 2 / (2 * n_)) / (1 + z_ ** 2 / n_); h_ = z_ * np.sqrt(k_ / n_ * (1 - k_ / n_) / n_ + z_ ** 2 / (4 * n_ ** 2)) / (1 + z_ ** 2 / n_)
        PAR['q_on_far_point'] = k_ / n_; PAR['q_on_far'] = float(c_ - h_ if MODE == 'near_flo' else c_ + h_); PAR['q_on_far_wilson95'] = [float(c_ - h_), float(c_ + h_)]
        assert 0 < PAR['q_on_far'] < 0.5, PAR['q_on_far']
print('[p149 resim]', MODE, json.dumps(PAR, ensure_ascii=False))
rng_p = np.random.default_rng(20261115)
P0 = F['pop'].values.astype(float)
PV = []   # 版ごとの pop の値 (欠けは -9)
for k in range(KR):
    p = P0.copy(); na = np.isnan(p)
    loss = ~na & (rng_p.random(len(p)) < PAR['p_loss']); gain = na & (rng_p.random(len(p)) < PAR['p_gain'])
    p[loss] = np.nan; p[gain] = rng_p.choice(GX, int(gain.sum()))
    PV.append(np.where(np.isnan(p), -9.0, p.astype(np.float16).astype(float)))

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

PK = []
for k in range(KR):
    F['p'] = PV[k]
    rows = [(m, *rr_pop(g)) for m, g in F.groupby('molecule_id', sort=False)]
    PK.append(pd.DataFrame(rows, columns=['molecule_id', 'P_pop', 'P_pop_pess', 'P_pop_opt']).set_index('molecule_id'))
P = PK[0].reset_index()
for k in range(KR):
    P[f'P_pop_{k}'] = PK[k].P_pop.reindex(P.molecule_id).values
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
for k in range(KR):
    u = rng_p.random(len(M))
    q_on_m = np.where(M.lmax >= PAR['near_lo'], PAR['q_on_near'], PAR['q_on_far']) if MODE in ('near', 'nearonly', 'near_flo', 'near_fhi') else PAR['q_on']
    M[f'flag_{k}'] = np.where(M.flag, u >= PAR['q_off'], u < q_on_m)
    M[f'P_pop_{k}'] = M[f'P_pop_{k}'].fillna(0.0)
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
ARR = [{l: M[M.layer == l][[f'P_pop_{k}', f'flag_{k}', 'R']].astype(float).values for l in LAY} for k in range(KR)]
arr = ARR[0]
def kappa_fit(lam, mix, c1move):
    v = weights(lam, c1move); m = {l: np.sum(M.R.values[(M.layer == l).values] * v[(M.layer == l).values]) / v[(M.layer == l).values].sum() for l in LAY}
    return 0.401 / sum(mix[i] * m[l] for i, l in enumerate(LAY))
def sim(lam, mix, kfac, keep, c1move, ns=NS):
    v = weights(lam, c1move); kp = kappa_fit(lam, mix, c1move) * kfac; o = np.empty((ns, 2))
    pr = {l: v[(M.layer == l).values] / v[(M.layer == l).values].sum() for l in LAY}
    for i in range(ns):
        n = rng.multinomial(124, mix)
        ar = ARR[i % KR]
        X = np.vstack([ar[l][rng.choice(len(ar[l]), k, p=pr[l])] for l, k in zip(LAY, n[:3])] + [np.zeros((n[3], 3))])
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
res['mode'] = MODE; res['resim_params'] = PAR; res['n_versions'] = KR
res['flag_frac_ev1'] = dict(base=float(M.flag.mean()), versions=[float(M[f'flag_{k}'].mean()) for k in range(KR)])
res['ev1_unflagged_near_frac'] = float(((M.lmax >= 0.5) & ~M.flag).sum() / (~M.flag).sum())
json.dump(res, open(os.path.join(OUT, f'resim_{MODE}.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(dict(identity=res['identity_lam1'], cuts=res['cuts']), ensure_ascii=False))
for k, v in res['agg'].items():
    print(k, v)
for vn, t in res['r_to_D'].items():
    for b_, x in t.items():
        print(vn, b_, x)
