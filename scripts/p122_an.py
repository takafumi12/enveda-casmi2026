"""PROP-122 段階 ③ の切り分け (.venv、CPU): J-c1np の守りの発火 (β′_allow − lib の順 −0.102) の物差しと原因。
  (1) 物差し: C1 の lane (MM2-A 3・jnp_c1・J-c1np) で同じ集合の中の順 (lib・e1 単独・H′ (A_a)・β′・v5) の MRR を並べ、
      分子を「lib の 1 位が正解か × e1 の 1 位が正解か」の 4 マスに分けて「マスの分子の数 × 1 分子あたりの Δ (− lib の順)」で書く。
      v5 相当の J-c1np の値 = J-c1np のマスの構成 × MM2-A (と jnp_c1) での v5 のマスごとの Δ (v5 の振る舞いの移植、分子の bootstrap)。
      β′ も同じ移植 (MM2-A での β′ の振る舞いが J-c1np で続いたら) と並べ、−0.102 を「v5 並みの差」「マスの構成」「J-c1np 固有の損」に分ける
  (2) 原因: p122-rule と同じ問い・木の数で β′_allow を 8 seed 学び直し (s1 の順位を差 0 で再現)、判定の lane の特徴を反実仮想で変えて採点
      (学習の C1 (h_c1′ の主の学習の問い) の水準に寄せる。panel の正解の情報は使わない):
      e1_tr = 分子の e1_raw の最大を学習の C1 の中央値へ平行移動 / e1_3 = 3.0 へ (PROP-120 の e1max3 と同じ)
      lib_tr = 分子の lib の最大を学習の C1 の中央値へ拡大縮小 / aa_lib = A_a (と順位・gap) を分子の中で lib の順に並べ替え (値の分布は保つ)
      aa_tr = 分子の A_a の最大を学習の C1 の中央値へ拡大縮小 / nref_tr = nref・nq を学習の C1 の正解の中央値で頭打ち / nopc = PC の点を欠けに
      combo = aa_lib + e1_tr + lib_tr。どれも全 lane に掛け (層を知らない形)、C1 の lane と J-c1np と D3 を書く
      + seed 7 の木の寄与 (SHAP) の「正解 − C の 1 位」を J-c1np と MM2-A の落とした分子で、C の 1 位の型
  (3) 学習の事前: 学習の問い (h ∪ h_c1′、主の行の重み) を問いの lib の最大の帯で分け、層の重みの割合と「lib の 1 位が正解」の重みつきの率を、
      判定の lane (J-c1np・MM2-A・jnp_c1・C2b) の同じ帯の率と並べる (C2 側の重みか C1 の形の残りか)
  (4) 診断の学び直し (方法でない、選ばない): C1 の層の重み 0.25 → 0.5 で β′_allow を 8 seed (C2 側の重みが J-c1np の損に効くか)
出力: experiments/evidence/p122-an/an.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_an.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p120_fit as FT  # noqa: E402
import p122_fit as PF  # noqa: E402
from p120_feat import LANES9  # noqa: E402

EV = os.path.join(ROOT, 'experiments/evidence/p122-an')
C1L = ('mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1', 'j_c1np')
BINS = [-0.01, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]; LBL = ['<0.5', '0.5-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '>=0.95']
CELLS4 = ('LE', 'L_only', 'E_only', 'none')


def log(*a):
    print('[p122 an]', *a, flush=True)


def tkey(F):
    return F.mkey.fillna('#' + F.key)


def order_ranks(F, score):
    return FT.ranks(F, score)


def lib_score(F):
    return F.lib.values * 1e6 + F.fz.values.clip(-1e5, 1e5) / 1e5


def e1_score(F):
    """v5 の e1 の段の順 = 窓の順位 e1_rank (z(e1_raw) + 0.15·知名度、order_list)。窓の外は最下位"""
    return np.where(F.e1_rank.notna(), -F.e1_rank.fillna(0).values, -1e9)


def e1raw_score(F):
    """e1_raw だけの順 (知名度なし、C が e1_raw の列で見る順)"""
    return np.where(F.e1_raw.notna(), F.e1_raw.fillna(0).values, -1e9)


def rr_of(t, mids):
    return FT.rr(pd.Series(t).reindex(mids).fillna(0).values)


# ---------------------------------------------------------------- 反実仮想
def cf_e1(F, lvl):
    F = F.copy(); g = F.groupby('molecule_id').e1_raw.transform('max'); F['e1_raw'] = F.e1_raw - g + lvl
    return F


def cf_lib(F, lvl):
    F = F.copy(); g = F.groupby('molecule_id').lib.transform('max'); sc = np.where(g > 0, lvl / g, 1.0)
    F['lib'] = F.lib * sc; F['lib_gap'] = F.lib_gap * sc; F['ctx_libmax'] = np.where(F.ctx_libmax > 0, F.ctx_libmax * sc, F.ctx_libmax)
    return F


def cf_aa_lib(F):
    """A_a の値の組 (A_a・A_a_rank) を分子の中で lib の順 (同点は fz) に並べ替える。値の分布は保つ"""
    F = F.copy()
    F['_o'] = lib_score(F)
    a_sorted = F.sort_values(['molecule_id', 'A_a'], ascending=[True, False], kind='stable')
    l_sorted = F.sort_values(['molecule_id', '_o'], ascending=[True, False], kind='stable')
    F.loc[l_sorted.index, 'A_a'] = a_sorted.A_a.values
    F.loc[l_sorted.index, 'A_a_rank'] = a_sorted.A_a_rank.values
    F['A_a_gap'] = F.A_a - F.groupby('molecule_id').A_a.transform('max')
    return F.drop(columns='_o')


def cf_aa(F, lvl):
    F = F.copy(); g = F.groupby('molecule_id').A_a.transform('max'); sc = np.where(g > 0, lvl / g, 1.0)
    F['A_a'] = (F.A_a * sc).clip(upper=1.0); F['A_a_gap'] = F.A_a - F.groupby('molecule_id').A_a.transform('max')
    return F


def cf_nref(F, med):
    F = F.copy()
    for c in ('nref', 'nq03', 'nq07'):
        F[c] = F[c].clip(upper=med[c])
    return F


def cf_nopc(F):
    F = F.copy(); F['pc_z'] = np.nan; F['pc_rank'] = np.nan
    return F


def typ(F):
    e = F.e1_raw.notna(); p = F.pc_rank.notna()
    return np.select([e & p, e & ~p, ~e & p], ['e1+pc', 'e1', 'pc'], 'none')


def main():
    import p119_score as PS
    os.makedirs(EV, exist_ok=True)
    out = {}
    FL = {l: pd.read_parquet(os.path.join(PF.FEAT120, f'{l}.parquet')) for l in LANES9}
    FL['j_c1np'] = pd.read_parquet(os.path.join(PF.FEATC, 'j_c1np.parquet'))
    rk = pickle.load(open(os.path.join(PF.PRED, 'ranks.pkl'), 'rb'))
    S1 = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'))
    v5 = {(l, m): b for l, m, b in zip(S1.lane, S1.molecule_id, S1.base)}

    # ================================================================ (1) 物差し
    per = {}
    for l in C1L:
        F = FL[l]; mids = sorted(F.molecule_id.unique())
        D = pd.DataFrame(dict(molecule_id=mids))
        D['lib'] = rr_of(order_ranks(F, lib_score(F)), mids)
        D['e1'] = rr_of(order_ranks(F, e1_score(F)), mids)
        D['e1raw'] = rr_of(order_ranks(F, e1raw_score(F)), mids)
        D['hp'] = rr_of(order_ranks(F, F.A_a.values), mids)
        for a in ('bp_allow', 'bp_allow_unw', 'beta_allow'):
            vals = np.array([FT.rr([rk[(a, sd)].get((l, m), 0) for m in mids]) for sd in PF.SEEDS8]) if (l != 'j_c1np' or a != 'beta_allow') else None
            D[a] = vals.mean(0) if vals is not None else np.nan
        D['v5'] = [v5.get((l, m), np.nan) for m in mids] if l != 'j_c1np' else np.nan
        t = F[F.y].drop_duplicates('molecule_id').set_index('molecule_id')
        D['tkey'] = tkey(t).reindex(mids).values
        D['t_lib'] = t.lib.reindex(mids).values; D['t_e1'] = t.e1_raw.reindex(mids).values
        D['t_aa_rank'] = t.A_a_rank.reindex(mids).values; D['t_nref'] = t.nref.reindex(mids).values
        D['lmax'] = F.groupby('molecule_id').lib.max().reindex(mids).values
        D['L1'] = D.lib >= 1 - 1e-9; D['E1'] = D.e1 >= 1 - 1e-9
        D['cell'] = np.select([D.L1 & D.E1, D.L1 & ~D.E1, ~D.L1 & D.E1], ['LE', 'L_only', 'E_only'], 'none')
        D['lane'] = l
        per[l] = D
    # MM2-A は 3 lane をまとめる
    M = pd.concat([per[l] for l in ('mm2a_0', 'mm2a_1', 'mm2a_2')], ignore_index=True)
    PAN = dict(mm2a=M, jnp_c1=per['jnp_c1'], j_c1np=per['j_c1np'])
    # j_c1np と jnp_c1 は同じ 250 構造 (正解の key で対応)
    jj = per['j_c1np'].merge(per['jnp_c1'], on='tkey', suffixes=('_J', '_np'))
    out['pair_j_np'] = dict(n_matched=int(len(jj)))
    assert len(jj) == 250, ('J-c1np と jnp_c1 の正解の key の対応', len(jj))
    sysc = ('lib', 'e1', 'e1raw', 'hp', 'bp_allow', 'bp_allow_unw', 'beta_allow', 'v5')
    out['orders'] = {p: {s: (float(D[s].mean()) if D[s].notna().all() else None) for s in sysc} for p, D in PAN.items()}
    out['orders_minus_lib'] = {p: {s: (float((D[s] - D.lib).mean()) if D[s].notna().all() else None) for s in sysc if s != 'lib'} for p, D in PAN.items()}
    # 4 マス × 1 分子あたり
    cells = {}
    for p, D in PAN.items():
        cells[p] = {}
        for c in CELLS4:
            g = D[D.cell == c]
            e = dict(n=int(len(g)), frac=float(len(g) / len(D)))
            for s in ('e1', 'e1raw', 'hp', 'bp_allow', 'bp_allow_unw', 'beta_allow', 'v5'):
                if g[s].notna().all() and len(g):
                    d = g[s] - g.lib
                    e[s] = dict(mean_d=float(d.mean()), sum_d=float(d.sum()), down_n=int((d < -1e-9).sum()), up_n=int((d > 1e-9).sum()),
                                contrib=float(d.sum() / len(D)))
            cells[p][c] = e
    out['cells4'] = cells
    # v5 の振る舞いの移植: J-c1np のマスの構成 × 参照の panel の v5 (と β′) のマスごとの Δ
    rng = np.random.default_rng(20261104)
    J = PAN['j_c1np']

    def transplant(src, s, B=2000):
        comp = J.cell.value_counts(normalize=True)
        pt = sum(comp.get(c, 0) * float((src[src.cell == c][s] - src[src.cell == c].lib).mean()) for c in CELLS4 if (src.cell == c).any())
        bs = []
        Jc = J.cell.values; Sc = src.cell.values; Sd = (src[s] - src.lib).values
        for _ in range(B):
            jb = Jc[rng.integers(0, len(Jc), len(Jc))]; ib = rng.integers(0, len(Sc), len(Sc)); sc_, sd_ = Sc[ib], Sd[ib]
            cm = pd.Series(jb).value_counts(normalize=True)
            bs.append(sum(cm.get(c, 0) * sd_[sc_ == c].mean() for c in CELLS4 if (sc_ == c).any()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(d=float(pt), lo=float(lo), hi=float(hi))
    tr = {}
    for src in ('mm2a', 'jnp_c1'):
        for s in ('v5', 'bp_allow'):
            tr[f'{s}@{src}'] = transplant(PAN[src], s)
    tr['bp_allow_actual_J'] = float((J.bp_allow - J.lib).mean())
    # 分子ごとの対 (同じ構造): jnp_c1 での v5 − β′ と J-c1np の β′ − lib
    jj['np_v5_minus_bp'] = jj.v5_np - jj.bp_allow_np
    jj['J_bp_minus_lib'] = jj.bp_allow_J - jj.lib_J
    tr['same_mol'] = dict(
        J_down_n=int((jj.J_bp_minus_lib < -1e-9).sum()),
        J_down_and_np_bp_below_v5=int(((jj.J_bp_minus_lib < -1e-9) & (jj.np_v5_minus_bp > 1e-9)).sum()),
        corr_J_loss_np_loss=float(np.corrcoef(jj.J_bp_minus_lib, -jj.np_v5_minus_bp)[0, 1]),
        np_bp_minus_v5=float((jj.bp_allow_np - jj.v5_np).mean()), np_bp_minus_lib=float((jj.bp_allow_np - jj.lib_np).mean()),
        np_v5_minus_lib=float((jj.v5_np - jj.lib_np).mean()), np_v5_minus_e1=float((jj.v5_np - jj.e1_np).mean()),
        J_e1_minus_lib=float((jj.e1_J - jj.lib_J).mean()), J_bp_minus_e1=float((jj.bp_allow_J - jj.e1_J).mean()))
    out['transplant'] = tr
    # J-c1np の β′ − lib の帯 (正解の lib・e1_raw・A_a の順位)
    def bandtab(D, col, bins, labels, s='bp_allow'):
        X = D.copy(); X['b'] = pd.cut(X[col].fillna(-99), bins, labels=labels)
        o = {}
        for b, g in X.groupby('b', observed=True):
            d = g[s] - g.lib
            o[str(b)] = dict(n=int(len(g)), lib=float(g.lib.mean()), e1=float(g.e1.mean()), arm=float(g[s].mean()), d=float(d.mean()),
                             sum_d=float(d.sum()), down_n=int((d < -1e-9).sum()), contrib=float(d.sum() / len(D)))
        return o
    out['bands'] = {}
    for p in ('j_c1np', 'mm2a', 'jnp_c1'):
        D = PAN[p]
        out['bands'][p] = dict(
            t_lib=bandtab(D, 't_lib', BINS, LBL),
            t_e1=bandtab(D, 't_e1', [-100, -1, 0, 1, 2, 3, 100], ['<-1', '-1-0', '0-1', '1-2', '2-3', '>=3']),
            t_aa_rank=bandtab(D, 't_aa_rank', [0, 1.5, 3.5, 10.5, 2000], ['1', '2-3', '4-10', '>10']),
            t_lib_v5=(bandtab(D, 't_lib', BINS, LBL, s='v5') if D.v5.notna().all() else None))
    out['truth_feat_median'] = {p: dict(t_lib=float(D.t_lib.median()), t_e1=float(D.t_e1.median()), t_aa_rank=float(D.t_aa_rank.median()),
                                        t_aa_rank1=float((D.t_aa_rank == 1).mean()), t_nref=float(D.t_nref.median()), lmax=float(D.lmax.median()))
                                for p, D in PAN.items()}
    log('orders', json.dumps(out['orders_minus_lib'], ensure_ascii=False, default=float))
    log('transplant', json.dumps(tr, ensure_ascii=False, default=float))

    # ================================================================ (2) 反実仮想
    R, XT = PF.tables()
    TR_ = json.load(open(os.path.join(PF.EVR, 'trees.json')))
    cfg = R['arms']['bp_allow']; feats = cfg['feats']; n = TR_['arms']['bp_allow']['n_trees']
    X, base, cnt = XT['h_c1p']
    T = X[base].reset_index(drop=True)
    C1q = T[T.layer == 'C1']
    med = dict(e1max=float(C1q.groupby('molecule_id').e1_raw.max().median()), libmax=float(C1q.groupby('molecule_id').lib.max().median()),
               aamax=float(C1q.groupby('molecule_id').A_a.max().median()))
    tC = C1q[C1q.y]
    med.update(nref=float(tC.nref.median()), nq03=float(tC.nq03.median()), nq07=float(tC.nq07.median()),
               t_lib=float(tC.lib.median()), t_e1=float(tC.e1_raw.median()), t_aa_rank=float(tC.A_a_rank.median()),
               t_aa_rank1=float((tC.A_a_rank == 1).mean()))
    # 重みつきの中央値も (主は帯の重みつきで学ぶ)
    out['train_c1_median'] = med
    log('train C1', med)
    CF = dict(none=lambda F: F, e1_tr=lambda F: cf_e1(F, med['e1max']), e1_3=lambda F: cf_e1(F, 3.0), lib_tr=lambda F: cf_lib(F, med['libmax']),
              aa_lib=cf_aa_lib, aa_tr=lambda F: cf_aa(F, med['aamax']), nref_tr=lambda F: cf_nref(F, med), nopc=cf_nopc,
              combo=lambda F: cf_lib(cf_e1(cf_aa_lib(F), med['e1max']), med['libmax']))
    FLc = {c: {l: fn(F) for l, F in FL.items()} for c, fn in CF.items()}
    rkc = {c: [] for c in CF}
    rkw = []   # 診断の学び直し: C1 の層の重み 0.5
    contrib = None
    for sd in PF.SEEDS8:
        bst = PF.train(T, cfg, sd, n)
        for c in CF:
            d = {}
            for l, F in FLc[c].items():
                t = FT.ranks(F, bst.predict(F[feats]))
                d.update({(l, m): int(v) for m, v in t.items()})
            rkc[c].append(d)
        if sd == PF.SEEDS8[0]:
            contrib = {}
            for l in ('j_c1np', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'jnp_c1'):
                F = FL[l].copy(); C = bst.predict(F[feats], pred_contrib=True)[:, :-1]
                F['s'] = bst.predict(F[feats]); F['cr'] = F.groupby('molecule_id').s.rank(ascending=False, method='first'); F['t'] = typ(F)
                F['_lo'] = lib_score(F); F['lr'] = F.groupby('molecule_id')._lo.rank(ascending=False, method='first')
                F['er'] = F.groupby('molecule_id').e1_raw.rank(ascending=False, method='first')
                F['ar'] = F.groupby('molecule_id').A_a.rank(ascending=False, method='first')
                top = F[F.cr == 1].set_index('molecule_id'); tru = F[F.y].drop_duplicates('molecule_id')
                lost = [m for m in tru.molecule_id if not top.loc[m, 'y']]
                Cd = pd.DataFrame(C, columns=feats, index=F.index)
                it = tru.index[tru.molecule_id.isin(lost)]; io = F.index[(F.cr == 1) & F.molecule_id.isin(lost)]
                diff = (Cd.loc[it].set_axis(F.loc[it, 'molecule_id']) - Cd.loc[io].set_axis(F.loc[io, 'molecule_id'])).mean()
                tl = tru.set_index('molecule_id').loc[lost]
                tp = top.loc[lost]
                contrib[l] = dict(n_truth=int(len(tru)), lost_top1=len(lost), lost_top1_type=tp.t.value_counts().to_dict(),
                                  lost_truth_lib_rank1=int((tl.lr == 1).sum()), lost_truth_e1_rank1=int((tl.er == 1).sum()),
                                  lost_truth_aa_rank1=int((tl.ar == 1).sum()), lost_top1_aa_rank1=int((tp.ar == 1).sum()),
                                  lost_top1_lib_med=float(tp.lib.median()), lost_truth_lib_med=float(tl.lib.median()),
                                  lost_top1_e1_med=float(tp.e1_raw.median()) if tp.e1_raw.notna().any() else None,
                                  lost_truth_e1_med=float(tl.e1_raw.median()) if tl.e1_raw.notna().any() else None,
                                  lost_top1_aa_med=float(tp.A_a.median()), lost_truth_aa_med=float(tl.A_a.median()),
                                  contrib_truth_minus_top1={k: float(v) for k, v in diff.sort_values().items()})
        # 診断: C1 の層の重み 0.5 (C2a・C2b は残りを r 0.5 で)
        bw0 = dict(PF.BASE_W)
        try:
            PF.BASE_W.clear(); PF.BASE_W.update({'C1': 0.5, 'C2a': 0.25, 'C2b': 0.25})
            bw = PF.train(T, cfg, sd, n)
        finally:
            PF.BASE_W.clear(); PF.BASE_W.update(bw0)
        d = {}
        for l, F in FL.items():
            t = FT.ranks(F, bw.predict(F[feats]))
            d.update({(l, m): int(v) for m, v in t.items()})
        rkw.append(d)
        log('seed', sd, '済み')
    # 再現 (s1 の ranks.pkl と全 lane で一致)
    mism = sum(int(rkc['none'][i] != rk[('bp_allow', sd)]) for i, sd in enumerate(PF.SEEDS8))
    out['reproduce_s1_seed_mismatch'] = mism
    assert mism == 0, ('s1 の再現に失敗', mism)
    key = list(zip(S1.lane, S1.molecule_id))
    for c in CF:
        S1['cf_' + c] = np.mean([FT.rr([r.get(k, 0) for k in key]) for r in rkc[c]], axis=0)
    S1['diag_c1w05'] = np.mean([FT.rr([r.get(k, 0) for k in key]) for r in rkw], axis=0)
    Jm = sorted(FL['j_c1np'].molecule_id.unique())
    libJ = J.set_index('molecule_id').lib.reindex(Jm).values
    res = {}
    for c in list(CF) + ['c1w05']:
        rl = rkc[c] if c in CF else rkw
        col = 'cf_' + c if c in CF else 'diag_c1w05'
        cc = PS.contrast(S1, col, 'base')
        jv = np.mean([FT.rr([r.get(('j_c1np', m), 0) for m in Jm]) for r in rl], axis=0)
        res[c] = dict(D3=cc['D3']['d'], C1=cc['C1']['d'], C2a=cc['C2a']['d'], C2b=cc['C2b']['d'], jnp_c1=cc['jnp_c1']['d'],
                      J_minus_lib=float((jv - libJ).mean()), J_mrr=float(jv.mean()))
    out['cf'] = res
    out['cf_note'] = '− v5 (D3・C1・C2a・C2b・jnp_c1) と J-c1np の − lib の順。反実仮想は全 lane に掛けた (層を知らない形)。c1w05 は学び直しの診断 (方法でない)'
    out['contrib_seed7'] = contrib
    log('cf', json.dumps(res, ensure_ascii=False, default=float))

    # ================================================================ (3) 学習の事前
    w = PF.weights(T, cfg['r'], cfg['wband'])
    T2 = T.assign(_w=w)
    q = T2.groupby('qid').agg(layer=('layer', 'first'), lmax=('lib', 'max'), w=('_w', 'sum'))
    tl = T2[T2.y].sort_values('lib_rank').drop_duplicates('qid').set_index('qid')
    q['L1'] = (tl.lib_rank.reindex(q.index) == 1).values
    q['b'] = pd.cut(q.lmax, BINS, labels=LBL)
    prior = {}
    for b, g in q.groupby('b', observed=True):
        wt = g.w.sum()
        prior[str(b)] = dict(n=int(len(g)), n_by_layer=g.layer.value_counts().to_dict(),
                             w_share_by_layer={k: float(v / wt) for k, v in g.groupby('layer').w.sum().items()},
                             p_lib1_w=float((g.w * g.L1).sum() / wt), p_lib1_w_C1=float((g.w * g.L1)[g.layer == 'C1'].sum() / max(g.w[g.layer == 'C1'].sum(), 1e-12)),
                             w_total=float(wt / q.w.sum()))
    lanes_p = {}
    for p, ls in dict(j_c1np=['j_c1np'], mm2a=['mm2a_0', 'mm2a_1', 'mm2a_2'], jnp_c1=['jnp_c1'], c2b=['e180_400', 'rest_0', 'rest_1', 'rest_2']).items():
        rows = []
        for l in ls:
            F = FL[l]
            lm = F.groupby('molecule_id').lib.max()
            t3 = order_ranks(F, lib_score(F))
            mids = lm.index
            rows.append(pd.DataFrame(dict(lmax=lm.values, L1=pd.Series(t3).reindex(mids).fillna(0).values == 1)))
        Z = pd.concat(rows); Z['b'] = pd.cut(Z.lmax, BINS, labels=LBL)
        lanes_p[p] = {str(b): dict(n=int(len(g)), p_lib1=float(g.L1.mean())) for b, g in Z.groupby('b', observed=True)}
    out['train_prior'] = prior
    out['lane_prior'] = lanes_p
    json.dump(out, open(os.path.join(EV, 'an.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('an.json を書いた')


if __name__ == '__main__':
    main()
