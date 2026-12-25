"""PROP-102 段 1: fragnet の表 (sets.pkl・countsA.npz・stageA.npz・featB.npz・stageB.txt) を自前で作る (.venv_fwd = numba・lightgbm 4.7・rdkit 2025.3.6 = engine 1 の推論と同じ、CPU)。

Ahmed の学習コード (res_fragnet.py) は無いので、fe_v4/fams/fragnet.py の docstring (DECISION LOG) の手順を同じファイルの関数
(enum_frags・match_frags・frag_fields・chain_keys・agg_cands・stageB_features・save_stageA) で組み直す:
  sets   : seed 0、学習の構造 32,000 × library spectrum 1 本 (NP libs ×2・timsTOF ×2 の抽出重み)、decoy = 同じ式 ≤15 (train 由来, pool src 1/3)
           + ≤15 (COCONUT, src 2)、別の式 ±10 ppm ≤3 + 3。part A / B / V = 16,144 / 12,751 / 3,105 の割合 (構造単位)
  countA : part A で鎖 (CHAINS 全部) の各段の key × match class の数。正解 = 重み 1、decoy = 同じ式のものだけ、src を 50/50 に重み直す
           (--dw src50、Ahmed の sets で countsA を再現する形を較正で決めた)
  stageA : save_stageA (鎖 A・H、alpha 80 = Ahmed が V で選んだもの、ここでは選び直さない)
  featB  : part B・V の集合ごとに stage A の集約 (19) → stageB_features (31)
  fitB   : LightGBM lambdarank (stageB.txt の parameters 節と同じ: leaves 15・min leaf 200・lr .03・300 rounds・bagging .8・ff .7・l2 1・seed 0)
rec_* (pool の record 表) はラベルを使わない決定的な変換なので Ahmed のものを使い、--step reccheck で mol_record から作り直した値と一致を確かめる。
--sets ahmed は Ahmed の sets.pkl をそのまま使う (builder の検証: countsA・featB・stageB を Ahmed と照合する)。
--ver full : 全 train (np-examples を含む) / jh : J ∪ H ∪ 読む panel の正解の key (p102_s1_keys.py の exclude_keys) を正解・decoy の両方から除く
出力: data/processed/p102/tables/<ver>/res/fragnet/ (git 外、推論コードと同じ path 構成。rec_* は Ahmed の実体への symlink)
usage: scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s1_fragnet.py --ver full --step all
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
CODE = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
sys.path[:0] = [CODE, os.path.join(CODE, 'fe_v4')]          # Ahmed の casmi パッケージ (repo の src/casmi は入れない)
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(MAIN, 'processed/p102/s1/numba_cache'))
from fams import fragnet as fn  # noqa: E402

AHMED_RES = os.path.join(CODE, 'fe_v4/res/fragnet')
V2 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v2-pool')
SPEC = os.path.join(MAIN, 'processed/p042/local/mb116/kroot/kaggle/working/work')
S1 = os.path.join(MAIN, 'processed/p102/s1')
# PROP-103 段 2: pool・res・表の出力先を env で替えられる (既定は不変)。P103_POOL = pool_meta の dir、P103_FNRES = fragnet の rec_* の dir、
# P103_S1 = pool_mkeys・exclude_keys・pool_skel の dir、P103_TAB = 表の出力の根 (既定 processed/p102/tables)
V2 = os.environ.get('P103_POOL', V2)
AHMED_RES_ORIG = AHMED_RES
AHMED_RES = os.environ.get('P103_FNRES', AHMED_RES)
S1 = os.environ.get('P103_S1', S1)
TABROOT = os.environ.get('P103_TAB', os.path.join(MAIN, 'processed/p102/tables'))

NP_LIBS = (2, 3, 4, 5, 6, 7, 10)
N_SETS, PART_P = 32000, (16144 / 32000, (16144 + 12751) / 32000)
LGB_PARAMS = dict(objective='lambdarank', learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, num_threads=4, seed=0,
                  deterministic=True, force_row_wise=True, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.7,
                  lambda_l2=1.0, lambdarank_truncation_level=30, label_gain=[0, 1], verbosity=-1)
N_ROUNDS = 300
G = {}


def out_dir(ver, sets_src, seed=0):
    d = os.path.join(TABROOT, (ver if sets_src == 'own' else f'{ver}_ahmedsets') + (f'_s{seed}' if seed else ''), 'res/fragnet')
    os.makedirs(d, exist_ok=True)
    return d


def load_common():
    if G:
        return
    pm = pd.read_parquet(os.path.join(V2, 'pool_meta.parquet'), columns=['smiles', 'formula', 'mass', 'src', 'train_sid'])
    G['smiles'] = pm.smiles.astype(str).values
    G['formula'] = pm.formula.astype(str).values
    G['mass'] = pm.mass.values.astype(np.float64)
    G['src'] = pm.src.values.astype(np.int8)
    G['train_sid'] = pm.train_sid.values.astype(np.int64)
    G['rec'] = fn.PoolRecords(G['smiles'], path=AHMED_RES)
    G['off'] = np.load(os.path.join(SPEC, 'spec_off.npy'), mmap_mode='r')
    G['mz'] = np.load(os.path.join(SPEC, 'spec_mz.npy'), mmap_mode='r')
    G['it'] = np.load(os.path.join(SPEC, 'spec_it.npy'), mmap_mode='r')
    G['meta'] = pd.read_parquet(os.path.join(SPEC, 'spec_meta.parquet'),
                                columns=['adduct', 'precursor_mz', 'ce_mean', 'sid', 'lib', 'instr', 'mode', 'n_clean'])
    f = os.path.join(S1, 'pool_mkeys.npy')
    G['pkey'] = np.load(f) if os.path.exists(f) else None     # sets を作るときだけ要る (p102_s1_keys.py)
    assert G['pkey'] is None or len(G['pkey']) == len(G['smiles'])


def spec_dict(i):
    m = G['meta']
    a, b = int(G['off'][i]), int(G['off'][i + 1])
    return dict(mz=np.asarray(G['mz'][a:b], np.float64), it=np.asarray(G['it'][a:b], np.float64), adduct=str(m.adduct.iat[i]),
                prec=float(m.precursor_mz.iat[i]), mode=int(m['mode'].iat[i]), ce=float(m.ce_mean.iat[i]))


# ------------------------------------------------------------------------------------------------ sets
def build_sets(ver, seed=0):
    load_common()
    rng = np.random.default_rng(seed)
    X = set(pd.read_parquet(os.path.join(S1, 'exclude_keys.parquet')).metric_key) if ver == 'jh' else set()
    pkey = G['pkey']; src = G['src']; ok = np.asarray(G['rec'].ok)
    assert pkey is not None, 'pool_mkeys.npy が無い (p102_s1_keys.py を先に)'
    bad = np.isin(pkey, list(X)) if X else np.zeros(len(pkey), bool)
    m = G['meta']
    sid2pid = {int(s): p for p, s in enumerate(G['train_sid']) if s >= 0}
    spec_sid = m.sid.values.astype(np.int64)
    good_spec = (spec_sid >= 0) & (m.n_clean.values > 0)
    rxp = os.path.join(S1, 'row_excl.npy')  # PROP-134 up1: 行の単位の除外 (roles_v1 の spectra.excl、SPEC の行 = train の行)
    if os.path.exists(rxp):
        rx = np.load(rxp)
        assert len(rx) == len(m) and ver == 'jh', (len(rx), len(m), ver)
        n0 = int(good_spec.sum()); good_spec &= ~rx
        print(f'[sets {ver}] 行の除外 {n0 - int(good_spec.sum()):,} 本 ({rxp})', flush=True)
    o = np.argsort(spec_sid, kind='stable')
    ss = spec_sid[o]
    u, st = np.unique(ss, return_index=True)
    en = np.r_[st[1:], len(ss)]
    sid_specs = {int(s): o[a:b] for s, a, b in zip(u, st, en) if s >= 0}
    elig = []
    for s, p in sid2pid.items():
        if ok[p] != 1 or bad[p] or pkey[p] == '' or s not in sid_specs:
            continue
        sp = sid_specs[s]; sp = sp[good_spec[sp]]
        if len(sp):
            elig.append(s)
    elig = np.array(sorted(elig), np.int64)
    print(f'[sets {ver}] 対象の構造 {len(elig):,} (除く key {len(X):,})', flush=True)
    dec_ok = (ok != 0) & ~bad & (pkey != '')
    # 式ごとの pool 行 / 質量順
    by_f = pd.Series(np.arange(len(pkey))[dec_ok]).groupby(G['formula'][dec_ok]).apply(np.array).to_dict()
    mo = np.flatnonzero(dec_ok)[np.argsort(G['mass'][dec_ok], kind='stable')]
    msort = G['mass'][mo]
    pick = rng.choice(len(elig), N_SETS, replace=False)
    sets = []
    lib = m.lib.values; instr = m.instr.values
    for j in pick:
        s = int(elig[j]); p = sid2pid[s]
        sp = sid_specs[s]; sp = sp[good_spec[sp]]
        w = np.where(np.isin(lib[sp], NP_LIBS), 2.0, 1.0) * np.where(instr[sp] == 0, 2.0, 1.0)
        spec = int(rng.choice(sp, p=w / w.sum()))
        tk = pkey[p]; f = G['formula'][p]; M = G['mass'][p]
        same = by_f.get(f, np.zeros(0, np.int64))
        same = same[pkey[same] != tk]
        lo, hi = np.searchsorted(msort, M * (1 - 10e-6)), np.searchsorted(msort, M * (1 + 10e-6), side='right')
        oth = mo[lo:hi]
        oth = oth[(G['formula'][oth] != f) & (pkey[oth] != tk)]
        dec = []
        for cand, k in ((same, 15), (oth, 3)):
            for grp in (cand[src[cand] != 2], cand[src[cand] == 2]):
                if len(grp):
                    dec.append(rng.choice(grp, min(k, len(grp)), replace=False))
        dec = np.unique(np.concatenate(dec)) if dec else np.zeros(0, np.int64)
        if len(dec) == 0:
            continue
        r = rng.random()
        part = 'A' if r < PART_P[0] else ('B' if r < PART_P[1] else 'V')
        sets.append(dict(sid=s, spec=spec, pid=int(p), dec=dec.astype(np.int64), dsrc=src[dec].astype(np.int8), part=part))
    # jh: 学習集合 (正解・decoy) に除く key が 0
    if X:
        allk = set(pkey[[x['pid'] for x in sets]]) | set(pkey[np.concatenate([x['dec'] for x in sets])])
        assert not (allk & X), len(allk & X)
        if os.path.exists(rxp):  # PROP-134: 封印の器 (使う spectrum の行・正解と decoy の key)
            import importlib.util as _iu  # Ahmed の casmi と名前が衝突するので本 repo の casmi.roles は file から読む
            _sp = _iu.spec_from_file_location('p134_roles', os.path.join(ROOT, 'src/casmi/roles.py'))
            R = _iu.module_from_spec(_sp); _sp.loader.exec_module(R)
            R.assert_upstream_sealed(rows=[x['spec'] for x in sets], keys=allk, where='p102_s1_fragnet')
    print(f'[sets {ver}] {len(sets):,} 集合 (decoy 0 で落ちた {N_SETS - len(sets)})、part',
          pd.Series([x['part'] for x in sets]).value_counts().to_dict(), flush=True)
    return sets


# ------------------------------------------------------------------------------------------------ per-set work
def _set_frags(x):
    pk = fn.peaks_of([spec_dict(x['spec'])])
    if pk is None:
        return None
    pids = [x['pid']] + [int(d) for d in x['dec']]
    recs = [G['rec'].get(p) for p in pids]
    pc = fn.prep_cands(recs, pk)
    return pk, pc, recs


def _count_chunk(chunk):
    """part A の集合の束 → {(chain, level, 'T'|'D1'|'D2'|'D3'): (keys, counts (n, NC))} (decoy は pool src 別に分けて返す)。"""
    acc = {}
    nrow = dict(T=0, D1=0, D2=0, D3=0, skip=0)
    for x in chunk:
        r = _set_frags(x)
        if r is None:
            nrow['skip'] += 1
            continue
        pk, pc, recs = r
        coff = pc['coff']; cls = pc['cls'][:, 0].astype(np.int64)
        lab = np.empty(len(cls), object)
        same = G['formula'][x['dec']] == G['formula'][x['pid']]       # stage A は同じ式の decoy だけ (StageA の docstring、較正で確認)
        for c in range(pc['n']):
            lab[coff[c]:coff[c + 1]] = 'T' if c == 0 else (f'D{int(x["dsrc"][c - 1])}' if same[c - 1] else 'X')
        obs = cls >= 0
        fd = fn.frag_fields(pc['cat'], pc['M'], pk['mode'][0], pk['ce'][0])
        for g in ('T', 'D1', 'D2', 'D3'):
            sel = obs & (lab == g)
            nrow[g] += int(sel.sum())
            if not sel.any():
                continue
            for cn, chain in fn.CHAINS.items():
                ks = fn.chain_keys({k: v[sel] for k, v in fd.items()}, chain)
                for li, k in enumerate(ks):
                    acc.setdefault((cn, li, g), []).append(k * fn.NC + cls[sel])
    out = {}
    for kk, lst in acc.items():
        code = np.concatenate(lst)
        u, cnt = np.unique(code, return_counts=True)
        out[kk] = (u, cnt)
    return out, nrow


def _merge_counts(parts):
    tot = {}
    for out, _ in parts:
        for kk, (u, c) in out.items():
            tot.setdefault(kk, []).append((u, c))
    res = {}
    for kk, lst in tot.items():
        u = np.concatenate([a for a, _ in lst]); c = np.concatenate([b for _, b in lst])
        uu, inv = np.unique(u, return_inverse=True)
        cc = np.bincount(inv, weights=c)
        keys = uu // fn.NC; cl = uu % fn.NC
        k2, inv2 = np.unique(keys, return_inverse=True)
        M = np.zeros((len(k2), fn.NC)); np.add.at(M, (inv2, cl), cc)
        res[kk] = (k2, M)
    nrow = {}
    for _, n in parts:
        for k, v in n.items():
            nrow[k] = nrow.get(k, 0) + v
    return res, nrow


def decoy_weights(sets, dw):
    """同じ式の decoy の pool src 別の重み。src50 = train 由来 (src 1・3) と COCONUT (src 2) を part A の同じ式の decoy の本数で 50/50 に
    (合計の本数は保つ)。Ahmed の sets で countsA の D を最大差 28 (/3,338 万) で再現した形 (較正: 他の 10 通りは相対 L1 ≥ 0.005)。"""
    if dw == 'none':
        return {1: 1.0, 2: 1.0, 3: 1.0}
    d = np.concatenate([x['dsrc'][G['formula'][x['dec']] == G['formula'][x['pid']]] for x in sets if x['part'] == 'A'])
    n_tr = float(np.isin(d, (1, 3)).sum()); n_co = float((d == 2).sum()); n = n_tr + n_co
    if dw == 'src50':
        return {1: 0.5 * n / n_tr, 3: 0.5 * n / n_tr, 2: 0.5 * n / n_co}
    if dw == 'src50b':                       # src 3 を COCONUT 側に数える
        n_tr = float((d == 1).sum()); n_co = float(np.isin(d, (2, 3)).sum())
        return {1: 0.5 * n / n_tr, 3: 0.5 * n / n_co, 2: 0.5 * n / n_co}
    raise ValueError(dw)


def counts_npz(res, w):
    z = {}
    for cn, chain in fn.CHAINS.items():
        for li in range(len(chain)):
            kT, cT = res.get((cn, li, 'T'), (np.zeros(0, np.int64), np.zeros((0, fn.NC))))
            z[f'{cn}_{li}_T_k'] = kT.astype(np.int64); z[f'{cn}_{li}_T_c'] = cT.astype(np.float64)
            ks = [res[(cn, li, g)] for g in ('D1', 'D2', 'D3') if (cn, li, g) in res]
            gs = [int(g[1]) for g in ('D1', 'D2', 'D3') if (cn, li, g) in res]
            allk = np.unique(np.concatenate([k for k, _ in ks]))
            M = np.zeros((len(allk), fn.NC))
            for (k, c), g in zip(ks, gs):
                M[np.searchsorted(allk, k)] += w[g] * c
            z[f'{cn}_{li}_D_k'] = allk.astype(np.int64); z[f'{cn}_{li}_D_c'] = M
    return z


def _featB_chunk(args):
    chunk, idx = args
    A = G['stageA']
    rows = []
    for x, si in zip(chunk, idx):
        r = _set_frags(x)
        if r is None:
            continue
        pk, pc, recs = r
        agg = fn.agg_cands(A, pc, pk)[:, 0, :]
        n = pc['n']
        same = np.r_[True, G['formula'][x['dec']] == G['formula'][x['pid']]]
        rows.append(dict(set=np.full(n, si), part=np.full(n, x['part']), y=np.r_[1.0, np.zeros(n - 1)], same=same,
                         dsrc=np.r_[0, x['dsrc']].astype(np.int8), mode=np.full(n, int(pk['mode'][0])),
                         lib=np.full(n, int(G['meta'].lib.iat[x['spec']])), agg_AH80=agg.astype(np.float32)))
    return rows


def _chunks(lst, k):
    return [lst[i:i + k] for i in range(0, len(lst), k)]


def stageB_X(featB):
    s = featB['set']; agg = featB['agg_AH80']
    b = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]); e = np.r_[b[1:], len(s)]
    X = np.concatenate([fn.stageB_features(agg[a:c]) for a, c in zip(b, e)])
    return X.astype(np.float32), e - b


def fit_stageB(featB, out_path):
    import lightgbm as lgb
    X, grp = stageB_X(featB)
    part = featB['part']; y = featB['y']
    s = featB['set']; b = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    gpart = part[b]
    tr = part == 'B'; va = part == 'V'
    dtr = lgb.Dataset(X[tr], y[tr], group=grp[gpart == 'B'], feature_name=list(fn.BNAMES), free_raw_data=False)
    bst = lgb.train(LGB_PARAMS, dtr, num_boost_round=N_ROUNDS)
    bst.save_model(out_path)
    return bst, within_mrr(bst.predict(X[va], num_threads=4), y[va], grp[gpart == 'V'])


def within_mrr(sc, y, grp):
    """集合 (truth + decoy) 内の正解の逆順位の平均 (同点は平均順位)。"""
    out = []; a = 0
    for n in grp:
        x = sc[a:a + n]; t = int(np.flatnonzero(y[a:a + n] == 1)[0])
        rk = 1 + (x > x[t]).sum() + 0.5 * ((x == x[t]).sum() - 1)
        out.append(1.0 / rk); a += n
    return float(np.mean(out))


def rec_check(n=2000, seed=1):
    load_common()
    rng = np.random.default_rng(seed)
    ok = np.asarray(G['rec'].ok)
    pids = rng.choice(np.flatnonzero(ok == 1), n, replace=False)
    bad = 0
    for p in pids:
        r = fn.mol_record(G['smiles'][p])
        o, A, B = fn.pack_record(r)
        a0, a1 = int(G['rec'].aoff[p]), int(G['rec'].aoff[p + 1]); b0, b1 = int(G['rec'].boff[p]), int(G['rec'].boff[p + 1])
        if o != 1 or not np.array_equal(A, np.asarray(G['rec'].atom[a0:a1])) or not np.array_equal(B, np.asarray(G['rec'].bond[b0:b1])):
            bad += 1
    return dict(n=int(n), mismatch=int(bad), ok_share=round(float((ok == 1).mean()), 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ver', choices=['full', 'jh'], required=True)
    ap.add_argument('--sets', choices=['own', 'ahmed'], default='own')
    ap.add_argument('--step', default='all')            # sets,countA,featB,fitB / all / reccheck
    ap.add_argument('--dw', default='src50')
    ap.add_argument('--seed', type=int, default=0, help='sets の抽出の seed (0 以外は抽出の揺れの床、版名に _s<seed>)')
    a = ap.parse_args()
    t0 = time.time()
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
    load_common()
    od = out_dir(a.ver, a.sets, a.seed)
    log = {}
    lp = os.path.join(od, 'build_log.json')
    if os.path.exists(lp):
        log = json.load(open(lp))
    steps = ['sets', 'countA', 'featB', 'fitB'] if a.step == 'all' else a.step.split(',')
    if 'reccheck' in steps:
        log['reccheck'] = rec_check(); print('reccheck', log['reccheck'], flush=True)
    sp = os.path.join(od, 'sets.pkl')
    if 'sets' in steps:
        if a.sets == 'ahmed':
            assert a.ver == 'full'
            sets = pickle.load(open(os.path.join(AHMED_RES_ORIG, 'sets.pkl'), 'rb'))
        else:
            sets = build_sets(a.ver, a.seed)
        pickle.dump(sets, open(sp, 'wb'))
        log['sets'] = dict(n=len(sets), part=pd.Series([x['part'] for x in sets]).value_counts().to_dict(),
                           dec_mean=float(np.mean([len(x['dec']) for x in sets])), secs=round(time.time() - t0))
    sets = pickle.load(open(sp, 'rb'))
    if 'countA' in steps:
        A_sets = [x for x in sets if x['part'] == 'A']
        with Pool(nw) as p:
            parts = list(p.imap_unordered(_count_chunk, _chunks(A_sets, 200)))
        res, nrow = _merge_counts(parts)
        pickle.dump((res, nrow), open(os.path.join(od, 'countsA_bysrc.pkl'), 'wb'))
        w = decoy_weights(sets, a.dw)
        z = counts_npz(res, w)
        np.savez(os.path.join(od, 'countsA.npz'), **z)
        log['countA'] = dict(nrow=nrow, dw=a.dw, w={str(k): v for k, v in w.items()}, secs=round(time.time() - t0))
        print('countA', log['countA'], flush=True)
    if 'stageA' in steps or 'countA' in steps or 'featB' in steps:
        z = dict(np.load(os.path.join(od, 'countsA.npz')))
        G['stageA'] = fn.save_stageA(os.path.join(od, 'stageA.npz'), z)
    if 'featB' in steps:
        G['stageA'] = fn.StageA(os.path.join(od, 'stageA.npz'))
        idx = [i for i, x in enumerate(sets) if x['part'] in ('B', 'V')]
        BV = [sets[i] for i in idx]
        jobs = list(zip(_chunks(BV, 200), _chunks(idx, 200)))
        with Pool(nw) as p:
            rows = [r for part in p.imap(_featB_chunk, jobs) for r in part]
        fb = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        np.savez(os.path.join(od, 'featB.npz'), **fb)
        log['featB'] = dict(rows=int(len(fb['y'])), sets=int(fb['y'].sum()), secs=round(time.time() - t0))
        print('featB', log['featB'], flush=True)
    if 'fitB' in steps:
        fb = dict(np.load(os.path.join(od, 'featB.npz')))
        bst, mrr = fit_stageB(fb, os.path.join(od, 'stageB.txt'))
        log['fitB'] = dict(V_within_mrr=round(mrr, 4), secs=round(time.time() - t0))
        print('fitB', log['fitB'], flush=True)
    # 推論コードが読む rec_* は Ahmed の実体 (ラベルを使わない決定的な変換、reccheck で一致を確かめる)
    for f in ('rec_ok.npy', 'rec_aoff.npy', 'rec_atom.npy', 'rec_boff.npy', 'rec_bond.npy'):
        d = os.path.join(od, f)
        if not os.path.lexists(d):
            os.symlink(os.path.realpath(os.path.join(AHMED_RES, f)), d)
    json.dump(log, open(lp, 'w'), indent=1, ensure_ascii=False, default=str)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
