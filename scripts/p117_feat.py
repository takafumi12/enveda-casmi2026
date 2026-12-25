"""PROP-117 関門 g1 (`p117-g0`) の worker: PROP-116 の R0 の worker (scripts/p116_r0.py) を拡張し、候補 (metric key 単位) ごとの特徴の表を書き出す。

p116_r0.probe と同じ候補・同じ順位 (r_R0・r_R0_pool・truth_pc_pos・pc_keys は同じコード) に加えて:
  候補の表 (key ごと): fz・pop (PC の entry の知名度の最大、無ければ NaN)・from_pc・lib (cos の最大、床なし、参照なしは 0)・
    nq03・nq07 (cos ≥ 0.3・≥ 0.7 で当たった query spectrum の数)・nref (窓の中の参照の spectrum の数、上限 10)・
    由来の旗 f_coco (pool の COCONUT の部分)・f_train (pool の train の部分、抜き方の後)・f_lib (library に参照あり、抜き方の後)・
    f_e2 (e2 の DB の coco・bio・pcl)・y (正解の key)
  抜き方 (論点 4、J 系と H で同じ関数): drop = J の key ∪ own (問いの正解の key、H だけ)。pool の train だけの行・e2 の train の行・
    library の spectrum から drop を抜く。readd (J-c1 と H の class 1 の模擬) は own の train の部分の旗と、指定の library の行 (≤ 10) を戻す
lane: 既存 (j_e180・j_np・mm2a_*・mb32・e180_400・rest_*・jnp_c1) + j_alt (Q の z、J の除き) + j_c1 (J-np・J-e180 の問いと z、
      library に jc1_reference の in_cap10 の行を戻す) + h (class 2 の模擬) + h_c1 (class 1 の模擬: 問いと別の library の自分の spectrum を ≤ 10 本)
出力: data/processed/p117/feat/<lane>.parquet (候補の表、git 外) と data/processed/p117/feat/<lane>.jsonl (分子ごとの要約 = p116 の形 + 正解の旗)
usage: CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_fwd/bin/python scripts/p117_feat.py --lanes h,h_c1,... [--max 20 --tag smoke]
"""
import argparse, json, os, sys, time, zlib

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import p116_r0 as R  # noqa: E402  (init・e2_table・j_keys・_skel・_win・定数を共用)

PR = R.PR
OUT = os.path.join(PR, 'p117/feat')
J_LANES = {'j_e180': 'J-e180', 'j_np': 'J-np', 'j_alt': 'J-alt'}
NREF_CAP = 10
C1_CAP = 10
_W = R._W
SKIP_ZERO_Z = {}
SKIP_C1_MASS = {}   # h_c1: 戻す参照が library の窓に入らず外した (または一部の行を外した) 分子
C1_DEDUP = {'mode': None, 'draws': None, 'x': False}   # PROP-122 (--c1-dedup rc|r95): h_c1 の戻す参照を p122_k1 の写しを除いた抽出に替える
SKIP_C1_COPY = {}   # PROP-122: 写しでない候補が 0 本で h_c1′ から外した分子
# PROP-134 段 2 (c) (--up1): up1 の世界 = 上流 (Q・own D・fragnet) が学んだ train − roles_v1 の外す行 (excl ≠ '') と同じ library・pool。
#   J の除き (J の key) を roles_v1 の excl_keys に置き換え、library から excl ≠ '' の行 (構造ごと・問いだけの問いと写し) を全 lane で隠す。
#   z は p134/qz の Q_up1 (2 seed の平均)。lane: h (class 2 の模擬は今のまま)・ev1 (C1 = 問いだけ: own を抜かず問いと写しの行だけ隠す、
#   C2 = 構造ごと: own を抜く)・mm2a_0〜2・mb32・e180_400・e180_rest1172 (守り: up1 の library・pool で、own なし)
UP1 = {'on': False}
QZ134 = os.path.join(PR, 'p134/qz')
UP1_LANES = ('h', 'h_c1', 'ev1', 'mm2a_0', 'mm2a_1', 'mm2a_2', 'mb32', 'e180_400', 'e180_rest1172', 'hx', 'rm')
# PROP-133 (--up1 --lanes hx): HOLDX と enveda-180 の試す問い (scripts/p133/t_hx_panel.py の p133/hx/panel、z は p133/qz/hx_up1.npz)。
#   meta.hide == 'h' (c2a・c2b・e180c2b) = ev1 の struct と同じ class 2 の模擬 (own = {key} ∪ score_key を抜く)、
#   'h_c1' (c1q・c1s・e180c1) = h_c1 と同じ class 1 の模擬 (own = readd_keys = {key}、戻す参照 = meta.readd_rows (写しを除き済み、cap なし)、r95x)
HX = os.path.join(PR, os.environ.get('P117_HX_PANEL', 'p133/hx/panel')); QZ133 = os.path.join(PR, 'p133/qz')
HX_QZ = os.environ.get('P117_HX_QZ', 'hx_up1.npz')   # PROP-133 の単位の選び直し: 足す問いだけの panel (p133/hx2/panel_add) と z (hx_add_up1.npz)
HX_KINDS = ('c1q', 'c1s', 'c2a', 'c2b', 'e180c1', 'e180c2b')
# PROP-147 段 3 (--up1 --lanes rm): R_m の模擬の群 (scripts/p147/rm_panel.py の p147/rm/panel、z は p147/rm/qz/rm_up1.npz)。hide の意味は hx と同じ
#   (h = class 2 の模擬、h_c1 = class 1 の模擬で readd_rows を戻す)。rm の C1 は key が必ず up1 の除き J に居る (c1q の例外なし)
RM_KINDS = ('rmc1n', 'rmc1e', 'rmc2an', 'rmc2bn', 'rmc2be')
XLANE = {'hx': (HX, QZ133, HX_QZ, HX_KINDS),
         'rm': (os.path.join(PR, os.environ.get('P147_RM_ROOT', 'p147/rm'), 'panel'), os.path.join(PR, os.environ.get('P147_RM_ROOT', 'p147/rm'), 'qz'),
                'rm_up1.npz', RM_KINDS)}   # P147_RM_ROOT = smoke の根 (p147/rm/smoke、scripts/p147/rm_chain.sh)


# PROP-140 G0-3 (--alt-z): 窓 (entry の集合・korder・PC の選び) は今の z のまま、key の代表の entry (今の z で kbest を出した entry) の
#   fz だけ別の z で計算し直した列 fz__<name>・rank_fz__<name> (rank は別の z の fz の順) を足す。z は qz_single の npz (2 seed の平均)。
#   main は腕ごとに fz・rank_fz を差し替えた表を <out>/alt_<name>/<lane>.parquet に書く (jsonl・meta は共通の 1 つ)
ALT_Z = {}   # name → パスの型 ({set} = ev1 / h、{seed} = 7 / 17)


def alt_z_of(lane):
    if not ALT_Z:
        return {}
    st = {'ev1': 'ev1', 'h': 'h', 'h_c1': 'h'}.get(lane)
    if st is None and UP1['on'] and lane in UP1_LANES and lane not in XLANE:   # PROP-140 段 1: 守りの lane も (z の npz は lane の名)
        st = lane
    assert st, ('--alt-z は ev1・h・h_c1・守りの lane だけ', lane)
    out = {}
    for name, pat in ALT_Z.items():
        if '{seed}' not in pat:                           # PROP-140 段 1 (τ_Q): 1 seed の z をそのまま
            z1 = np.load(os.path.join(PR, pat.format(set=st)))
            out[name] = dict(zip(z1['molecule_id'].astype(str), z1['z']))
            continue
        zs = [np.load(os.path.join(PR, pat.format(set=st, seed=sd))) for sd in (7, 17)]
        assert (zs[0]['molecule_id'] == zs[1]['molecule_id']).all(), (name, lane)
        out[name] = dict(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))
    return out


def with_alt(lane, tk):
    """PROP-140 段 1: 守りの lane の task (lane, mid, nm, z, truth, qs, isJ, sp) の sp に別の z を足す"""
    AZ = alt_z_of(lane)
    if not AZ:
        return tk
    out = []
    for t in tk:
        za = {nm: d_.get(str(t[1])) for nm, d_ in AZ.items()}
        assert all(v is not None and np.isfinite(v).all() and np.abs(v).sum() > 0 for v in za.values()), (lane, t[1], '別の z が無い・全 0')
        out.append(t[:7] + (dict(t[7], alt_z={nm: v.astype(np.float32) for nm, v in za.items()}),))
    return out


def up1_patch():
    """R.init の後に J の除きを up1 の除きへ差し替える (init の pool_dropJ・pool_keys_J・e2_dropJ・lib_exJ と同じ式)"""
    import pandas as pd
    RV = os.path.join(PR, 'splits/roles_v1')
    EK = set(pd.read_parquet(os.path.join(RV, 'excl_keys.parquet')).key.astype(str))
    sp = pd.read_parquet(os.path.join(RV, 'spectra.parquet'), columns=['row', 'group_id', 'excl'])
    lk = _W['lib_key']
    assert len(lk) == len(sp) and (sp.row.values == np.arange(len(sp))).all(), ('library の行 = train の行でない', len(lk), len(sp))
    st = pd.read_parquet(os.path.join(RV, 'structs.parquet'), columns=['group_id', 'key'])
    gk = dict(zip(st.group_id, st.key))
    rs = np.random.default_rng(134).choice(len(sp), 20000, replace=False)
    kk = [gk.get(int(g)) for g in sp.group_id.values[rs]]
    ok = [k is not None and k == lk[i] for k, i in zip(kk, rs) if k is not None]
    assert len(ok) > 10000 and np.mean(ok) > 0.98, ('library の key と台帳の key が合わない', len(ok), float(np.mean(ok)) if ok else None)
    _W['J'] = EK
    pk = _W['pool_key']
    pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'mass', 'src']).sort_values('mass', kind='mergesort').reset_index(drop=True)
    assert (pm.key.values == pk).all()
    _W['pool_dropJ'] = ((pm.src.values == 1) & pm.key.isin(EK).values)
    _W['pool_keys_J'] = set(pm.key.values[~_W['pool_dropJ']].tolist())
    _W['e2_dropJ'] = ((_W['e2_part'] == 'train') & pd.Series(_W['e2_key']).isin(EK).values)
    exr = (sp.excl.values != '')
    _W['lib_exJ'] = np.isin(lk, list(EK)) | exr
    UP1['stats'] = dict(n_excl_keys=len(EK), lib_hidden=int(_W['lib_exJ'].sum()), lib_hidden_rows_excl=int(exr.sum()),
                        lib_hidden_by_key_only=int((_W['lib_exJ'] & ~exr).sum()), pool_drop=int(_W['pool_dropJ'].sum()),
                        e2_drop=int(_W['e2_dropJ'].sum()), lib_key_check=[len(ok), float(np.mean(ok))])
    _W['excl_row'] = exr
    print('[p117 feat] up1 の除き', json.dumps(UP1['stats']), flush=True)


def init(nw, need_rows):
    import pandas as pd
    R.init(nw)
    pm = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['key', 'src'])
    km = {}
    for k, s in zip(pm.key.values, pm.src.values):
        b = (1 if s in (1, 3) else 0) | (2 if s in (2, 3) else 0) | (4 if s == 4 else 0)
        km[k] = km.get(k, 0) | b
    _W['pool_mask'] = km
    pm2 = pd.read_parquet(os.path.join(R.POOL, 'pool_meta.parquet'), columns=['mass', 'src']).sort_values('mass', kind='mergesort')
    _W['pool_src_sorted'] = pm2.src.values.astype(np.int8)
    E2p = {}
    for k, p in zip(_W['e2_key'], _W['e2_part']):
        if p != 'train':
            E2p[k] = 1
    _W['e2_nontrain'] = E2p
    if need_rows:                                       # H・J-c1: key → library の行 (own を抜く・戻す)
        lk = pd.Series(_W['lib_key'])
        _W['rows_of'] = {k: np.asarray(ix) for k, ix in lk.groupby(lk.values).indices.items()}


def probe(task):
    lane, mid, target, z, truths, queries, isJ, spec = task
    own = set(spec.get('own', ())); readd_keys = set(spec.get('readd_keys', ())); readd_rows = spec.get('readd_rows')
    J = _W['J']
    T = {}; t0 = time.time()
    pc = _W['pc']; W = pc._W
    chem = W['chem']; Chem = W['Chem']; gen = W['ecfp4']; bits = W['bits']
    from rdkit.Chem import rdMolHash
    tkeys, tsk = set(), set()
    for s in truths:
        k = chem.score_key(s)
        m = Chem.MolFromSmiles(s)
        if k is not None:
            tkeys.add(k)
        if m is not None:
            tsk.add(R._skel(Chem, rdMolHash, m))
    # H の lane: truth.parquet の key (= library・pool の key の書き方) も正解に数える。worker の score_key (2025.03.6) と
    # 食い違う構造 (11-01 本走の H3 で H_47311: score_key FEFAIBOZOKSLJR vs library VPJCTVQKHIFWKJ) で、戻した library の
    # entry を負例と書かないため。J・p116 の lane は PROP-116 と同じ書き方のまま (H1 の照合を保つ)
    tkeys |= set(k for k in spec.get('tkeys_extra', ()) if k)
    assert tkeys, (lane, mid)

    def dropped_train(k):          # train の部分から抜く key か (J の除き ∪ own、readd は戻す)
        return ((isJ and k in J) or k in own) and k not in readd_keys
    res = dict(lane=lane, molecule_id=mid, target=float(target), truth_keys=sorted(tkeys), isJ=bool(isJ), v4=False)
    smis = pc._window(float(target)); n = len(smis)
    a0 = int(np.searchsorted(W['mass'], float(target) - float(target) * pc.PPM * 1e-6, 'left'))
    res['n_pc_window'] = n
    idx = np.zeros(0, int); pop = np.zeros(0, np.float32)
    if n:
        raw_e = W['raw_e']; z_e = z[W['sel_e']].astype(np.float32)
        ok = np.zeros(n, bool); sc1 = np.full(n, -np.inf, np.float32); CH = 4096
        for c0 in range(0, n, CH):
            c1 = min(n, c0 + CH)
            E = np.zeros((c1 - c0, len(raw_e)), np.float32)
            for i in range(c0, c1):
                m = Chem.MolFromSmiles(smis[i])
                if m is None:
                    continue
                E[i - c0] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
            sc1[c0:c1] = E @ z_e
        sc1[~ok] = -np.inf
        pop = (np.asarray(W['ls'][a0:a0 + n], np.float32) + np.asarray(W['lp'][a0:a0 + n], np.float32))
        n1 = min(pc.PC_N1, int(ok.sum()))
        if n1:
            top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
            pp = np.where(ok, pop, -np.inf); ku = min(pc._POP_UNION, int(ok.sum()))
            idx = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    T['pc_pass1'] = time.time() - t0
    cand_smi, cand_key, cand_src, cand_pci = [], [], [], []
    for i in idx:
        cand_smi.append(smis[int(i)]); cand_key.append(None); cand_src.append(0); cand_pci.append(int(i))
    a, b = R._win(_W['pool_mass'], float(target))
    npool = 0
    for j in range(a, b):
        k = _W['pool_key'][j]
        if _W['pool_src_sorted'][j] == 1 and dropped_train(k):   # isJ だけなら p116 の pool_dropJ と同じ
            continue
        cand_smi.append(_W['pool_smi'][j]); cand_key.append(k); cand_src.append(1); cand_pci.append(-1); npool += 1
    a, b = R._win(_W['e2_mass'], float(target))
    ne2 = 0
    for j in range(a, b):
        k = _W['e2_key'][j]
        if _W['e2_part'][j] == 'train' and dropped_train(k):
            continue
        cand_smi.append(_W['e2_smi'][j]); cand_key.append(k); cand_src.append(2); cand_pci.append(-1); ne2 += 1
    res.update(n_pass2=int(len(idx)), n_pool_win=npool, n_e2_win=ne2)
    # ---- library (key ごとの最大・当たった query の数・参照の本数)
    t1 = time.time()
    L = _W['L']; c = _W['cfg']; spmod = _W['spmod']
    exc = _W['lib_exJ'] if isJ else None
    if own or readd_rows is not None:
        exc = np.zeros(len(_W['lib_key']), bool) if exc is None else exc.copy()
        for k in own:
            if k in _W['rows_of']:
                exc[_W['rows_of'][k]] = True
        if readd_rows is not None and len(readd_rows):
            exc[np.asarray(readd_rows, np.int64)] = False
    def lib_search(exc):
        lib, libref, nq03, nq07, refs, rowmax = {}, set(), {}, {}, {}, {}
        nq = 0
        for (mz, it, mode) in queries:
            qm, qp = L.prep(mz, it, c)
            if len(qm) == 0:
                continue
            nq += 1
            lc = L.window(float(target), c.ppm_win, exc, mode)
            if len(lc) == 0:
                continue
            sc = spmod.search(qm, qp, lc, L.off, L.mz, L.it, c.tol, c.ppm_tol, c.floor, c.topk, c.power, c.ent_weight, 0)
            ks = _W['lib_key'][lc]
            qbest = {}
            for k, v, s_ in zip(ks, sc, lc):
                libref.add(k)
                refs.setdefault(k, set()).add(int(s_))
                if v > rowmax.get(int(s_), -1.0):
                    rowmax[int(s_)] = float(v)
                if v > lib.get(k, 0.0):
                    lib[k] = float(v)
                if v > qbest.get(k, -1.0):
                    qbest[k] = float(v)
            for k, v in qbest.items():
                if v >= 0.3:
                    nq03[k] = nq03.get(k, 0) + 1
                if v >= 0.7:
                    nq07[k] = nq07.get(k, 0) + 1
        return lib, libref, nq03, nq07, refs, rowmax, nq
    lib, libref, nq03, nq07, refs, rowmax, nq = lib_search(exc)
    if spec.get('r95x'):                              # PROP-123 (R95x): 問いと照合 >= 0.95 の正解でない候補の参照も library から除く
        Lc = _W['L']
        bad = sorted(r_ for r_, v in rowmax.items() if v >= 0.95 and _W['lib_key'][r_] not in tkeys)
        res['r95x_rows'] = [[int(r_), int(Lc.lib[r_]), float(rowmax[r_]), str(_W['lib_key'][r_])] for r_ in bad]
        if bad:
            exc = np.zeros(len(_W['lib_key']), bool) if exc is None else exc.copy()
            exc[np.asarray(bad, np.int64)] = True
            lib, libref, nq03, nq07, refs, rowmax, nq = lib_search(exc)
        res['r95x_max_nc'] = max([v for r_, v in rowmax.items() if _W['lib_key'][r_] not in tkeys] or [0.0])
        res['r95x_max_truth'] = max([v for r_, v in rowmax.items() if _W['lib_key'][r_] in tkeys] or [0.0])
        assert res['r95x_max_nc'] < 0.95, (mid, 'R95x の後も正解でない候補に写し')
    res['n_query_used'] = nq
    known = set(k for k in cand_key if k is not None)
    for k in libref:
        if k not in known:
            cand_smi.append(_W['struct_smi'][k]); cand_key.append(k); cand_src.append(3); cand_pci.append(-1)
    T['lib'] = time.time() - t1
    t1 = time.time()
    nc = len(cand_smi)
    fz = np.full(nc, -np.inf); skm = np.zeros(nc, bool)
    zalt = spec.get('alt_z') or {}
    fza = {nm: np.full(nc, -np.inf) for nm in zalt}
    for i, s in enumerate(cand_smi):
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        fb = fp[bits].astype(np.float32)
        fz[i] = float(fb @ z)
        for nm, za in zalt.items():
            fza[nm][i] = float(fb @ za)
        if cand_key[i] is None:
            m = Chem.MolFromSmiles(s)
            if m is not None and R._skel(Chem, rdMolHash, m) in tsk:
                skm[i] = True
    T['fp'] = time.time() - t1
    t1 = time.time()
    keyc = {}

    def key(i):
        if cand_key[i] is not None:
            return cand_key[i]
        if i not in keyc:
            keyc[i] = chem.score_key(cand_smi[i])
        return keyc[i]
    for i in np.where(skm)[0]:
        key(int(i))
    hasfp = np.isfinite(fz)
    tent = [i for i in range(nc) if hasfp[i] and (cand_key[i] in tkeys or (skm[i] and keyc.get(i) in tkeys))]
    res['truth_in_cand'] = bool(tent)
    res['truth_src'] = sorted(set(int(cand_src[i]) for i in tent))
    res['n_cand_entries'] = int(hasfp.sum())
    pmask = _W['pool_mask']

    def in_pool(k):               # p116 の pool_keys_J / pool_keys_all に own の抜きを足したもの
        b = pmask.get(k, 0)
        if b & 6:
            return True
        return bool(b & 1) and not dropped_train(k)
    npc = len(idx)
    pc_keys, pc_smi, pc_S = [], [], []
    if npc:
        fzp = fz[:npc]
        okp = np.isfinite(fzp)
        if okp.any():
            mu, sd = float(fzp[okp].mean()), float(fzp[okp].std())
            S = np.where(okp, (fzp - mu) / (sd + 1e-9) + 0.25 * pop[idx], -np.inf)
            seen = set()
            for j in np.argsort(-S, kind='stable'):
                if not okp[j]:
                    break
                k = key(int(j))
                if k is None or k in seen:
                    continue
                seen.add(k)
                if in_pool(k):
                    continue
                pc_keys.append(k); pc_smi.append(cand_smi[j]); pc_S.append(float(S[j]))
                if len(pc_keys) >= R.K_U:
                    break
    res.update(pc_keys=pc_keys, pc_smi=pc_smi, pc_S=pc_S)
    res['truth_pc_pos'] = next((p + 1 for p, k in enumerate(pc_keys) if k in tkeys), 0)
    order = np.argsort(-fz, kind='stable')
    kbest, korder, kpc, kpop, krep = {}, [], {}, {}, {}
    for j in order:
        if not hasfp[j]:
            break
        if len(korder) >= R.KEY_CAP and cand_key[j] is None and not skm[j]:
            continue
        k = key(int(j))
        if k is None:
            continue
        if cand_src[j] == 0:
            kpc[k] = True
            pv = float(pop[idx[j]]) if j < npc else np.nan
            if not (k in kpop and kpop[k] >= pv):
                kpop[k] = pv
        if k in kbest:
            continue
        if len(korder) >= R.KEY_CAP and cand_key[j] is None and k not in tkeys:
            continue                                     # cap の後の PC は正解の骨格の entry だけ (p116 と同じく正解の位置は分かる)
        kbest[k] = float(fz[j]); korder.append(k); krep[k] = int(j)
    # p116 の korder (cap の後は既知の key だけ) を再現: 正解の骨格の PC の entry は p116 では korder に入らない
    korder116 = [k for k in korder if not (k in tkeys and k not in known and korder.index(k) >= R.KEY_CAP)] \
        if len(korder) > R.KEY_CAP else korder
    capped = int(hasfp.sum()) > 0 and len(korder116) >= R.KEY_CAP
    T['keys'] = time.time() - t1
    res['n_keys'] = len(korder116); res['n_score_key'] = len(keyc)
    rfz = {k: r + 1 for r, k in enumerate(korder116)}
    capfz = kbest[korder116[min(R.KEY_CAP, len(korder116)) - 1]] if korder116 else -np.inf
    for k in rfz:
        if rfz[k] > R.KEY_CAP:
            rfz[k] = R.KEY_CAP + 1
    L07 = {k: v for k, v in lib.items() if v >= 0.7}
    res['L_ref'] = len(libref); res['L_07'] = len(L07); res['L_09'] = sum(v >= 0.9 for v in lib.values())
    res['L_any'] = sum(v > 0 for v in lib.values())
    res['lib_max'] = float(max(lib.values())) if lib else 0.0
    # ---- 候補の表 (korder 全部 = cap までの PC の key ∪ 既知の key ∪ 正解の骨格の entry)
    tab = dict(key=korder, fz=np.array([kbest[k] for k in korder], np.float32),
               pop=np.array([kpop.get(k, np.nan) for k in korder], np.float32),
               from_pc=np.array([kpc.get(k, False) for k in korder], bool),
               lib=np.array([lib.get(k, 0.0) for k in korder], np.float32),
               nq03=np.array([nq03.get(k, 0) for k in korder], np.int8),
               nq07=np.array([nq07.get(k, 0) for k in korder], np.int8),
               nref=np.array([min(NREF_CAP, len(refs.get(k, ()))) for k in korder], np.int8),
               nref_raw=np.array([len(refs.get(k, ())) for k in korder], np.int32),
               f_coco=np.array([bool(pmask.get(k, 0) & 2) for k in korder], bool),
               f_train=np.array([bool(pmask.get(k, 0) & 1) and not dropped_train(k) for k in korder], bool),
               f_lib=np.array([k in libref for k in korder], bool),
               f_e2=np.array([k in _W['e2_nontrain'] for k in korder], bool),
               f_pool=np.array([in_pool(k) for k in korder], bool),
               y=np.array([k in tkeys for k in korder], bool))
    tab['rank_fz'] = np.arange(1, len(korder) + 1, dtype=np.int32)
    for nm in zalt:                                       # PROP-140 G0-3: 代表の entry の fz を別の z で (窓は今の z のまま)
        v = np.array([fza[nm][krep[k]] for k in korder], np.float32)
        assert np.isfinite(v).all(), (mid, nm)
        tab['fz__' + nm] = v
        rk = np.empty(len(v), np.int32); rk[np.argsort(-v, kind='stable')] = np.arange(1, len(v) + 1, dtype=np.int32)
        tab['rank_fz__' + nm] = rk
    ty = tab['y']
    res['truth_flags'] = {f: bool(tab[f][ty].any()) for f in ('f_coco', 'f_train', 'f_lib', 'f_e2', 'f_pool', 'from_pc')} if ty.any() else None
    res['truth_nref_raw'] = int(tab['nref_raw'][ty].max()) if ty.any() else None
    # 健全性 H3 (assert): class 2 の模擬は正解に train・lib の旗なし、class 1 の模擬は両方
    if spec.get('cls') == 2 and ty.any():
        assert not (tab['f_train'][ty].any() or tab['f_lib'][ty].any()), ('H3 class2', lane, mid, res['truth_flags'])
    if spec.get('cls') == 1 and ty.any():   # class 1 は記録して数える (lane の 5% を超えたら main で落とす、集計の c1_truth_missing)
        res['h3_c1_fail'] = not (tab['f_train'][ty].any() and tab['f_lib'][ty].any())
    korder = korder116
    if not tent:
        res['secs'] = time.time() - t0; res['T'] = T
        return res, tab
    tk_hit = set(key(i) for i in tent) & tkeys
    tv = max(fz[i] for i in tent)
    tlib = max([lib.get(k, 0.0) for k in tk_hit] + [0.0])
    res['truth_fz'] = float(tv); res['truth_lib'] = float(tlib)
    others = [k for k in korder if k not in tkeys]
    if capped and capfz >= tv:
        r_t = None
    else:
        r_t = 1 + sum(1 for k in others if kbest[k] >= tv)
    res['r_fz'] = r_t
    rt_eff = r_t if r_t is not None else 10 ** 6

    def lib_rank(D, v):
        return 1 + sum(1 for k, x in D.items() if k not in tkeys and x >= v)

    def ranks_lib(D):
        import bisect
        vals = sorted(D.values(), reverse=True)
        neg = [-x for x in vals]
        return {k: 1 + bisect.bisect_left(neg, -x) for k, x in D.items()}

    def rrf_rank(D):
        rl = ranks_lib(D)
        st = 1.0 / (60 + rt_eff)
        if tk_hit & set(D):
            tl = max(D[k] for k in tk_hit & set(D)); st = 1.0 / (60 + rt_eff) + 1.0 / (60 + lib_rank(D, tl))
        cnt = 0
        for k in set(others) | (set(D) - tkeys):
            s = 1.0 / (60 + rfz.get(k, R.KEY_CAP + 1)) + (1.0 / (60 + rl[k]) if k in D else 0.0)
            if s >= st:
                cnt += 1
        if capped and st <= 1.0 / (61 + R.KEY_CAP):
            return None
        return 1 + cnt
    res['r_R0'] = rrf_rank(L07)
    res['r_V2p'] = rrf_rank({k: v for k, v in lib.items() if v > 0})
    pool_keys = set(k for k in (set(korder) | set(lib)) if in_pool(k))

    def pool_rank(D):
        if not (tk_hit & pool_keys):
            return None
        rl = ranks_lib(D)
        st = 1.0 / (60 + (r_t if r_t is not None else R.KEY_CAP + 1))
        if tk_hit & set(D):
            tl = max(D[k] for k in tk_hit & set(D)); st += 1.0 / (60 + lib_rank(D, tl))
        cnt = 0
        for k in (set(others) | (set(D) - tkeys)) & pool_keys:
            s = 1.0 / (60 + rfz.get(k, R.KEY_CAP + 1)) + (1.0 / (60 + rl[k]) if k in D else 0.0)
            if s >= st:
                cnt += 1
        return 1 + cnt
    res['truth_in_pool'] = bool(tk_hit & pool_keys)
    res['n_pool_keys'] = len(pool_keys)
    res['r_R0_pool'] = pool_rank(L07)
    res['r_V2p_pool'] = pool_rank({k: v for k, v in lib.items() if v > 0})
    res['r_fz_pool'] = None if not res['truth_in_pool'] else 1 + sum(1 for k in others if k in pool_keys and kbest[k] >= tv)
    res['secs'] = time.time() - t0; res['T'] = T
    return res, tab


def _seed(s):
    return zlib.crc32(s.encode()) & 0xffffffff


def lane_tasks(lane, max_n):
    """(lane, mid, target, z, truths, queries, isJ, spec)"""
    import pandas as pd
    from casmi import chem
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
    spec_of = {}
    if lane in J_LANES or lane in ('j_c1', 'j_c1x'):
        if lane == 'j_c1x':                               # PROP-123 段 0b: J-alt の C1 版 (p123_jc1x_count の keep を戻す、j_c1 と同じ型)
            import pickle
            p = pn[pn.panel == 'J-alt']
            dr = pickle.load(open(os.path.join(PR, 'p123/jc1x/draws.pkl'), 'rb'))
            te = pd.read_parquet(os.path.join(PR, 'p096/panels/j_alt/test.parquet'))
            zs = [np.load(os.path.join(PR, f'p096/qz/j_alt_q_s{s}.npz')) for s in (7, 17)]
            assert (zs[0]['molecule_id'] == zs[1]['molecule_id']).all()
            qz = dict(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))
            for m in p.molecule_id.astype(str):
                rr = np.asarray(dr[m]['keep'], np.int64) if m in dr else np.zeros(0, np.int64)
                if not len(rr):
                    continue                              # 写しでない候補が 0 本 (または窓の外) = J-c1x から外す
                rk = set(_W['lib_key'][rr].tolist())
                spec_of[m] = dict(readd_rows=rr, readd_keys=rk, cls=None)
            te = te[te.molecule_id.astype(str).isin(set(spec_of))]
            assert te.molecule_id.astype(str).nunique() == len(spec_of) == 502, (te.molecule_id.nunique(), len(spec_of))
        elif lane == 'j_c1':
            p = pn[pn.panel == 'J-c1']
            ref = pd.read_parquet(os.path.join(PR, 'splits/split_v2/jc1_reference.parquet'))
            ref = ref[ref.in_cap10]
            rows_g = {g: d.row.values for g, d in ref.groupby('group_id')}
            tes, qz = [], {}
            for src in ('j_np', 'j_e180'):
                t = pd.read_parquet(os.path.join(PR, f'p096/panels/{src}/test.parquet'))
                tes.append(t[t.molecule_id.isin(set(p.molecule_id))])
                zs = [np.load(os.path.join(PR, f'p096/qz/{src}_q_s{s}.npz')) for s in (7, 17)]
                qz.update(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))
            te = pd.concat(tes, ignore_index=True)
            assert te.molecule_id.nunique() == 271, te.molecule_id.nunique()
            for m, g in zip(p.molecule_id, p.group_id):
                rr = rows_g.get(g, np.zeros(0, np.int64))
                rk = set(_W['lib_key'][rr].tolist())
                spec_of[str(m)] = dict(readd_rows=rr, readd_keys=rk, cls=None)   # 正解の train の旗も戻す (C1 の模擬、m1)
        elif lane in J_LANES:
            p = pn[pn.panel == J_LANES[lane]]
            te = pd.read_parquet(os.path.join(PR, f'p096/panels/{lane}/test.parquet'))
            zs = [np.load(os.path.join(PR, f'p096/qz/{lane}_q_s{s}.npz')) for s in (7, 17)]
            assert (zs[0]['molecule_id'] == zs[1]['molecule_id']).all()
            qz = dict(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))
        truth = {str(m): str(t).split(',') for m, t in zip(p.molecule_id, p.truth_smiles)}
        isJ = True
    elif lane == 'ev1':                                   # PROP-134 (--up1): EV1 の問い (scripts/p134/ev1_panel.py)
        assert UP1['on'], 'ev1 は --up1 だけ'
        EVD = os.path.join(PR, 'p134/panels/ev1')
        te = pd.read_parquet(os.path.join(EVD, 'test.parquet'))
        tr = pd.read_parquet(os.path.join(EVD, 'truth.parquet'))
        M = pd.read_parquet(os.path.join(EVD, 'meta.parquet'))
        truth = {str(m): [s] for m, s in zip(tr.molecule_id, tr.smiles)}
        d = np.load(os.path.join(QZ134, 'ev1_up1.npz'))
        qz = dict(zip(d['molecule_id'].astype(str), d['z']))
        for r in M.itertuples():
            hr = np.asarray(r.hide_rows, np.int64)
            assert len(hr) and _W['excl_row'][hr].all(), ('EV1 の隠す行が up1 の library で隠れていない', r.molecule_id)
            if r.holdout == 'struct':
                own = {r.key} | set(k for k in (chem.score_key(s) for s in truth[str(r.molecule_id)]) if k)
                assert r.key in _W['J'], r.molecule_id
                spec_of[str(r.molecule_id)] = dict(own=own, cls=2, tkeys_extra={r.key})
            else:                                         # 問いだけ: 構造は train に居る (pool の train の部分・別の測定の参照は残す)
                assert r.holdout == 'query' and r.key not in _W['J'], r.molecule_id
                spec_of[str(r.molecule_id)] = dict(cls=1, tkeys_extra={r.key})
        isJ = True
    elif lane in XLANE:                                   # PROP-133 (--up1): 試す問い (上の HX の注)。PROP-147: rm も同じ枝
        assert UP1['on'], f'{lane} は --up1 だけ'
        XP, XQ, XQZ, XK = XLANE[lane]
        te = pd.read_parquet(os.path.join(XP, 'test.parquet'))
        tr = pd.read_parquet(os.path.join(XP, 'truth.parquet'))
        M = pd.read_parquet(os.path.join(XP, 'meta.parquet'))
        assert (tr.molecule_id.values == M.molecule_id.values).all() and set(M.kind) <= set(XK), (lane, set(M.kind) - set(XK))
        truth = {str(m): [s_] for m, s_ in zip(tr.molecule_id, tr.smiles)}
        d = np.load(os.path.join(XQ, XQZ))
        qz = dict(zip(d['molecule_id'].astype(str), d['z']))
        for r in M.itertuples():
            mid = str(r.molecule_id)
            own = {r.key} | set(k for k in (chem.score_key(s_) for s_ in truth[mid]) if k)   # h・h_c1 と同じ
            if r.hide == 'h':
                assert r.key in _W['J'], (mid, '構造ごとの側の key が up1 の除きに無い')
                spec_of[mid] = dict(own=own, cls=2, tkeys_extra={r.key})
            else:
                assert r.hide == 'h_c1', (mid, r.hide)
                assert (r.key in _W['J']) == (r.kind != 'c1q'), (mid, r.kind, 'c1q だけ除きの外')
                rr = np.asarray(r.readd_rows, np.int64)
                assert len(rr) and (_W['lib_key'][rr] == r.key).all(), (mid, '戻す参照の key が正解でない')
                spec_of[mid] = dict(own=own, readd_keys=own, readd_rows=rr, cls=1, tkeys_extra={r.key}, r95x=True)
        if max_n:                                         # smoke: kind ごとに先頭から同じ数
            per = -(-max_n // len(XK))
            keep = set(M.groupby('kind', sort=False).head(per).molecule_id.astype(str))
            te = te[te.molecule_id.astype(str).isin(keep)]
            max_n = 0
        isJ = True
    elif lane in ('h', 'h_c1'):
        te = pd.read_parquet(os.path.join(PR, 'p096/panels/h/test.parquet'))
        tr = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
        truth = {str(m): [s] for m, s in zip(tr.molecule_id, tr.smiles)}
        tkey = {str(m): k for m, k in zip(tr.molecule_id, tr.key)}
        zs = [np.load(os.path.join(PR, f'p096/qz/h_q_s{s}.npz')) for s in (7, 17)]
        assert (zs[0]['molecule_id'] == zs[1]['molecule_id']).all()
        qz = dict(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))
        if UP1['on']:
            # 司令の判断 (11-07): up1 でも h_c1 を作る (δ・H′ の学習の問いは h と h_c1 の両方)。規則は旧 (p123/feat/h_c1、--c1-dedup r95x) と同じ、
            # z は Q_up1 (h_c1 は H の panel の部分集合)、除きは up1 (readd は own の旗と戻す行で up1 の除きの上でも効く)
            d = np.load(os.path.join(QZ134, 'h_up1.npz'))
            qz = dict(zip(d['molecule_id'].astype(str), d['z']))
        L = _W['L']; libc = L.lib; modes = L.mode
        for mid, sub in te.groupby('molecule_id', sort=False):
            mid = str(mid)
            own = {tkey[mid]} | set(k for k in (chem.score_key(s) for s in truth[mid]) if k)
            if lane == 'h':
                spec_of[mid] = dict(own=own, cls=2, tkeys_extra={tkey[mid]})
                continue
            qrows = sub.spectrum_id.values.astype(np.int64)
            qlibs = set(libc[qrows].tolist())
            qmodes = set(1 if x == 'positive' else -1 for x in sub.ionization_mode)
            rows = np.concatenate([_W['rows_of'][k] for k in own if k in _W['rows_of']] or [np.zeros(0, np.int64)])
            rows = np.unique(rows)
            cand = rows[(~np.isin(libc[rows], list(qlibs))) & np.isin(modes[rows], list(qmodes))]
            # 11-01 本走の H3 で発見 (H_212561): 問いの前駆体が d5 標識体などで構造の質量と ~5 Da ずれると、戻した参照が
            # library の窓 (target ± ppm_win) に入らず class 1 の模擬にならない → 窓に入る行だけを戻す候補にする (入らなければ外す)
            nms_ = chem.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.values)
            nms_ = nms_[np.isfinite(nms_)]
            if not len(nms_):
                continue
            tgt = float(np.median(nms_)); tol = tgt * _W['cfg'].ppm_win * 1e-6
            inwin = np.abs(L.smass[cand] - tgt) <= tol
            if len(cand) and not inwin.all():
                SKIP_C1_MASS.setdefault(lane, []).append(mid)
            cand = cand[inwin]
            if not len(cand):
                continue                                  # class 1 の模擬にできない構造
            rng = np.random.default_rng(_seed(mid))
            keep = np.sort(rng.choice(cand, min(C1_CAP, len(cand)), replace=False))
            if C1_DEDUP['mode']:                          # PROP-122: 旧の抽出を再現したうえで写しを除いた抽出に替える (H10)
                dd = C1_DEDUP['draws'][mid]
                assert np.array_equal(keep, dd['old']), ('PROP-122 旧の抽出が K1 と違う', mid)
                keep = np.asarray(dd[C1_DEDUP['mode']], np.int64)
                assert set(keep.tolist()) <= set(cand.tolist()), mid
                if not len(keep):
                    SKIP_C1_COPY.setdefault(lane, []).append(mid)
                    continue
            spec_of[mid] = dict(own=own, readd_keys=own, readd_rows=keep, cls=1, tkeys_extra={tkey[mid]},
                                r95x=C1_DEDUP['x'])
        te = te[te.molecule_id.astype(str).isin(set(spec_of))]
        isJ = True                                        # J の key も library と train の部分から抜く (論点 4)
    else:
        if UP1['on']:                                     # 守り: up1 の z、library・pool は up1 の除き (isJ)、own なし
            assert lane in UP1_LANES, lane
            zp = os.path.join(QZ134, f'{lane}_up1.npz')
            if lane == 'e180_rest1172':                   # 司令の既定 (11-07): E180 は 1,572 全部 = e180_400 + rest_0〜2 (= p033 の e180_rest1172 の 1,172)
                tk = [(lane,) + t[1:6] + (True, {}) for r in ('rest_0', 'rest_1', 'rest_2') for t in R.lane_tasks(r, 0, zpath=zp)]
                assert len(tk) == len(set(t[1] for t in tk)) == 1172, len(tk)
                return with_alt(lane, tk[:max_n] if max_n else tk)
            return with_alt(lane, [t[:6] + (True, {}) for t in R.lane_tasks(lane, max_n, zpath=zp)])
        return [t + ({},) for t in R.lane_tasks(lane, max_n)]
    te = te.copy()
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tasks = []
    AZ = alt_z_of(lane)
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        z = qz.get(str(mid))
        assert z is not None and np.isfinite(z).all(), (lane, mid)
        if np.abs(z).sum() == 0:                          # Q が出力しない分子 (H 2・J-alt 1、前駆体 m/z が極小など)。数えて外す
            SKIP_ZERO_Z.setdefault(lane, []).append(str(mid))
            continue
        assert str(mid) in truth, (lane, mid)
        qs = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
               1 if r.ionization_mode == 'positive' else -1) for r in sub.itertuples()][:16]
        sp = spec_of.get(str(mid), {})
        if AZ:
            za = {nm: d_.get(str(mid)) for nm, d_ in AZ.items()}
            assert all(v is not None and np.isfinite(v).all() and np.abs(v).sum() > 0 for v in za.values()), (lane, mid, '別の z が無い・全 0')
            sp = dict(sp, alt_z={nm: v.astype(np.float32) for nm, v in za.items()})
        tasks.append((lane, str(mid), float(np.median(nms)), z.astype(np.float32), truth[str(mid)], qs, isJ, sp))
    assert tasks, lane
    return tasks[:max_n] if max_n else tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--c1-dedup', default='', choices=['', 'rc', 'r95', 'r95x'], help='PROP-122: h_c1 の写しを除く (p122/k1/draws.pkl)。r95x = PROP-123 (r95 + 正解でない候補の写しも除く)')
    ap.add_argument('--out', default='', help='出力の dir (既定 p117/feat)')
    ap.add_argument('--up1', action='store_true', help='PROP-134: up1 の除きと Q_up1 の z (別の --out へ)')
    ap.add_argument('--alt-z', default='', help='PROP-140 G0-3: name=パスの型 (data/processed から、{set}・{seed}) を , で。腕ごとの表を <out>/alt_<name>/ へ')
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = a.out
    if a.alt_z:
        assert a.up1 and a.out, '--alt-z は --up1 と別の --out で'
        for it in a.alt_z.split(','):
            nm, pat = it.split('=', 1)
            assert nm.isidentifier() and '{set}' in pat, it   # {seed} なし = 1 seed の z (PROP-140 段 1 の τ_Q)
            ALT_Z[nm] = pat
    if a.c1_dedup:
        import pickle
        assert a.out and os.path.realpath(a.out) != os.path.realpath(os.path.join(PR, 'p117/feat')), '--c1-dedup は別の --out へ'
        C1_DEDUP['mode'] = 'r95' if a.c1_dedup == 'r95x' else a.c1_dedup
        C1_DEDUP['x'] = a.c1_dedup == 'r95x'
        C1_DEDUP['draws'] = pickle.load(open(os.path.join(PR, 'p122/k1/draws.pkl'), 'rb'))
    import rdkit
    import pandas as pd
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    T0 = time.time()
    lanes = a.lanes.split(',')
    if 'j_c1x' in lanes:
        assert a.out and os.path.realpath(a.out) != os.path.realpath(os.path.join(PR, 'p117/feat')), 'j_c1x は別の --out へ (p123/feat)'
    if a.up1:
        assert a.out and os.path.realpath(a.out) != os.path.realpath(os.path.join(PR, 'p117/feat')), '--up1 は別の --out へ'
        if 'rm' in lanes:                                 # PROP-147: rm は p147/rm の下だけに書く (p133・p147/feat_r/hx に書かない)
            assert lanes == ['rm'] and os.path.realpath(a.out).startswith(os.path.realpath(os.path.join(PR, 'p147/rm')) + '/'), a.out
        assert set(lanes) <= set(UP1_LANES), lanes
        UP1['on'] = True
    init(nw, any(l in ('h', 'h_c1', 'j_c1', 'hx', 'rm', 'ev1') for l in lanes))   # PROP-140: ev1 だけの走行でも own の行を引く
    if a.up1:
        up1_patch()
    print(f'[p117 feat] init {time.time()-T0:.0f}s', flush=True)
    os.makedirs(OUT, exist_ok=True)
    import multiprocessing as mp
    meta = dict(workers=nw, key_cap=R.KEY_CAP, nref_cap=NREF_CAP, c1_cap=C1_CAP, lanes={})
    for lane in lanes:
        tasks = lane_tasks(lane, a.max)
        sfx = '_' + a.tag if a.tag else ''
        fj = os.path.join(OUT, f'{lane}{sfx}.jsonl'); fp = os.path.join(OUT, f'{lane}{sfx}.parquet')
        print(f'[p117 feat] {lane} {len(tasks)} 分子 → {fj}', flush=True)
        nd = 0; t1 = time.time(); parts = []
        with open(fj + '.tmp', 'w') as fo, mp.get_context('fork').Pool(nw) as P:
            for r, tab in P.imap_unordered(probe, tasks, chunksize=1):
                fo.write(json.dumps(r) + '\n'); nd += 1
                df = pd.DataFrame(tab); df.insert(0, 'molecule_id', r['molecule_id']); parts.append(df)
                if nd % 50 == 0 or nd == len(tasks):
                    print(f'  {lane} {nd}/{len(tasks)} {time.time()-t1:.0f}s', flush=True)
        D = pd.concat(parts, ignore_index=True)
        if lane == 'j_c1x':                                # PROP-123: 正解が戻した参照で library に居る (C1 の模擬) か
            n_nolib = sum(1 for _ in open(fj + '.tmp') if '"f_lib": false' in _ or '"truth_flags": null' in _)
            print(f'[p117 feat] j_c1x 正解に library の参照なし {n_nolib}/{nd}', flush=True)
            assert n_nolib <= 0.05 * nd, ('j_c1x: 正解の参照が戻っていない分子が 5% 超', n_nolib, nd)
        if lane == 'h_c1':
            n_f = sum(1 for _ in open(fj + '.tmp') if '"h3_c1_fail": true' in _)
            print(f'[p117 feat] h_c1 H3 class1 の不成立 {n_f}/{nd}', flush=True)
            assert n_f <= 0.05 * nd, ('H3 class1 の不成立が 5% 超', n_f, nd)
        if lane in ('ev1', 'hx', 'rm'):
            n_f = sum(1 for _ in open(fj + '.tmp') if '"h3_c1_fail": true' in _)
            nd1 = nd if lane == 'ev1' else sum(1 for _ in open(fj + '.tmp') if '"h3_c1_fail": ' in _)   # hx: 分母は C1 の問い
            print(f'[p117 feat] {lane} H3 class1 の不成立 {n_f}/{nd1}', flush=True)
            assert n_f <= 0.05 * nd1, (f'{lane}: H3 class1 の不成立が 5% 超', n_f, nd1)
        assert len(D) and (D.fz.abs() > 0).any(), lane
        if UP1['on']:                                     # 候補 0 件の分子・全欠けの列
            n0 = nd - D.molecule_id.nunique()
            # PubChem の窓が空の分子 (H の 35、11-01 の旧の h と同じ 35 分子) は panel の性質で up1 に依らない → 1% の線の外で数える
            Z0 = [json.loads(l) for l in open(fj + '.tmp')]
            Z0 = [r for r in Z0 if r['n_keys'] == 0]
            n0w = sum(1 for r in Z0 if r['n_pc_window'] > 0)
            print(f'[p117 feat] {lane} 候補 0 件の分子 {n0}/{nd} (うち PubChem の窓が空でない {n0w})', flush=True)
            assert n0 == len(Z0), (lane, n0, len(Z0))
            assert n0w <= 0.01 * nd, (lane, '窓が空でないのに候補 0 件の分子が 1% 超', n0w)
            if lane == 'h' and not a.max:                 # 旧 (11-01 の p117/feat/h) と同じ分子の集合か
                old0 = set(json.loads(l)['molecule_id'] for l in open(os.path.join(PR, 'p117/feat/h.jsonl')) if '"n_keys": 0,' in l)
                assert set(r['molecule_id'] for r in Z0) == old0, (lane, '候補 0 件の分子が旧の h と違う', len(old0))
            if lane == 'h_c1' and not a.max:              # 分子の集合は draws と質量で決まり up1 に依らない → 旧と同じか
                # r95x = p123/feat/h_c1 の 262 (δ の学習の問い)、写しを除かない版 = p117/feat/h_c1 の 354 (旧 H′ の学習の問い)
                ref1 = 'p123/feat/h_c1.jsonl' if C1_DEDUP['mode'] else 'p117/feat/h_c1.jsonl'
                old1 = set(json.loads(l)['molecule_id'] for l in open(os.path.join(PR, ref1)))
                new1 = set(json.loads(l)['molecule_id'] for l in open(fj + '.tmp'))
                zz = set(SKIP_ZERO_Z.get(lane, []))
                assert new1 == old1 - zz, (lane, '分子の集合が旧の h_c1 と違う', len(old1), len(new1), sorted(zz))
                UP1.setdefault('h_c1_vs_old', dict(n_old=len(old1), n_new=len(new1), dropped_zero_z=sorted(zz & old1)))
            UP1.setdefault('zero_cand', {})[lane] = dict(n0=n0, n0_pc_window_nonempty=n0w)
            for c in D.columns:
                if D[c].dtype.kind in 'fi' and c != 'molecule_id':
                    assert D[c].notna().any(), (lane, c, '全欠け')
            meta.setdefault('up1', UP1.get('stats')); meta['up1_zero_cand'] = UP1.get('zero_cand')
            if 'h_c1_vs_old' in UP1:
                meta['h_c1_vs_old'] = UP1['h_c1_vs_old']
        for nm in ALT_Z:                                  # PROP-140 G0-3: 腕ごとの表 (fz・rank_fz を差し替え、別の z の列は落とす)
            Da = D.drop(columns=[c for c in D.columns if '__' in c])
            Da['fz'] = D['fz__' + nm].values; Da['rank_fz'] = D['rank_fz__' + nm].values
            assert np.isfinite(Da.fz).all() and (nm.startswith('id') or (Da.fz != D.fz).any()), (lane, nm)   # id* = identity の腕 (今の z)
            od = os.path.join(OUT, 'alt_' + nm); os.makedirs(od, exist_ok=True)
            fa = os.path.join(od, os.path.basename(fp)); Da.to_parquet(fa + '.tmp', index=False); os.replace(fa + '.tmp', fa)
        D.to_parquet(fp + '.tmp', index=False); os.replace(fp + '.tmp', fp)
        os.replace(fj + '.tmp', fj)
        meta['lanes'][lane] = dict(n=nd, rows=len(D), secs=round(time.time() - t1, 1), skip_zero_z=SKIP_ZERO_Z.get(lane, []),
                                 skip_c1_mass=SKIP_C1_MASS.get(lane, []), skip_c1_copy=SKIP_C1_COPY.get(lane, []),
                                 c1_dedup=C1_DEDUP['mode'], r95x=C1_DEDUP['x'])
        print(f'[p117 feat] {lane} done {meta["lanes"][lane]}', flush=True)
    meta['secs'] = round(time.time() - T0, 1)
    mname = f'meta{"_" + a.tag if a.tag else ""}.json'
    if lanes == ['j_c1x'] and not a.tag:              # PROP-123: p123/feat の h_c1 の meta.json を上書きしない
        mname = 'meta_j_c1x.json'
    if a.up1 and lanes == ['h_c1'] and not a.tag:     # PROP-134: p134/feat117 の 8 lane の meta.json を上書きしない
        mname = 'meta_h_c1.json'
    json.dump(meta, open(os.path.join(OUT, mname), 'w'), indent=1)
    print('[p117 feat] done', json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
