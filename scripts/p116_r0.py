"""PROP-116 段 0b (`p116-r0`) の worker: 学習なしの検索器 R0 と、対照 U の PC ≤ 50 (S の順) を同じ窓・同じ z で分子ごとに出す。

.venv_fwd (rdkit 2025.03.6 = v5 の run と同じ) + v5 の casmi package (v3-models/code、v4b と chem・library・spectra は同一)。
入力は v5 の run の保存物 (data/processed/p112/runs/9c/e180_400/kroot/kaggle/): 索引 91.2M・pool (v2-pool = pool_v1)・知名度・library
(working/work/spec_*.npy・spec_meta・train_structs)。e2 の DB は p116_pop の e2db_keys.parquet (coco・bio・pcl、key = metric_key) + train 構造。

分子ごと (task = lane, molecule_id, 中性質量の中央値, z, 正解の SMILES の list, query spectra ≤ 16, J の除きの有無):
  PC の窓 (±10 ppm) → 部分 f·z の上位 5,000 ∪ 知名度 200 (probe_core2 v17 と同じ) → pass 2 の全 f·z。--v4 は前選別なし (窓の全部)
  U の PC ≤ 50: pass 2 を S = z(fz) + 0.25 × 知名度 で並べ、key の重複と pool の key (J 系は J の除き後の pool) を飛ばして 50 本
  R0 の候補 = pass 2 の PC の entry ∪ pool の窓 ∪ e2 の DB の窓 ∪ library の参照の構造。全部 SMILES から raw_fingerprint の全 f·z
  key: pool・e2・train 構造は保存の metric_key、PC の entry は chem.score_key (v5 と同じ) を fz の順に KEY_CAP 個の異なる key まで
       (骨格 ElementGraph が正解と同じ entry は必ず key を計算 = 正解の位置は cap によらず分かる)
  library: query spectrum ごとに L.window (構造の質量 ±10 ppm・同じ極性、J 系は J の key の構造の spectrum を除く) を
           spectra.search kind 0 (engine 1 の lib_max と同じ) で、key ごとの最大 = lib
  順位 (正解は悲観 = 1 + 点が正解以上の別の key の数): V1 fz だけ / R0 = RRF 1/(60+r_fz) + 1/(60+r_lib07) (lib ≥ 0.7 だけ) /
       V2 lib ≥ 0.9 を lib の順に先頭、残りを fz / V2p 床なしの RRF (lib > 0)
出力: data/processed/p116/r0/<lane>[_tag].jsonl (git 外、分子ごと)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p116_r0.py --lanes e180_400 --max 20 --tag pilot
"""
import argparse, json, os, sys, time

os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
RUNS = os.path.join(PR, 'p112/runs/9c')
KR = os.path.join(RUNS, 'e180_400/kroot/kaggle')
AS = os.path.join(KR, 'input/casmi26-p103-assets')
V3CODE = os.path.join(AS, 'casmi26-v3-models/code')
POOL = os.path.join(AS, 'casmi26-v2-pool'); POP = os.path.join(AS, 'casmi26-pubchem-popularity-prior')
PCDIR = os.path.join(KR, 'input/casmi26-p103-pctier')
WORK = os.environ.get('P116_WORK') or os.path.join(KR, 'working/work')   # PROP-134: spec_* が片付けで消えた → scripts/p134/libwork.py の dir
OUT = os.path.join(PR, 'p116/r0')
KEY_CAP = 1000
K_U = 50
TOPOUT = 200
J_PANELS = ('J-e180', 'J-alt', 'J-np', 'J-c1')
V5_LANES = ('e180_400', 'rest_0', 'rest_1', 'rest_2', 'mb32', 'jnp_c1')
J_LANES = {'j_e180': 'J-e180', 'j_np': 'J-np'}

_W = {}


def j_keys():
    """p116_pop.j_keys と同じ定義 (split_v2 の J 系 panel の group の全行の metric_key)"""
    import pandas as pd
    pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'), columns=['panel', 'group_id'])
    g = pd.read_parquet(os.path.join(PR, 'splits/split_v2/groups.parquet'), columns=['group_id', 'metric_key'])
    ks = set(g[g.group_id.isin(set(pn[pn.panel.isin(J_PANELS)].group_id))].metric_key.dropna().astype(str))
    assert len(ks) > 3000, len(ks)
    return ks


def _mass(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(s)
    return float(ExactMolWt(m)) if m is not None else np.nan


def e2_table(nw):
    """e2 の DB (coco・bio・pcl + train 構造) の part・smiles・key・mass (質量順)。キャッシュ p116/e2db_mass.parquet"""
    import pandas as pd
    cache = os.path.join(PR, 'p116/e2db_mass.parquet')
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    src = os.path.join(PR, 'p116/e2db_keys.parquet')
    assert os.path.exists(src), 'p116_pop の e2db_keys.parquet が無い'
    D = pd.read_parquet(src, columns=['part', 'smiles', 'key']).dropna(subset=['key'])
    import multiprocessing as mp
    with mp.get_context('fork').Pool(nw) as P:
        D['mass'] = P.map(_mass, list(D.smiles), chunksize=2000)
    st = pd.read_parquet(os.path.join(WORK, 'train_structs.parquet'), columns=['smiles', 'key', 'mass'])
    D = pd.concat([D, st.assign(part='train')[['part', 'smiles', 'key', 'mass']]], ignore_index=True)
    assert D.mass.isna().mean() < 0.01, D.mass.isna().mean()
    D = D.dropna(subset=['mass']).sort_values('mass', kind='mergesort').reset_index(drop=True)
    D.to_parquet(cache, index=False)
    return D


def init(nw):
    import pandas as pd
    os.environ['CASMI_POP_DIR'] = POP; os.environ['CASMI_POP_LAM'] = '0.25'; os.environ['CASMI_POP_UNION'] = '200'
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.join(KR, 'working'))
    import probe_core2 as pc
    assert (pc._POP_LAM, pc._POP_UNION, pc.PC_N1, pc.PPM) == (0.25, 200, 5000, 10.0)
    pc.init_worker(PCDIR, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)
    assert len(pc._W['ls']) == len(pc._W['mass']) == 91200487
    _W['pc'] = pc
    from casmi import chem, spectra as spmod
    from casmi.library import Library, SearchCfg
    assert os.path.realpath(chem.__file__).startswith(os.path.realpath(V3CODE)), chem.__file__
    _W['spmod'] = spmod; _W['cfg'] = SearchCfg()
    J = j_keys(); _W['J'] = J
    pm = pd.read_parquet(os.path.join(POOL, 'pool_meta.parquet'), columns=['key', 'smiles', 'mass', 'src'])
    pm = pm.sort_values('mass', kind='mergesort').reset_index(drop=True)
    _W['pool_mass'] = pm.mass.values.astype(np.float64); _W['pool_smi'] = pm.smiles.values.astype(object)
    _W['pool_key'] = pm.key.values.astype(object)
    _W['pool_dropJ'] = ((pm.src.values == 1) & pm.key.isin(J).values)   # J の除き (p116_pop.j_exclude と同じ: train だけの行の J)
    _W['pool_keys_all'] = pc._W['pool_keys']
    _W['pool_keys_J'] = set(pm.key.values[~_W['pool_dropJ']].tolist())
    if os.environ.get('P116_NO_E2'):                    # 配線の試験だけ (本番では使わない)
        import pandas as pd
        E = pd.DataFrame(dict(mass=[0.0], smiles=['C'], key=['_'], part=['none']))
    else:
        E = e2_table(nw)
    _W['e2_mass'] = E.mass.values.astype(np.float64); _W['e2_smi'] = E.smiles.values.astype(object)
    _W['e2_key'] = E.key.values.astype(object); _W['e2_part'] = E.part.values.astype(object)
    _W['e2_dropJ'] = ((E.part.values == 'train') & E.key.isin(J).values)
    L = Library(WORK, verbose=True)
    _W['L'] = L
    _W['lib_key'] = L.struct_key[L.sid]            # spectrum → 構造の metric_key
    _W['lib_exJ'] = np.isin(_W['lib_key'], list(J))
    _W['struct_smi'] = dict(zip(L.struct_key, L.struct_smiles))
    # numba の parallel (prange) を親で起動すると fork した子で止まる (11-01 の試験で 16 分子が 23 分進まず) → 親では呼ばない


def _skel(Chem, rdMolHash, m):
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def _win(mass, target):
    tol = target * 10e-6
    return int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))


def probe(task):
    lane, mid, target, z, truths, queries, isJ, v4 = task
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
            tsk.add(_skel(Chem, rdMolHash, m))
    assert tkeys, (lane, mid)
    res = dict(lane=lane, molecule_id=mid, target=float(target), truth_keys=sorted(tkeys), isJ=bool(isJ), v4=bool(v4))
    # ---- PC の窓と前選別 (probe_core2 v17 と同じ)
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
        if v4:
            idx = np.where(ok)[0]
        else:
            n1 = min(pc.PC_N1, int(ok.sum()))
            if n1:
                top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
                pp = np.where(ok, pop, -np.inf); ku = min(pc._POP_UNION, int(ok.sum()))
                idx = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    T['pc_pass1'] = time.time() - t0
    # ---- 候補の表: (smiles, key or None, 源 0 = PC / 1 = pool / 2 = e2 / 3 = library の構造, PC の行)
    cand_smi, cand_key, cand_src, cand_pci = [], [], [], []
    for i in idx:
        cand_smi.append(smis[int(i)]); cand_key.append(None); cand_src.append(0); cand_pci.append(int(i))
    a, b = _win(_W['pool_mass'], float(target))
    npool = 0
    for j in range(a, b):
        if isJ and _W['pool_dropJ'][j]:
            continue
        cand_smi.append(_W['pool_smi'][j]); cand_key.append(_W['pool_key'][j]); cand_src.append(1); cand_pci.append(-1); npool += 1
    a, b = _win(_W['e2_mass'], float(target))
    ne2 = 0
    for j in range(a, b):
        if isJ and _W['e2_dropJ'][j]:
            continue
        cand_smi.append(_W['e2_smi'][j]); cand_key.append(_W['e2_key'][j]); cand_src.append(2); cand_pci.append(-1); ne2 += 1
    res.update(n_pass2=int(len(idx)), n_pool_win=npool, n_e2_win=ne2)
    # ---- library (key ごとの最大、kind 0)
    t1 = time.time()
    L = _W['L']; c = _W['cfg']; spmod = _W['spmod']
    lib, libref = {}, set()
    exc = _W['lib_exJ'] if isJ else None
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
        for k, v in zip(ks, sc):
            libref.add(k)
            if v > lib.get(k, 0.0):
                lib[k] = float(v)
    res['n_query_used'] = nq
    known = set(k for k in cand_key if k is not None)
    for k in libref:
        if k not in known:
            cand_smi.append(_W['struct_smi'][k]); cand_key.append(k); cand_src.append(3); cand_pci.append(-1)
    T['lib'] = time.time() - t1
    # ---- 全 f·z と骨格
    t1 = time.time()
    nc = len(cand_smi)
    fz = np.full(nc, -np.inf); skm = np.zeros(nc, bool)
    for i, s in enumerate(cand_smi):
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        fz[i] = float(fp[bits].astype(np.float32) @ z)
        if cand_key[i] is None:                         # PC の entry: 骨格が正解と同じなら key を必ず計算
            m = Chem.MolFromSmiles(s)
            if m is not None and _skel(Chem, rdMolHash, m) in tsk:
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
    # 正解の entry
    tent = [i for i in range(nc) if hasfp[i] and (cand_key[i] in tkeys or (skm[i] and keyc.get(i) in tkeys))]
    res['truth_in_cand'] = bool(tent)
    res['truth_src'] = sorted(set(int(cand_src[i]) for i in tent))
    res['n_cand_entries'] = int(hasfp.sum())
    # ---- U の PC ≤ 50 (S の順、pool の key を飛ばす)
    pool_keys = _W['pool_keys_J'] if isJ else _W['pool_keys_all']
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
                if k in pool_keys:
                    continue
                pc_keys.append(k); pc_smi.append(cand_smi[j]); pc_S.append(float(S[j]))
                if len(pc_keys) >= K_U:
                    break
    res.update(pc_keys=pc_keys, pc_smi=pc_smi, pc_S=pc_S)
    res['truth_pc_pos'] = next((p + 1 for p, k in enumerate(pc_keys) if k in tkeys), 0)
    # ---- fz の key の順位 (fz の順に下り、KEY_CAP 個の異なる key まで。悲観は正解の側で数える)
    order = np.argsort(-fz, kind='stable')
    kbest, korder = {}, []
    for j in order:
        if not hasfp[j]:
            break
        if len(korder) >= KEY_CAP and cand_key[j] is None:
            continue                                     # cap の後は key が既知の行 (pool・e2・library) だけ拾う
        k = key(int(j))
        if k is None or k in kbest:
            continue
        kbest[k] = float(fz[j]); korder.append(k)
    capped = int(hasfp.sum()) > 0 and len(korder) >= KEY_CAP
    T['keys'] = time.time() - t1
    res['n_keys'] = len(korder); res['n_score_key'] = len(keyc)
    rfz = {k: r + 1 for r, k in enumerate(korder)}       # 非正解の key は通しの順位 (cap の外の既知の key は > cap)
    capfz = kbest[korder[min(KEY_CAP, len(korder)) - 1]] if korder else -np.inf
    for k in rfz:
        if rfz[k] > KEY_CAP:
            rfz[k] = KEY_CAP + 1                          # 点の上界 (正解に悲観)
    L07 = {k: v for k, v in lib.items() if v >= 0.7}
    res['L_ref'] = len(libref); res['L_07'] = len(L07); res['L_09'] = sum(v >= 0.9 for v in lib.values())
    res['L_any'] = sum(v > 0 for v in lib.values())
    res['lib_max'] = float(max(lib.values())) if lib else 0.0   # H3 (MM2-A の capture の lib_max と比べる)
    if not tent:
        res['secs'] = time.time() - t0; res['T'] = T
        res['top_keys'] = korder[:TOPOUT]
        return res
    tk_hit = set(key(i) for i in tent) & tkeys
    tv = max(fz[i] for i in tent)
    tlib = max([lib.get(k, 0.0) for k in tk_hit] + [0.0])
    res['truth_fz'] = float(tv); res['truth_lib'] = float(tlib)
    others = [k for k in korder if k not in tkeys]
    # 正解の fz の key の順位 (悲観)。cap に達して最後の fz が正解以上なら > cap
    if capped and capfz >= tv:
        r_t = None
    else:
        r_t = 1 + sum(1 for k in others if kbest[k] >= tv)
    res['r_fz'] = r_t
    rt_eff = r_t if r_t is not None else 10 ** 6

    def lib_rank(D, v):
        return 1 + sum(1 for k, x in D.items() if k not in tkeys and x >= v)

    def ranks_lib(D):
        """非正解の key の lib の順位 (競技の順位: 1 + 厳密に上の数)"""
        vals = sorted(D.values(), reverse=True)
        import bisect
        neg = [-x for x in vals]
        return {k: 1 + bisect.bisect_left(neg, -x) for k, x in D.items()}

    def rrf_rank(D):
        rl = ranks_lib(D)
        st = 1.0 / (60 + rt_eff)
        if tk_hit & set(D):
            tl = max(D[k] for k in tk_hit & set(D)); st = 1.0 / (60 + rt_eff) + 1.0 / (60 + lib_rank(D, tl))
        cnt = 0
        for k in set(others) | (set(D) - tkeys):
            s = 1.0 / (60 + rfz.get(k, KEY_CAP + 1)) + (1.0 / (60 + rl[k]) if k in D else 0.0)
            if s >= st:
                cnt += 1
        # cap の外で key を計算していない PC の entry: 点 < 1/(61+cap)。正解の点がそれ以下なら順位は不明
        if capped and st <= 1.0 / (61 + KEY_CAP):
            return None
        return 1 + cnt
    res['r_R0'] = rrf_rank(L07)
    res['r_V2p'] = rrf_rank({k: v for k, v in lib.items() if v > 0})

    # 考察レビュー B1・B3 (2026-11-01): 同じ R0 の点の順を pool の key (J 系は J の除き後) だけに絞った順位 (悲観)。
    # e1 の「pool に絞る事前分布」の学習なし・漏れなしの代理。pool の key は全部 key が既知 (cap の外は rfz = cap + 1 の上界)
    def pool_rank(D):
        if not (tk_hit & pool_keys):
            return None
        rl = ranks_lib(D)
        st = 1.0 / (60 + (r_t if r_t is not None else KEY_CAP + 1))   # cap の外の正解は cap の外の pool の key と同点 (悲観)
        if tk_hit & set(D):
            tl = max(D[k] for k in tk_hit & set(D)); st += 1.0 / (60 + lib_rank(D, tl))
        cnt = 0
        for k in (set(others) | (set(D) - tkeys)) & pool_keys:
            s = 1.0 / (60 + rfz.get(k, KEY_CAP + 1)) + (1.0 / (60 + rl[k]) if k in D else 0.0)
            if s >= st:
                cnt += 1
        return 1 + cnt
    res['truth_in_pool'] = bool(tk_hit & pool_keys)
    res['n_pool_keys'] = len((set(korder) | set(lib)) & pool_keys)
    res['r_R0_pool'] = pool_rank(L07)
    res['r_V2p_pool'] = pool_rank({k: v for k, v in lib.items() if v > 0})
    res['r_fz_pool'] = None if not res['truth_in_pool'] else \
        1 + sum(1 for k in others if k in pool_keys and kbest[k] >= tv)
    # V2: lib ≥ 0.9 を lib の順に先頭、残りを fz の順
    L09 = {k: v for k, v in lib.items() if v >= 0.9}
    if tlib >= 0.9:
        res['r_V2'] = lib_rank(L09, tlib)
    else:
        n09 = len(set(L09) - tkeys)
        res['r_V2'] = None if r_t is None else n09 + 1 + sum(1 for k in others if k not in L09 and kbest[k] >= tv)
    res['top_keys'] = korder[:TOPOUT]
    res['secs'] = time.time() - t0; res['T'] = T
    return res


def lane_tasks(lane, max_n, zpath=None):
    import pandas as pd
    from casmi import chem
    if lane in J_LANES:
        pn = pd.read_parquet(os.path.join(PR, 'splits/split_v2/panels.parquet'))
        pn = pn[pn.panel == J_LANES[lane]]
        truth = {str(m): str(t).split(',') for m, t in zip(pn.molecule_id, pn.truth_smiles)}
        te = pd.read_parquet(os.path.join(PR, f'p096/panels/{lane}/test.parquet'))
        zs = [np.load(os.path.join(PR, f'p096/qz/{lane}_q_s{s}.npz')) for s in (7, 17)]
        assert (zs[0]['molecule_id'] == zs[1]['molecule_id']).all()
        qz = dict(zip(zs[0]['molecule_id'].astype(str), 0.5 * (zs[0]['z'] + zs[1]['z'])))   # pc_runner と同じ 2 seed の平均
        isJ = True
    else:
        M = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
        M = M[M.lane == lane]
        truth = {str(m): [s] for m, s in zip(M.molecule_id, M.smiles)}
        if lane in V5_LANES:
            k = os.path.join(RUNS, lane, 'kroot/kaggle')
            te = pd.read_parquet(os.path.join(k, 'input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'))
            d = np.load(zpath or os.path.join(k, 'working/p096_qz.npz'))
        elif lane in ('mm2a_0', 'mm2a_1', 'mm2a_2'):   # p111 の judge の comp、z は p116_mm2z.py (v5 と同じ作り、e180_400 で完全一致を確認)
            te = pd.read_parquet(os.path.join(PR, f'p111/judge/comp/{lane}/test.parquet'))
            d = np.load(zpath or os.path.join(PR, f'p116/mm2z/{lane}.npz'))
        else:
            raise SystemExit(f'lane {lane} は未対応 (MM2-A は z を作ってから)')
        qz = dict(zip(d['molecule_id'].astype(str), d['z']))
        isJ = False
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tasks = []
    for mid, sub in te.groupby('molecule_id', sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        z = qz.get(str(mid))
        assert z is not None and np.isfinite(z).all() and np.abs(z).sum() > 0, (lane, mid)
        assert str(mid) in truth, (lane, mid)
        qs = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
               1 if r.ionization_mode == 'positive' else -1) for r in sub.itertuples()][:16]
        tasks.append((lane, str(mid), float(np.median(nms)), z.astype(np.float32), truth[str(mid)], qs, isJ))
    assert tasks, lane
    return tasks[:max_n] if max_n else tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', required=True)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--v4', action='store_true', help='前選別なし (窓の全 f·z、V4)')
    ap.add_argument('--prep-only', action='store_true')
    a = ap.parse_args()
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    T0 = time.time()
    init(nw)
    print(f'[p116 r0] init {time.time()-T0:.0f}s', flush=True)
    if a.prep_only:
        return
    os.makedirs(OUT, exist_ok=True)
    import multiprocessing as mp
    meta = dict(workers=nw, v4=a.v4, key_cap=KEY_CAP, k_u=K_U, lanes={})
    for lane in a.lanes.split(','):
        tasks = [t + (a.v4,) for t in lane_tasks(lane, a.max)]
        fn = os.path.join(OUT, f'{lane}{"_" + a.tag if a.tag else ""}.jsonl')
        print(f'[p116 r0] {lane} {len(tasks)} 分子 → {fn}', flush=True)
        nd = 0; t1 = time.time()
        with open(fn + '.tmp', 'w') as fo, mp.get_context('fork').Pool(nw) as P:
            for r in P.imap_unordered(probe, tasks, chunksize=1):
                fo.write(json.dumps(r) + '\n'); nd += 1
                if nd % 50 == 0 or nd == len(tasks):
                    print(f'  {lane} {nd}/{len(tasks)} {time.time()-t1:.0f}s', flush=True)
        os.replace(fn + '.tmp', fn)
        meta['lanes'][lane] = dict(n=nd, secs=round(time.time() - t1, 1), file=fn)
    meta['secs'] = round(time.time() - T0, 1)
    json.dump(meta, open(os.path.join(OUT, f'meta{"_" + a.tag if a.tag else ""}.json'), 'w'), indent=1)
    print('[p116 r0] done', json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
