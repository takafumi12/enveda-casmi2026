"""PROP-115 段 1 (`p115-id`・`p115-funnel`): v5 の設定 (索引 91.2M・pool_v1・知名度 91.2M 版・z = run の Q) で PubChem の漏斗を再計算し、
正解の位置を窓全体の順位と key の順位で出す (.venv_fwd = run と同じ rdkit 2025.03.6、v5 の casmi package)。

v5 の run の保存物 (data/processed/p112/runs/9c/<lane>/kroot/kaggle/) をそのまま入力にする:
  z      = working/p096_qz.npz (pc_runner が使った Q の z そのもの)
  索引   = input/casmi26-p103-pctier (91,200,487 構造)
  pool   = input/casmi26-p103-assets/casmi26-v2-pool (中身は pool_v1)
  知名度 = input/casmi26-p103-assets/casmi26-pubchem-popularity-prior (91.2M に揃った版)、λ 0.25・和集合 200
  test   = input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet (target = 中性質量の中央値、pc_runner と同じ)
  正解   = data/processed/p114/member.parquet の smiles (lane, molecule_id)
窓・pass 1・pass 2・S・25 本は working/probe_core2.py の probe_one (v17 patch の版) を写し、次を足す (分子ごと):
  identity: 再計算の 25 本の key (pc_keys)・fz_top・S
  正解の entry = 窓の entry のうち ElementGraph の骨格が正解と同じで score_key (2025.03.6) が正解の score_key と同じもの (順位は最小)。
                骨格が同じ entry の SMILES と fwd の一致の旗を残す (採点側で 2026.3.3 の metric key と食い違いを数える = identity (6))
  順位 (どれも「1 + 厳密に上の数」、_e = entry の順位、_k = key の順位 = 上の entry の distinct な非 pool の score_key の数 + 1、
        1,000 個を数えたら打ち切って None = 「> 1000」):
    r_part_e            窓全体の部分 f·z (前選別の点)
    r_full_e / _k       窓全体の全 f·z (= 前選別を全 bit に替えたときの順)
    p2_fz_e / _k        pass 2 の集合の中の全 f·z (R の fz_rank の v5 版、知名度なし)
    p2_S_e / _k         pass 2 の集合の中の S (v5 の 25 本を延ばした順。_k ≤ 25 は 25 本の位置と一致するはず = identity (2))
    win_Snb_e / _k      S を NB の pass 2 の μ・σ で窓全体に延ばした順
    win_Swin_e / _k     窓全体の μ・σ で z 化した S の順
    iso_e               同じ式で骨格が違う entry の中の全 f·z の順位 (R の iso_rank の v5 版、上限なし)
    iso_k               同じ式の entry のうち正解の key でない distinct な非 pool の key の中の順位 (式の神託、key の順位)
    r_form_S / r_form_fz 窓の式を「式ごとの最良の S_win / 全 f·z」で並べたときの正解の式の位置
  (r_S0 = 知名度 0 の S は窓の中で全 f·z の単調変換なので r_full と同じ順。別には出さない)
出力: data/processed/p115/s1/<lane>[_tag].jsonl (git 外、分子ごと)
usage: CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_fwd/bin/python scripts/p115_funnel.py --lanes e180_400,rest_0,rest_1,rest_2
       pilot: --lanes e180_400 --max 20 --tag pilot / 負の対照: --shuffle-z --tag pilot_shuf
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data')); PR = os.path.join(MAIN, 'processed')
RUNS = os.path.join(PR, 'p112/runs/9c')
OUT = os.path.join(PR, 'p115/s1')
KEY_CAP = 1000
LANES = ('e180_400', 'rest_0', 'rest_1', 'rest_2')


def kroot(lane):
    return os.path.join(RUNS, lane, 'kroot/kaggle')


def paths(lane):
    k = kroot(lane)
    a = os.path.join(k, 'input/casmi26-p103-assets')
    return dict(v3code=os.path.join(a, 'casmi26-v3-models/code'), pool=os.path.join(a, 'casmi26-v2-pool'),
                pop=os.path.join(a, 'casmi26-pubchem-popularity-prior'), pcdir=os.path.join(k, 'input/casmi26-p103-pctier'),
                test=os.path.join(k, 'input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'),
                qz=os.path.join(k, 'working/p096_qz.npz'), pcl=os.path.join(k, 'working/pc_lists.json'),
                probe=os.path.join(k, 'working'))


_W = {}


def init(p):
    """全 lane で同じ資産 (realpath で確かめる) なので、1 回だけ初期化する"""
    os.environ['CASMI_POP_DIR'] = p['pop']; os.environ['CASMI_POP_LAM'] = '0.25'; os.environ['CASMI_POP_UNION'] = '200'
    sys.path.insert(0, p['v3code']); sys.path.insert(0, p['probe'])
    import probe_core2 as pc
    assert (pc._POP_LAM, pc._POP_UNION, pc.PC_N1, pc.PPM, pc.K) == (0.25, 200, 5000, 10.0, 25), (pc._POP_LAM, pc._POP_UNION, pc.PC_N1)
    pc.init_worker(p['pcdir'], os.path.join(p['pool'], 'fp_bits.npy'), os.path.join(p['pool'], 'pool_meta.parquet'), p['v3code'])
    assert 'ls' in pc._W and len(pc._W['ls']) == len(pc._W['mass']) == 91200487, (len(pc._W['mass']),)
    _W['pc'] = pc


def _skel(Chem, rdMolHash, m):
    try:
        m = Chem.Mol(m)
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def probe(task):
    mid, target, z, truth_smi = task
    t0 = time.time()
    pc = _W['pc']; W = pc._W
    chem = W['chem']; Chem = W['Chem']; gen = W['ecfp4']
    from rdkit.Chem import rdMolHash
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    PC_N1, K = pc.PC_N1, pc.K
    lam, uni = pc._POP_LAM, pc._POP_UNION
    pool_keys = W['pool_keys']; bits = W['bits']
    tm = Chem.MolFromSmiles(truth_smi)
    assert tm is not None, mid
    tsk = _skel(Chem, rdMolHash, tm); tform = CalcMolFormula(tm); tkey = chem.score_key(truth_smi)
    assert tkey is not None, mid
    tol = float(target) * pc.PPM * 1e-6
    a0 = int(np.searchsorted(W['mass'], float(target) - tol, 'left'))
    smis = pc._window(float(target))
    n = len(smis)
    res = dict(molecule_id=mid, target=float(target), n_window=n, truth_key_fwd=tkey, truth_formula=tform, truth_in_pool=tkey in pool_keys)
    if n == 0:
        res['secs'] = time.time() - t0
        return res
    # ---- 部分 f·z (probe_one と同じ: E @ z_e、塊ごと) と式・骨格
    raw_e = W['raw_e']; z_e = z[W['sel_e']].astype(np.float32)
    ok = np.zeros(n, bool); forms = np.empty(n, dtype=object); skrow = []
    sc1 = np.full(n, -np.inf, np.float32)
    CH = 4096
    for c0 in range(0, n, CH):
        c1 = min(n, c0 + CH)
        E = np.zeros((c1 - c0, len(raw_e)), np.float32)
        for i in range(c0, c1):
            m = Chem.MolFromSmiles(smis[i])
            if m is None:
                continue
            E[i - c0] = gen.GetFingerprintAsNumPy(m)[raw_e]; ok[i] = True
            forms[i] = CalcMolFormula(m)
            if _skel(Chem, rdMolHash, m) == tsk:
                skrow.append(i)
        sc1[c0:c1] = E @ z_e
    sc1[~ok] = -np.inf
    res['n_ok'] = int(ok.sum())
    # NB は E 全体で 1 回の行列積。塊ごとの積で値が変わりうるので、pilot の identity (25 本の key の一致) で確かめる
    n1 = min(PC_N1, int(ok.sum()))
    res['n_pass1'] = n1
    if n1 == 0:
        res['secs'] = time.time() - t0
        return res
    top1 = np.argpartition(-sc1, n1 - 1)[:n1] if n1 < n else np.where(ok)[0]
    in5000 = np.zeros(n, bool); in5000[top1] = True
    pop = (np.asarray(W['ls'][a0:a0 + n], np.float32) + np.asarray(W['lp'][a0:a0 + n], np.float32))
    pp = np.where(ok, pop, -np.inf); ku = min(uni, int(ok.sum()))
    top1 = np.union1d(top1, np.argpartition(-pp, ku - 1)[:ku])
    # ---- 全 f·z を窓の全部で (pass 2 の entry は probe_one と同じ式の値)
    fzall = np.full(n, np.nan, np.float64); hasfp = np.zeros(n, bool)
    for i in range(n):
        if not ok[i]:
            continue
        fp = chem.raw_fingerprint(smis[i])
        if fp is None:
            continue
        fzall[i] = float(fp[bits].astype(np.float32) @ z); hasfp[i] = True
    idx = np.asarray([int(i) for i in top1 if hasfp[int(i)]])
    res['n_pass2'] = int(len(idx))
    if not len(idx):
        res['secs'] = time.time() - t0
        return res
    fz = fzall[idx]
    keyc = {}

    def key(i):
        if i not in keyc:
            keyc[i] = chem.score_key(smis[i])
        return keyc[i]
    fz_top = None
    for j in np.argsort(-fz, kind='stable'):
        k = key(int(idx[j]))
        if k is not None and k not in pool_keys:
            fz_top = float(fz[j]); break
    mu, sd = float(fz.mean()), float(fz.std())
    zf = (fz - mu) / (sd + 1e-9)
    sc = zf + lam * pop[idx]
    order = np.argsort(-sc, kind='stable')
    out_k, out_sc, seen = [], [], set()
    for j in order:
        k = key(int(idx[j]))
        if k is None or k in seen:
            continue
        seen.add(k)
        if k in pool_keys:
            continue
        out_k.append(k); out_sc.append(float(sc[j]))
        if len(out_k) >= K:
            break
    res.update(pc_keys=out_k, fz_top=fz_top, S=float(out_sc[0]) if out_sc else 0.0, mu_p2=mu, sd_p2=sd)
    # ---- 正解の entry (骨格が同じ → fwd の score_key が同じ)
    skeys = {i: key(i) for i in skrow}
    tent = [i for i in skrow if skeys[i] == tkey]
    res['skel_rows'] = [[int(i), smis[i], bool(skeys[i] == tkey)] for i in skrow]
    res['n_skel'] = len(skrow); res['n_truth_entries'] = len(tent)
    res['truth_hasfp'] = bool(any(hasfp[i] for i in tent))
    res['n_formulas'] = int(len(set(f for f in forms if f is not None)))
    iso_mask = np.array([forms[i] == tform for i in range(n)], bool) & hasfp
    res['n_formula_entries'] = int(iso_mask.sum())
    if not tent or not res['truth_hasfp']:
        res['secs'] = time.time() - t0
        return res
    tent = [i for i in tent if hasfp[i]]
    tset = set(tent)
    p2set = set(int(i) for i in idx)
    res['in_pass2'] = bool(tset & p2set); res['in5000'] = bool(any(in5000[i] for i in tent))
    res['truth_pop'] = float(max(pop[i] for i in tent))
    res['truth_in25'] = tkey in out_k; res['pos25'] = (out_k.index(tkey) + 1) if tkey in out_k else 0

    def erank(score, mask):
        """正解の entry の最良の値に対する 1 + 厳密に上の entry の数 (mask の中)"""
        tv = max(score[i] for i in tent if mask[i])
        return int(1 + np.sum(score[mask] > tv)), tv

    def krank(score, mask, tv):
        """tv より厳密に上の entry の distinct な非 pool の key (正解の key を除く) の数 + 1。KEY_CAP 個で打ち切り None"""
        cand = np.where(mask & (score > tv))[0]
        cand = cand[np.argsort(-score[cand], kind='stable')]
        ks = set()
        for i in cand:
            k = key(int(i))
            if k is None or k == tkey or k in pool_keys or k in ks:
                continue
            ks.add(k)
            if len(ks) >= KEY_CAP:
                return None
        return len(ks) + 1
    allm = hasfp.copy()
    p2m = np.zeros(n, bool); p2m[idx] = True
    # 部分 f·z (窓全体、entry)
    sc1d = sc1.astype(np.float64)
    res['r_part_e'] = int(1 + np.sum(sc1d[ok] > max(sc1d[i] for i in tent)))
    # 全 f·z (窓全体)
    e, tv = erank(fzall, allm); res['r_full_e'] = e; res['r_full_k'] = krank(fzall, allm, tv)
    Snb = (fzall - mu) / (sd + 1e-9) + lam * pop
    e, tv2 = erank(Snb, allm); res['win_Snb_e'] = e; res['win_Snb_k'] = krank(Snb, allm, tv2)
    muw, sdw = float(np.nanmean(fzall[allm])), float(np.nanstd(fzall[allm]))
    Sw = (fzall - muw) / (sdw + 1e-9) + lam * pop
    e, tv3 = erank(Sw, allm); res['win_Swin_e'] = e; res['win_Swin_k'] = krank(Sw, allm, tv3)
    if res['in_pass2']:
        tin = [i for i in tent if p2m[i]]
        tvp = max(fzall[i] for i in tin)
        res['p2_fz_e'] = int(1 + np.sum(fzall[p2m] > tvp)); res['p2_fz_k'] = krank(fzall, p2m, tvp)
        Sp = np.full(n, -np.inf); Sp[idx] = sc
        tvs = max(Sp[i] for i in tin)
        res['p2_S_e'] = int(1 + np.sum(Sp[p2m] > tvs)); res['p2_S_k'] = krank(Sp, p2m, tvs)
    # 同じ式 (R の iso: 骨格が違う entry / key: 正解の key でない key)
    skm = np.zeros(n, bool); skm[skrow] = True
    isoe = iso_mask & ~skm
    res['n_iso'] = int(isoe.sum())
    res['iso_e'] = int(1 + np.sum(fzall[isoe] > tv))
    res['iso_k'] = krank(fzall, iso_mask, tv)
    # 式の順位
    bestS, bestF = {}, {}
    for i in np.where(allm)[0]:
        f = forms[i]
        if f is None:
            continue
        if f not in bestS or Sw[i] > bestS[f]:
            bestS[f] = Sw[i]
        if f not in bestF or fzall[i] > bestF[f]:
            bestF[f] = fzall[i]
    if tform in bestS:
        vS, vF = np.asarray(list(bestS.values())), np.asarray(list(bestF.values()))
        res['r_form_S'] = int(1 + np.sum(vS > bestS[tform])); res['r_form_fz'] = int(1 + np.sum(vF > bestF[tform]))
    res['n_keyed'] = len(keyc)
    res['secs'] = time.time() - t0
    return res


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=','.join(LANES))
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--shuffle-z', action='store_true', help='負の対照: z を分子の間で入れ替える (identity (5))')
    a = ap.parse_args()
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    lanes = a.lanes.split(',')
    P = {l: paths(l) for l in lanes}
    for k in ('v3code', 'pool', 'pop', 'pcdir'):
        rp = {os.path.realpath(P[l][k]) for l in lanes}
        assert len(rp) == 1, (k, rp)   # 資産は lane で共通 (同じ実体)
    init(P[lanes[0]])
    from casmi import chem
    assert os.path.realpath(chem.__file__).startswith(os.path.realpath(P[lanes[0]]['v3code'])), chem.__file__
    M = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    M['molecule_id'] = M.molecule_id.astype(str)
    os.makedirs(OUT, exist_ok=True)
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    T0 = time.time()
    meta = dict(lanes={}, key_cap=KEY_CAP, workers=nw, shuffle_z=a.shuffle_z, max=a.max,
                assets={k: os.path.realpath(P[lanes[0]][k]) for k in ('v3code', 'pool', 'pop', 'pcdir')})
    import multiprocessing as mp
    for lane in lanes:
        p = P[lane]
        te = pd.read_parquet(p['test'])
        te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
        d = np.load(p['qz'])
        qz = dict(zip(d['molecule_id'].astype(str), d['z']))
        truth = M[M.lane == lane].set_index('molecule_id').smiles.to_dict()
        tasks = []
        for mid, sub in te.groupby('molecule_id', sort=False):
            nms = sub.nm.values[np.isfinite(sub.nm.values)]
            if not len(nms):
                continue
            z = qz.get(str(mid))
            assert z is not None and np.isfinite(z).all() and np.abs(z).sum() > 0, mid
            assert str(mid) in truth, mid
            tasks.append((str(mid), float(np.median(nms)), z.astype(np.float32), truth[str(mid)]))
        if a.max:
            tasks = tasks[:a.max]
        if a.shuffle_z:
            rng = np.random.default_rng(115)
            perm = rng.permutation(len(tasks))
            while len(tasks) > 1 and np.any(perm == np.arange(len(tasks))):
                perm = rng.permutation(len(tasks))
            tasks = [(t[0], t[1], tasks[perm[i]][2], t[3]) for i, t in enumerate(tasks)]
        assert tasks, lane
        fn = os.path.join(OUT, f'{lane}{"_" + a.tag if a.tag else ""}.jsonl')
        print(f'[p115 s1] {lane} {len(tasks)} 分子 → {fn}', flush=True)
        n_done = 0
        with open(fn + '.tmp', 'w') as fo, mp.get_context('fork').Pool(nw) as Pool:
            for r in Pool.imap_unordered(probe, tasks, chunksize=1):
                fo.write(json.dumps(r) + '\n'); n_done += 1
                if n_done % 25 == 0 or n_done == len(tasks):
                    print(f'  {lane} {n_done}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
        os.replace(fn + '.tmp', fn)
        meta['lanes'][lane] = dict(n=n_done, file=fn)
    meta['secs'] = round(time.time() - T0, 1)
    json.dump(meta, open(os.path.join(OUT, f'meta{"_" + a.tag if a.tag else ""}.json'), 'w'), indent=1)
    print('[p115 s1] done', json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
