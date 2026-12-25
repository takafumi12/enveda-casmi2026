"""PROP-099 gate 0 (c1022-G、3 本目の engine の前提検査)。規則 ledger `p099-g0-rule` (測定の前に登録)。

engine 3 の試作 = DreaMS ssl (凍結、host 可) の spectrum 埋め込み と 分子の Morgan bit (r2, 2048) を、train.parquet だけで学習した
整列 head (MLP 2 本、InfoNCE) で同じ空間に写し、候補 (v2 pool の ±10 ppm 窓 ≤ 400 + PubChem tier の質量近傍 3,000) を cos で並べる。
yj v15e3 の engine 3 と同じ骨格 (候補の作り方・窓・3,000 本) で、ranker・ICE/GL の特徴は gate 0 では付けない。
MolDeBERTa (CC BY-NC-ND) と ChemBERTa-77M (HF の重みに license 表記なし) は使わない。

stage train : head の学習 (GPU)。E180・MB116 の正解の key は学習から除く (assert で数える)
              → data/processed/p099/heads.pt, experiments/evidence/p099-g0/train.json
stage infer : panel の分子ごとに候補を作って並べ、上位 60 の SMILES を保存。段ごとの秒を記録 (gate (b) の材料)
              → data/processed/p099/lists/<panel>.json, experiments/evidence/p099-g0/time_<panel>.json
stage score : E180 1,572 で engine 3 / engine 1 (BASE) / engine 2 (ENG) の正解順位 (公式 key・重複除去、25 位外は 26) と Spearman
              → experiments/evidence/p099-g0/score.json
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_gpu/bin/python scripts/p099_g0.py --stage train
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_gpu/bin/python scripts/p099_g0.py --stage infer --panel e180_400
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_gpu/bin/python scripts/p099_g0.py --stage score
"""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
OUT = os.path.join(MAIN, 'processed/p099')
EV = os.path.join(ROOT, 'experiments/evidence/p099-g0')
WORKERS = int(os.environ.get('CASMI_MAX_WORKERS', '4'))
NBITS = 2048
PPM, N_PC, N_POOL, TOPOUT = 10.0, 3000, 400, 60
ADDS = ['[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+K]+', '[2M+H]+', '[2M+Na]+', '[M]+', '[M-2H2O+H]+', '[M-H2O]+', '[M+2H]2+']
ADD_SHIFT = {'[M+H]+': -1.007276, '[M+Na]+': -22.989218, '[M+NH4]+': -18.033823, '[M+K]+': -38.963158, '[M-H2O+H]+': -1.007276 + 18.010565,
             '[M-H]-': 1.007276, '[M+CH2O2-H]-': -44.998201, '[M+Cl]-': -34.969402, '[M-H2O-H]-': 1.007276 + 18.010565}


def meta_vec(adduct, ce):
    v = np.zeros(len(ADDS) + 2, np.float32)
    if adduct in ADDS:
        v[ADDS.index(adduct)] = 1.0
    c = np.asarray(ce, np.float64).ravel() if ce is not None else np.zeros(0)
    c = c[np.isfinite(c)] if len(c) else c
    if len(c):
        v[-2] = float(np.mean(c)) / 100.0
    else:
        v[-1] = 1.0
    return v


def _fp_chunk(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smis), NBITS // 8), np.uint8)
    ok = np.zeros(len(smis), bool)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
        ok[i] = True
    return out, ok


def fps(smis, workers, chunk=2000):
    smis = list(smis)
    parts = [smis[i:i + chunk] for i in range(0, len(smis), chunk)]
    if workers <= 1 or len(parts) == 1:
        res = [_fp_chunk(p) for p in parts]
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_fp_chunk, parts))
    if not res:
        return np.zeros((0, NBITS // 8), np.uint8), np.zeros(0, bool)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def heads():
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self, din, dh=1536, dout=512):
            super().__init__()
            self.net = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, dh), nn.GELU(), nn.Dropout(0.1), nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, dout))

        def forward(self, x):
            return nn.functional.normalize(self.net(x), dim=-1)
    return Head


def truth_keys():
    ks = set()
    for t in ('e180_all1572', 'mb116'):
        ks |= set(pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', t, 'truth.parquet')).key)
    return ks


def stage_train(a):
    import torch, pyarrow.parquet as pq
    t0 = time.time()
    dev = 'cuda'
    r2i = np.load(os.path.join(MAIN, 'processed/p038/row2idx.npy'))
    tr = pq.read_table(os.path.join(MAIN, 'raw/train.parquet'), columns=['normalized_smiles', 'adduct', 'collision_energy_ev', 'ingest_lib']).to_pandas()
    assert len(tr) == len(r2i)
    tr['idx'] = r2i
    tr = tr[tr.idx >= 0].reset_index(drop=True)
    if a.exclude_lib:      # class 1 の模擬 (jnp_c1) 用: comp と同じく np-examples の行だけを除く (構造は他の library に残る)
        n0 = len(tr); tr = tr[tr.ingest_lib != a.exclude_lib].reset_index(drop=True)
        print(f'[train] {a.exclude_lib} の行を除く {n0 - len(tr):,}', flush=True)
        assert n0 > len(tr)
    lk = pd.read_parquet(os.path.join(MAIN, 'processed/label_keys.parquet'), columns=['normalized_smiles', 'metric_key', 'mono_mass'])
    lk = lk.dropna(subset=['metric_key']).drop_duplicates('normalized_smiles')
    tr = tr.merge(lk, on='normalized_smiles', how='inner')
    print(f'[train] rows with DreaMS & key {len(tr):,}', flush=True)
    TK = truth_keys()
    n_leak = int(tr.metric_key.isin(TK).sum())
    tr = tr[~tr.metric_key.isin(TK)].reset_index(drop=True)
    S = tr.groupby('metric_key').agg(smiles=('normalized_smiles', 'first'), mass=('mono_mass', 'first')).reset_index()
    print(f'[train] structures {len(S):,} (panel の正解の key で除いた行 {n_leak})', flush=True)
    FP, ok = fps(S.smiles, WORKERS)
    assert ok.mean() > 0.99, ok.mean()
    S = S[ok].reset_index(drop=True); FP = FP[ok]
    sid = {k: i for i, k in enumerate(S.metric_key)}
    tr = tr[tr.metric_key.isin(sid)].reset_index(drop=True)
    tr['sid'] = tr.metric_key.map(sid).astype(np.int64)
    MV = np.stack([meta_vec(x, c) for x, c in zip(tr.adduct.values, tr.collision_energy_ev.values)])
    # 構造の 2% を検証に
    rng = np.random.default_rng(0)
    val = rng.random(len(S)) < 0.02
    if a.seed >= 0:        # seed を固定した学び直し (U4 の床): torch と batch の抽出を固定 (検証の構造は seed 0 のまま)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        rng = np.random.default_rng(1000 + a.seed)
    E = np.load(os.path.join(MAIN, 'processed/p038/emb_ssl.npy'), mmap_mode='r')
    Eg = torch.empty((len(E), 1024), dtype=torch.float16, device=dev)
    for s in range(0, len(E), 200000):
        Eg[s:s + 200000] = torch.from_numpy(np.asarray(E[s:s + 200000])).to(dev)
    FPg = torch.from_numpy(np.unpackbits(FP, axis=1)).to(dev)          # uint8 0/1
    MVg = torch.from_numpy(MV).to(dev)
    ridx = torch.from_numpy(tr.idx.values.astype(np.int64)).to(dev)
    # 構造ごとの spectrum の行 (CSR)
    order = np.argsort(tr.sid.values, kind='stable')
    cnt = np.bincount(tr.sid.values, minlength=len(S))
    off = np.concatenate([[0], np.cumsum(cnt)])
    order_g = torch.from_numpy(order).to(dev); off_g = torch.from_numpy(off).to(dev); cnt_g = torch.from_numpy(cnt).to(dev)
    tr_sids = np.where(~val)[0]; va_sids = np.where(val)[0]
    mass = S.mass.values
    H = heads()
    hs, hm = H(1024 + len(ADDS) + 2).to(dev), H(NBITS).to(dev)
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07), device=dev))
    params = list(hs.parameters()) + list(hm.parameters()) + [logit_scale]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    B = a.bs

    mo_tr = tr_sids[np.argsort(mass[tr_sids])]

    def get(sids_np):
        sids = torch.from_numpy(sids_np).to(dev)
        pick = off_g[sids] + (torch.rand(len(sids), device=dev) * cnt_g[sids]).long()
        rows = order_g[pick]
        xs = torch.cat([Eg[ridx[rows]].float(), MVg[rows]], -1)
        xm = FPg[sids].float()
        return xs, xm

    import torch.nn.functional as F
    log = []
    for step in range(a.steps):
        hs.train(); hm.train()
        local = (step % 2 == 0)
        if local:
            p = rng.integers(0, len(mo_tr) - B)
            sids_np = mo_tr[p:p + B]
        else:
            sids_np = rng.choice(tr_sids, B, replace=False)
        xs, xm = get(sids_np)
        zs, zm = hs(xs), hm(xm)
        lg = logit_scale.exp().clamp(max=100) * zs @ zm.T
        y = torch.arange(len(sids_np), device=dev)
        loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            hs.eval(); hm.eval()
            with torch.no_grad():
                accs = []
                mo_va = va_sids[np.argsort(mass[va_sids])]
                for p in range(0, len(mo_va) - 512, 512):
                    xs_, xm_ = get(mo_va[p:p + 512])
                    accs.append(float(((hs(xs_) @ hm(xm_).T).argmax(1) == torch.arange(512, device=dev)).float().mean()))
            rec = dict(step=step, loss=round(float(loss), 4), val_r1_local512=round(float(np.mean(accs)), 4), scale=round(float(logit_scale.exp()), 2), sec=round(time.time() - t0))
            log.append(rec); print('[train]', rec, flush=True)
    os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
    torch.save(dict(spec=hs.state_dict(), mol=hm.state_dict(), adds=ADDS, nbits=NBITS), os.path.join(OUT, f'heads{a.tag}.pt'))
    json.dump(dict(n_rows=int(len(tr)), n_struct=int(len(S)), n_val_struct=int(val.sum()), n_rows_removed_panel_truth=n_leak,
                   args=vars(a), log=log, sec=round(time.time() - t0)), open(os.path.join(EV if not a.tag else os.path.join(ROOT, 'experiments/evidence/p099-c1'), f'train{a.tag}.json'), 'w'), indent=1)
    print('DONE p099 train', flush=True)


def stage_infer(a):
    import torch
    from casmi import dreams as dm
    T = {}
    t0 = time.time()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'      # 小さい panel (MB116) は CPU でも回る (記述用)
    sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None)
    for panel in a.panel:
        T = {}
        t = time.time()
        te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', panel, 'test.parquet'))
        mids = sorted(te.molecule_id.unique())
        if a.limit:
            mids = mids[:a.limit]; te = te[te.molecule_id.isin(set(mids))]
        ck = torch.load(os.path.join(OUT, 'heads.pt'), map_location=dev)
        H = heads()
        hs, hm = H(1024 + len(ADDS) + 2).to(dev).eval(), H(NBITS).to(dev).eval()
        hs.load_state_dict(ck['spec']); hm.load_state_dict(ck['mol'])
        model = dm.load_ssl(os.path.join(MAIN, 'external/dreams/hf/ssl_model.ckpt')).to(dev).eval()
        sync(); T['load_models'] = time.time() - t; t = time.time()
        pool = pd.read_parquet(os.path.join(MAIN, 'external/pub420/ds/casmi26-v2-pool/pool_meta.parquet'), columns=['smiles', 'mass'])
        po = np.argsort(pool.mass.values); pm = pool.mass.values[po]
        PCD = os.path.join(MAIN, 'external/pubchem-tier')
        pcm = np.load(PCD + '/pc_mass.npy', mmap_mode='r'); pco = np.load(PCD + '/pc_off.npy', mmap_mode='r'); pcs = np.load(PCD + '/pc_smiles.npy', mmap_mode='r')
        T['load_pool'] = time.time() - t; t = time.time()
        # query: 正イオン・precursor ≤ 1000・peak あり の spectrum を DreaMS → head、分子で平均
        Q = []
        arrs, mv, own = [], [], []
        for m, g in te.groupby('molecule_id', sort=True):
            v = [float(r.precursor_mz) + ADD_SHIFT[r.adduct] for r in g.itertuples() if r.adduct in ADD_SHIFT]
            Q.append(dict(mid=m, mass=float(np.median(v)) if v else np.nan))
            for r in g.itertuples():
                if r.ionization_mode != 'positive' or not (r.precursor_mz <= 1000):
                    continue
                x = dm.preprocess(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if x is None:
                    continue
                arrs.append(x); mv.append(meta_vec(r.adduct, r.collision_energy_ev)); own.append(len(Q) - 1)
        Q = pd.DataFrame(Q)
        emb = dm.embed(model, np.stack(arrs), bs=256, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32, dev=dev)
        with torch.no_grad():
            zs = hs(torch.cat([torch.from_numpy(emb).to(dev).float(), torch.from_numpy(np.stack(mv)).to(dev)], -1))
        own = np.asarray(own)
        qz = {}
        for qi in np.unique(own):
            qz[qi] = torch.nn.functional.normalize(zs[torch.from_numpy(np.where(own == qi)[0]).to(dev)].mean(0), dim=-1)
        sync(); T['query_embed'] = time.time() - t; t = time.time()
        # 候補
        rows = []
        for qi, q in Q.iterrows():
            if qi not in qz or not np.isfinite(q.mass):
                continue
            lo, hi = q.mass * (1 - PPM * 1e-6), q.mass * (1 + PPM * 1e-6)
            i0, i1 = np.searchsorted(pm, [lo, hi])
            for j in po[i0:i1][:N_POOL]:
                rows.append((qi, pool.smiles.values[j]))
            i0, i1 = np.searchsorted(pcm, [lo, hi]); idx = np.arange(i0, i1)
            if len(idx) > N_PC:
                idx = idx[np.argsort(np.abs(np.asarray(pcm[i0:i1]) - q.mass))[:N_PC]]
            for i in idx:
                rows.append((qi, bytes(pcs[pco[i]:pco[i + 1]]).decode()))
        C = pd.DataFrame(rows, columns=['qi', 'smiles']).drop_duplicates(['qi', 'smiles']).reset_index(drop=True)
        assert len(C) > 0, '候補 0 件'
        T['candidates'] = time.time() - t; t = time.time()
        FP, ok = fps(C.smiles.values, WORKERS)
        T['morgan_cpu'] = time.time() - t; t = time.time()
        assert ok.mean() > 0.95, ok.mean()
        sc = np.full(len(C), -9.0, np.float32)
        with torch.no_grad():
            for qi, g in C.groupby('qi'):
                ix = g.index.values
                x = torch.from_numpy(np.unpackbits(FP[ix], axis=1)).to(dev).float()
                sc[ix] = (hm(x) @ qz[qi]).float().cpu().numpy()
        sc[~ok] = -9.0
        C['score'] = sc
        sync(); T['score_gpu'] = time.time() - t; t = time.time()
        OUTL = {}
        for qi, g in C.sort_values(['qi', 'score'], ascending=[True, False]).groupby('qi'):
            OUTL[str(Q.mid[qi])] = list(g.smiles.values[:TOPOUT])
        T['sort'] = time.time() - t; t = time.time()
        # 本番の ranker の特徴 (library の類似: lib_max・類縁) の費用だけ測る (list には使わない): train の DreaMS 埋め込み全部を GPU に載せ、
        # 分子ごとに類似の上位 200 を取る
        if a.lib_time:
            E = np.load(os.path.join(MAIN, 'processed/p038/emb_ssl.npy'), mmap_mode='r')
            Eg = torch.empty((len(E), 1024), dtype=torch.float16, device=dev)
            for s in range(0, len(E), 200000):
                Eg[s:s + 200000] = torch.nn.functional.normalize(torch.from_numpy(np.asarray(E[s:s + 200000], np.float32)).to(dev), dim=-1).half()
            sync(); T['lib_load'] = time.time() - t; t = time.time()
            eq = torch.nn.functional.normalize(torch.from_numpy(emb).to(dev).float(), dim=-1)
            with torch.no_grad():
                for qi in np.unique(own):
                    qe = torch.nn.functional.normalize(eq[torch.from_numpy(np.where(own == qi)[0]).to(dev)].mean(0), dim=-1).half()
                    torch.topk((Eg @ qe).float(), 200)
            sync(); T['lib_sims'] = time.time() - t
            del Eg
        T = {k: round(v, 2) for k, v in T.items()}
        st = dict(panel=panel, n_mol=int(len(Q)), n_mol_listed=len(OUTL), n_spec_embedded=int(len(arrs)), n_cand=int(len(C)),
                  cand_per_mol_median=int(C.groupby('qi').size().median()), fp_ok=float(ok.mean()), workers=WORKERS, sec=T,
                  sec_total=round(sum(T.values()), 1))
        os.makedirs(os.path.join(OUT, 'lists'), exist_ok=True); os.makedirs(EV, exist_ok=True)
        json.dump(OUTL, open(os.path.join(OUT, 'lists', f'{panel}{"_lim" if a.limit else ""}.json'), 'w'))
        json.dump(st, open(os.path.join(EV, f'time_{panel}{"_lim" if a.limit else ""}.json'), 'w'), indent=1)
        print('[infer]', json.dumps(st), flush=True)
    print('DONE p099 infer', round(time.time() - t0), flush=True)


def stage_score(a):
    import pickle
    from scipy.stats import spearmanr
    import p085_score as S85
    S85.WORKERS = WORKERS
    TT = S85.truth_tables()
    lists = {'e3': {}, 'e1': {}, 'e2': {}}
    for panel in ('e180_400', 'e180_rest1172'):
        I = pickle.load(open(os.path.join(MAIN, 'processed/p097/inputs', f'{panel}.pkl'), 'rb'))
        E3 = json.load(open(os.path.join(OUT, 'lists', f'{panel}.json')))
        for m in I['mids']:
            m = str(m)
            lists['e1'][m] = [s for s in I['BASE'][m][0] if s]
            lists['e2'][m] = [s for s in I['ENG'][m]['smiles'] if s]
            lists['e3'][m] = E3.get(m, [])
    mids = sorted(lists['e1'])
    assert len(mids) == 1572, len(mids)
    n_e3_empty = sum(1 for m in mids if not lists['e3'][m])
    R = S85.Ranker([(m, l) for e in lists for m, l in lists[e].items()], TT)
    rk = {e: np.array([(R.rank(m, lists[e][m])[0] or 26) for m in mids], float) for e in lists}
    out = dict(n_mol=len(mids), n_e3_empty=n_e3_empty)
    for e in lists:
        r = rk[e]
        out[f'mrr25_{e}'] = round(float(np.mean(np.where(r <= 25, 1 / r, 0))), 4)
        out[f'top1_{e}'] = int((r == 1).sum()); out[f'top25_{e}'] = int((r <= 25).sum())
    for other in ('e1', 'e2'):
        x, y = rk['e3'], rk[other]
        main = (x <= 25) | (y <= 25)
        rho_m = spearmanr(x[main], y[main]).correlation if main.sum() >= 3 else float('nan')
        rho_all = spearmanr(x, y).correlation
        out[f'spearman_e3_{other}'] = dict(main_n=int(main.sum()), main_rho=round(float(rho_m), 4), all_rho=round(float(rho_all), 4),
                                         only_e3_top1=int(((x == 1) & (y != 1)).sum()), only_other_top1=int(((y == 1) & (x != 1)).sum()),
                                         both_top1=int(((x == 1) & (y == 1)).sum()))
    x, y = rk['e1'], rk['e2']
    main = (x <= 25) | (y <= 25)
    out['spearman_e1_e2_reference'] = dict(main_n=int(main.sum()), main_rho=round(float(spearmanr(x[main], y[main]).correlation), 4))
    # 記述: 上位 25 の oracle (どれかの list で最良の順位) の天井
    best12 = np.minimum(rk['e1'], rk['e2']); best123 = np.minimum(best12, rk['e3'])
    f = lambda r: round(float(np.mean(np.where(r <= 25, 1 / r, 0))), 4)
    out['oracle_mrr_e1e2'] = f(best12); out['oracle_mrr_e1e2e3'] = f(best123)
    out['n_mol_e3_rescues_top25'] = int(((rk['e3'] <= 25) & (best12 > 25)).sum())
    ok = all(out[f'spearman_e3_{o}']['main_n'] >= 30 and out[f'spearman_e3_{o}']['main_rho'] <= 0.90 for o in ('e1', 'e2'))
    out['gate_c_pass'] = bool(ok)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'score.json'), 'w'), indent=1)
    pd.DataFrame(dict(molecule_id=mids, r_e1=rk['e1'], r_e2=rk['e2'], r_e3=rk['e3'])).to_parquet(os.path.join(OUT, 'ranks_e180.parquet'))
    print(json.dumps(out, indent=1), flush=True)


def stage_describe(a):
    """記述 (gate にしない、規則の登録の後に足した): E180 では engine 1・2 の list に正解がほぼ無い (正解は PubChem 経路だけ) ので、
    (c) の比較相手に本線の PubChem 経路の list (PC の pc) と最終 25 本 (再生の腕 B = p097 の post) を足し、MB116 (正解は pool 内) でも同じ表を作る。
    素朴な後付けの融合 (最終 25 本 1.0 + engine 3 0.3、k = 3、lib_max < 0.9 の分子だけ) の MRR も記述する (本番の設計ではない)。"""
    import pickle
    from scipy.stats import spearmanr
    import p085_score as S85
    S85.WORKERS = WORKERS
    TT = S85.truth_tables()
    res = {}
    for name, panels in (('E180', ('e180_400', 'e180_rest1172')), ('MB116', ('mb116',))):
        L = {k: {} for k in ('e3', 'e1', 'e2', 'pc', 'final', 'fuse03')}
        libmax = {}
        for panel in panels:
            I = pickle.load(open(os.path.join(MAIN, 'processed/p097/inputs', f'{panel}.pkl'), 'rb'))
            E3 = json.load(open(os.path.join(OUT, 'lists', f'{panel}.json')))
            V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
            V = V[(V.arm == 'B') & (V.variant == 'post')].set_index('molecule_id').smiles
            for m in I['mids']:
                m = str(m)
                L['e1'][m] = [s for s in I['BASE'][m][0] if s]
                L['e2'][m] = [s for s in I['ENG'][m]['smiles'] if s]
                L['pc'][m] = [s for s in (I['PC'].get(m) or {}).get('pc', []) if s]
                L['final'][m] = S85.toks(V[m])
                L['e3'][m] = E3.get(m, [])
                libmax[m] = float(I['BASE'][m][2])
                if libmax[m] < 0.9 and L['e3'][m]:
                    sc = {}
                    for lst, w in ((L['final'][m], 1.0), (L['e3'][m][:40], 0.3)):
                        for r, s in enumerate(lst):
                            sc[s] = sc.get(s, 0.0) + w / (3.0 + r + 1)
                    L['fuse03'][m] = [s for s, _ in sorted(sc.items(), key=lambda x: -x[1])]
                else:
                    L['fuse03'][m] = L['final'][m]
        mids = sorted(L['e1'])
        R = S85.Ranker([(m, l) for e in L for m, l in L[e].items()], TT)
        rk = {e: np.array([(R.rank(m, L[e][m])[0] or 26) for m in mids], float) for e in L}
        f = lambda r: round(float(np.mean(np.where(r <= 25, 1 / r, 0))), 4)
        out = dict(n_mol=len(mids), n_libmax_lt09=int(sum(libmax[m] < 0.9 for m in mids)))
        out['mrr25'] = {e: f(rk[e]) for e in L}
        out['top1'] = {e: int((rk[e] == 1).sum()) for e in L}
        out['top25'] = {e: int((rk[e] <= 25).sum()) for e in L}
        for other in ('e1', 'e2', 'pc', 'final'):
            x, y = rk['e3'], rk[other]
            mm = (x <= 25) | (y <= 25)
            out[f'spearman_e3_vs_{other}'] = dict(n=int(mm.sum()), rho=round(float(spearmanr(x[mm], y[mm]).correlation), 4) if mm.sum() >= 3 else None,
                                                 only_e3_top1=int(((x == 1) & (y != 1)).sum()), only_other_top1=int(((y == 1) & (x != 1)).sum()))
        d = np.where(rk['fuse03'] <= 25, 1 / rk['fuse03'], 0) - np.where(rk['final'] <= 25, 1 / rk['final'], 0)
        bs = np.random.default_rng(0).choice(len(d), (2000, len(d)))
        out['naive_fuse03_minus_final'] = dict(d=round(float(d.mean()), 4), ci95=[round(float(np.percentile(d[bs].mean(1), q)), 4) for q in (2.5, 97.5)],
                                               up=int((d > 0).sum()), down=int((d < 0).sum()), rr_changed=int((d != 0).sum()))
        res[name] = out
    json.dump(res, open(os.path.join(EV, 'describe.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def stage_qz(a):
    """縮めた判定 (i) 用: 分子ごとの query の埋め込み (head 後 512 次元、正規化) と mol head の重みを numpy で書き出す
    (枠の script は .venv_fwd で Ahmed の casmi を import するので、こちらの casmi.dreams と同居させない)"""
    import torch
    from casmi import dreams as dm
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(os.path.join(OUT, f'heads{a.tag}.pt'), map_location=dev)
    H = heads()
    hs = H(1024 + len(ADDS) + 2).to(dev).eval(); hs.load_state_dict(ck['spec'])
    os.makedirs(os.path.join(OUT, 'qz'), exist_ok=True)
    np.savez(os.path.join(OUT, 'qz', f'mol_head{a.tag}.npz'), **{k: v.detach().cpu().numpy() for k, v in ck['mol'].items()})
    model = dm.load_ssl(os.path.join(MAIN, 'external/dreams/hf/ssl_model.ckpt')).to(dev).eval()
    for panel in a.panel:
        te = pd.read_parquet(a.test if a.test else os.path.join(MAIN, 'processed/p033/panels', panel, 'test.parquet'))
        arrs, mv, own, mids = [], [], [], []
        for m, g in te.groupby('molecule_id', sort=True):
            k0 = len(arrs)
            for r in g.itertuples():
                if r.ionization_mode != 'positive' or not (r.precursor_mz <= 1000):
                    continue
                x = dm.preprocess(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if x is None:
                    continue
                arrs.append(x); mv.append(meta_vec(r.adduct, r.collision_energy_ev)); own.append(len(mids))
            if len(arrs) > k0:
                mids.append(str(m))
            else:
                pass
        own = np.asarray(own)
        emb = dm.embed(model, np.stack(arrs), bs=256, dtype=torch.bfloat16 if dev == 'cuda' else torch.float32, dev=dev)
        with torch.no_grad():
            zs = hs(torch.cat([torch.from_numpy(emb).to(dev).float(), torch.from_numpy(np.stack(mv)).to(dev)], -1)).cpu().numpy()
        Z = np.zeros((len(mids), zs.shape[1]), np.float32)
        for i in range(len(mids)):
            v = zs[own == i].mean(0); Z[i] = v / (np.linalg.norm(v) + 1e-12)
        assert len(mids) > 0 and np.isfinite(Z).all()
        np.savez(os.path.join(OUT, 'qz', f'{panel}{a.tag}.npz'), molecule_id=np.array(mids), z=Z)
        print(f'[qz] {panel} 分子 {len(mids)} / {te.molecule_id.nunique()} (正イオン <= 1000 の spectrum が無い分子は無し)', flush=True)


def _form_chunk(smis):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    out = []
    for x in smis:
        m = Chem.MolFromSmiles(x) if isinstance(x, str) else None
        out.append(CalcMolFormula(m) if m is not None else None)
    return out


def _key_chunk(smis):
    from casmi.metric import metric_key
    return [metric_key(x) for x in smis]


def pchunks(f, xs, workers, chunk=2000):
    xs = list(xs)
    parts = [xs[i:i + chunk] for i in range(0, len(xs), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        return [y for part in ex.map(f, parts) for y in part]


def stage_rkfeat(a):
    """縮めた判定 (ii) の特徴: engine 3 の候補を head の cos で上位 800 に絞り、yj の特徴 (ICE/GL を除く) とラベル (公式 key) を付ける。
    lib_*: 候補の構造 (pool の key) の train の spectrum と query の DreaMS 類似 (生の埋め込みの cos)。an_*: DreaMS 近傍 20 構造との Tanimoto (Morgan 2048)。
    出力: data/processed/p099/rk/<panel>.parquet (git 外、コンペデータ由来)"""
    import torch, pyarrow.parquet as pq
    import torch.nn.functional as F
    from casmi import dreams as dm
    dev = 'cuda'
    t0 = time.time()
    ck = torch.load(os.path.join(OUT, 'heads.pt'), map_location=dev)
    H = heads()
    hs, hm = H(1024 + len(ADDS) + 2).to(dev).eval(), H(NBITS).to(dev).eval()
    hs.load_state_dict(ck['spec']); hm.load_state_dict(ck['mol'])
    model = dm.load_ssl(os.path.join(MAIN, 'external/dreams/hf/ssl_model.ckpt')).to(dev).eval()
    # library: train の DreaMS 埋め込みの行 → 公式 key / 代表 SMILES
    r2i = np.load(os.path.join(MAIN, 'processed/p038/row2idx.npy'))
    tr = pq.read_table(os.path.join(MAIN, 'raw/train.parquet'), columns=['normalized_smiles']).to_pandas()
    tr['idx'] = r2i
    tr = tr[tr.idx >= 0].sort_values('idx')
    assert (tr.idx.values == np.arange(len(tr))).all()
    lk = pd.read_parquet(os.path.join(MAIN, 'processed/label_keys.parquet'), columns=['normalized_smiles', 'metric_key']).drop_duplicates('normalized_smiles')
    lkey = tr.normalized_smiles.map(dict(zip(lk.normalized_smiles, lk.metric_key))).values
    key_codes, row_kc = np.unique(np.asarray([k if isinstance(k, str) else '' for k in lkey]), return_inverse=True)
    KC = {k: i for i, k in enumerate(key_codes) if k}
    first_row = np.full(len(key_codes), -1, np.int64); first_row[row_kc[::-1]] = np.arange(len(row_kc))[::-1]
    lsmi = tr.normalized_smiles.values
    E = np.load(os.path.join(MAIN, 'processed/p038/emb_ssl.npy'), mmap_mode='r')
    SEn = torch.empty((len(E), 1024), dtype=torch.float16, device=dev)
    for s0 in range(0, len(E), 200000):
        SEn[s0:s0 + 200000] = F.normalize(torch.from_numpy(np.asarray(E[s0:s0 + 200000], np.float32)).to(dev), dim=-1).half()
    row_kc_t = torch.from_numpy(row_kc).to(dev)
    TT = {}
    for t in ('e180_all1572', 'mb116'):
        tt = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', t, 'truth.parquet'))
        TT.update({str(m): (k, s_) for m, k, s_ in zip(tt.molecule_id, tt.key, tt.smiles)})
    pool = pd.read_parquet(os.path.join(MAIN, 'external/pub420/ds/casmi26-v2-pool/pool_meta.parquet'), columns=['smiles', 'mass', 'key'])
    po = np.argsort(pool.mass.values); pm = pool.mass.values[po]
    PCD = os.path.join(MAIN, 'external/pubchem-tier')
    pcm = np.load(PCD + '/pc_mass.npy', mmap_mode='r'); pco = np.load(PCD + '/pc_off.npy', mmap_mode='r'); pcs = np.load(PCD + '/pc_smiles.npy', mmap_mode='r')
    print(f'[rkfeat] library {len(E):,} 行・{len(KC):,} 構造 {time.time()-t0:.0f}s', flush=True)
    for panel in a.panel:
        te = pd.read_parquet(os.path.join(MAIN, 'processed/p033/panels', panel, 'test.parquet'))
        rows, Q = [], []
        for m, g in te.groupby('molecule_id', sort=True):
            v = [float(r.precursor_mz) + ADD_SHIFT[r.adduct] for r in g.itertuples() if r.adduct in ADD_SHIFT]
            arr, mv = [], []
            for r in g.itertuples():
                if r.ionization_mode != 'positive' or not (r.precursor_mz <= 1000):
                    continue
                x = dm.preprocess(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
                if x is not None:
                    arr.append(x); mv.append(meta_vec(r.adduct, r.collision_energy_ev))
            if not arr or not v:
                continue
            mass = float(np.median(v))
            emb = torch.from_numpy(dm.embed(model, np.stack(arr), bs=256)).to(dev).float()
            with torch.no_grad():
                qz = F.normalize(hs(torch.cat([emb, torch.from_numpy(np.stack(mv)).to(dev)], -1)).mean(0), dim=-1)
            qe = F.normalize(F.normalize(emb, dim=-1).mean(0), dim=-1).half()
            Q.append(dict(mid=str(m), mass=mass, qz=qz, qe=qe))
        for qi, q in enumerate(Q):
            lo, hi = q['mass'] * (1 - PPM * 1e-6), q['mass'] * (1 + PPM * 1e-6)
            i0, i1 = np.searchsorted(pm, [lo, hi])
            for j in po[i0:i1][:N_POOL]:
                rows.append((qi, pool.smiles.values[j], pool.key.values[j], float(pool.mass.values[j])))
            i0, i1 = np.searchsorted(pcm, [lo, hi]); idx = np.arange(i0, i1)
            if len(idx) > N_PC:
                idx = idx[np.argsort(np.abs(np.asarray(pcm[i0:i1]) - q['mass']))[:N_PC]]
            for i in idx:
                rows.append((qi, bytes(pcs[pco[i]:pco[i + 1]]).decode(), None, float(pcm[i])))
        C = pd.DataFrame(rows, columns=['qi', 'smiles', 'key', 'cmass']).drop_duplicates(['qi', 'smiles']).reset_index(drop=True)
        FP, ok = fps(C.smiles.values, WORKERS)
        sc = np.full(len(C), -9.0, np.float32)
        with torch.no_grad():
            for qi, g in C.groupby('qi'):
                ix = g.index.values
                x = torch.from_numpy(np.unpackbits(FP[ix], axis=1)).to(dev).float()
                sc[ix] = (hm(x) @ Q[qi]['qz']).float().cpu().numpy()
        sc[~ok] = -9.0
        C['msa'] = sc; C['fpi'] = np.arange(len(C))
        C = C[ok].copy()
        C['rk'] = C.groupby('qi').msa.rank(ascending=False, method='first')
        C = C[C.rk <= 800].reset_index(drop=True)
        feat = {c: np.zeros(len(C), np.float32) for c in ('lib_max', 'lib_n', 'an_max', 'an_wmean', 'an_top1', 'ppm')}
        with torch.no_grad():
            for qi, g in C.groupby('qi'):
                q = Q[qi]; ci = g.index.values
                sims = (SEn @ q['qe']).float()
                kc = np.array([KC.get(k, -1) if isinstance(k, str) else -1 for k in g.key.values])
                if (kc >= 0).any():
                    msk = torch.isin(row_kc_t, torch.from_numpy(kc[kc >= 0]).to(dev))
                    rid = torch.nonzero(msk).squeeze(1); rk_ = row_kc_t[rid].cpu().numpy(); rv = sims[rid].cpu().numpy()
                    for t_, k_ in enumerate(kc):
                        if k_ < 0:
                            continue
                        vv = rv[rk_ == k_]
                        if len(vv):
                            feat['lib_max'][ci[t_]] = float(vv.max()); feat['lib_n'][ci[t_]] = float(len(vv))
                top = torch.topk(sims, 300); tk = row_kc[top.indices.cpu().numpy()]; tv = top.values.float().cpu().numpy()
                seen, an_s, an_w = set(), [], []
                for kk, vv in zip(tk, tv):
                    if kk in seen:
                        continue
                    seen.add(kk); an_s.append(lsmi[first_row[kk]]); an_w.append(vv)
                    if len(an_s) == 20:
                        break
                A, _ = fps(an_s, 1)
                A = torch.from_numpy(np.unpackbits(A, axis=1)).to(dev).float()
                B = torch.from_numpy(np.unpackbits(FP[g.fpi.values], axis=1)).to(dev).float()
                inter = B @ A.T; tan = inter / (B.sum(1, keepdim=True) + A.sum(1)[None] - inter).clamp(min=1)
                w = torch.tensor(np.array(an_w), device=dev).clamp(min=0) ** 2
                feat['an_max'][ci] = (tan * w[None]).max(1).values.cpu().numpy()
                feat['an_wmean'][ci] = ((tan * w[None]).sum(1) / w.sum().clamp(min=1e-6)).cpu().numpy()
                feat['an_top1'][ci] = tan[:, 0].cpu().numpy()
                feat['ppm'][ci] = np.abs(g.cmass.values - q['mass']) / q['mass'] * 1e6
        for c, v in feat.items():
            C[c] = v
        C['molecule_id'] = [Q[i]['mid'] for i in C.qi.values]
        # ラベル: 正解と同じ式の候補だけ公式 key を付ける
        fo = pchunks(_form_chunk, C.smiles.values, WORKERS)
        tf = {m: _form_chunk([TT[m][1]])[0] for m in C.molecule_id.unique()}
        same = np.array([f is not None and f == tf[m] for f, m in zip(fo, C.molecule_id.values)])
        ks = pchunks(_key_chunk, C.smiles.values[same], WORKERS, 500)
        C['mkey'] = None
        C.loc[same, 'mkey'] = ks
        C['label'] = (C.mkey.values == np.array([TT[m][0] for m in C.molecule_id.values])).astype(int)
        os.makedirs(os.path.join(OUT, 'rk'), exist_ok=True)
        C.drop(columns=['fpi', 'qi']).to_parquet(os.path.join(OUT, 'rk', f'{panel}.parquet'))
        print(f'[rkfeat] {panel} 分子 {C.molecule_id.nunique()} 行 {len(C):,} 正解あり {int(C.groupby("molecule_id").label.max().sum())} '
              f'{time.time()-t0:.0f}s', flush=True)


RK_FEATS = ['msa', 'rk', 'msa_z', 'msa_gap', 'ppm', 'lib_max', 'lib_n', 'an_max', 'an_wmean', 'an_top1',
            'lib_max_z', 'lib_max_gap', 'an_max_z', 'an_max_gap', 'an_wmean_z', 'an_wmean_gap']


def stage_rank2(a):
    """縮めた判定 (ii): E180 2-fold の LightGBM lambdarank (楽観的な上限) → engine 3 の上位 40 → 最終と 1.0 : 0.19 の融合 (lib_max < 0.9)。
    規則 p099-s1-rule の (ii)。出力 experiments/evidence/p099-s1/ii.json"""
    import pickle, zlib
    import lightgbm as lgb
    import p085_score as S85
    S85.WORKERS = WORKERS
    TT = S85.truth_tables()
    D = {p: pd.read_parquet(os.path.join(OUT, 'rk', f'{p}.parquet')) for p in ('e180_400', 'e180_rest1172', 'mb116')}
    E = pd.concat([D['e180_400'], D['e180_rest1172']], ignore_index=True)
    M = D['mb116']
    for X in (E, M):
        g = X.groupby('molecule_id')
        for f in ('msa', 'lib_max', 'an_max', 'an_wmean'):
            X[f + '_z'] = (X[f] - g[f].transform('mean')) / (g[f].transform('std') + 1e-6)
            X[f + '_gap'] = g[f].transform('max') - X[f]
    E['half'] = [zlib.crc32(m.encode()) % 2 for m in E.molecule_id.values]
    prm = dict(objective='lambdarank', metric='ndcg', num_leaves=31, learning_rate=0.05, min_data_in_leaf=20, verbose=-1,
               deterministic=True, force_row_wise=True, seed=0, num_threads=WORKERS, lambdarank_truncation_level=40)
    models = {}
    E['score'] = np.nan
    for h in (0, 1):
        T = E[E.half == h].sort_values(['molecule_id', 'rk'])
        grp = T.groupby('molecule_id', sort=False).size().values
        models[h] = lgb.train(prm, lgb.Dataset(T[RK_FEATS], T.label, group=grp), num_boost_round=300)
        P = E.half == 1 - h
        E.loc[P, 'score'] = models[h].predict(E.loc[P, RK_FEATS])
    M['score'] = (models[0].predict(M[RK_FEATS]) + models[1].predict(M[RK_FEATS])) / 2
    # engine 3 の上位 40 (公式 key で重複除去: 上位 80 の文字列に key を付ける)
    lists = {}
    for X in (E, M):
        X = X.sort_values(['molecule_id', 'score'], ascending=[True, False])
        top = X.groupby('molecule_id').head(80)
        kk = dict(zip(top.smiles.unique(), pchunks(_key_chunk, top.smiles.unique(), WORKERS, 500)))
        for m, g in top.groupby('molecule_id'):
            out, seen = [], set()
            for s_ in g.smiles.values:
                k = kk.get(s_)
                if k is None or k in seen:
                    continue
                seen.add(k); out.append(s_)
                if len(out) == 40:
                    break
            lists[m] = out
    res = {}
    for name, panels in (('E180', ('e180_400', 'e180_rest1172')), ('MB116', ('mb116',))):
        L = {k: {} for k in ('final', 'e3', 'fuse')}
        for panel in panels:
            I = pickle.load(open(os.path.join(MAIN, 'processed/p097/inputs', f'{panel}.pkl'), 'rb'))
            V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
            V = V[(V.arm == 'B') & (V.variant == 'post')].set_index('molecule_id').smiles
            for m in I['mids']:
                m = str(m)
                fin = S85.toks(V[m]); e3 = lists.get(m, [])
                L['final'][m] = fin; L['e3'][m] = e3
                if float(I['BASE'][m][2]) < 0.9 and e3:
                    sc = {}
                    for lst, w in ((fin, 1.0), (e3, 0.19)):
                        for r, s_ in enumerate(lst, 1):
                            sc[s_] = sc.get(s_, 0.0) + w / (3.0 + r)
                    L['fuse'][m] = [s_ for s_, _ in sorted(sc.items(), key=lambda x: -x[1])]
                else:
                    L['fuse'][m] = fin
        mids = sorted(L['final'])
        R = S85.Ranker([(m, l) for e in L for m, l in L[e].items()], TT)
        rk = {e: np.array([(R.rank(m, L[e][m])[0] or 26) for m in mids], float) for e in L}
        rrv = {e: np.where(rk[e] <= 25, 1 / rk[e], 0) for e in rk}
        d = rrv['fuse'] - rrv['final']
        bs = np.random.default_rng(0).choice(len(d), (2000, len(d)))
        res[name] = dict(n_mol=len(mids), mrr25={e: round(float(v.mean()), 4) for e, v in rrv.items()},
                         top1={e: int((rk[e] == 1).sum()) for e in rk},
                         delta=round(float(d.mean()), 5), ci95=[round(float(np.percentile(d[bs].mean(1), q)), 5) for q in (2.5, 97.5)],
                         up=int((d > 0).sum()), down=int((d < 0).sum()), touched=int((d != 0).sum()),
                         passed=bool(d.mean() >= 0))
    res['pass_ii'] = bool(res['E180']['passed'] and res['MB116']['passed'])
    res['feature_importance_gain'] = {f: round(float(v), 1) for f, v in zip(RK_FEATS, models[0].feature_importance('gain'))}
    os.makedirs(os.path.join(ROOT, 'experiments/evidence/p099-s1'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'experiments/evidence/p099-s1/ii.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['train', 'infer', 'score', 'describe', 'qz', 'rkfeat', 'rank2'])
    ap.add_argument('--panel', action='append')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--lib-time', action='store_true')
    ap.add_argument('--exclude-lib', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--seed', type=int, default=-1)
    ap.add_argument('--test', default='')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--bs', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    dict(train=stage_train, infer=stage_infer, score=stage_score, describe=stage_describe, qz=stage_qz, rkfeat=stage_rkfeat, rank2=stage_rank2)[a.stage](a)


if __name__ == '__main__':
    main()
