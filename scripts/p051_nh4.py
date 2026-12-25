"""PROP-051: [M+NH4]+ のスペクトルを [M+H]+ 相当として読み替えると、[M+H]+ 主体で学習した自前 FPNet (F100) の知識を転用できるか。
再学習なし・CPU のみ。物差しは PROP-048 と同じ (F100 の molecule logits z で Ahmed の PubChem 索引 ±10 ppm の窓の正解の ll 順位)
に、pool_v1 の ±10 ppm の窓 (正解と同じ casmi.metric key の行は除く) と bit AUC を足す。窓の中心は正解の exact mass。

stage:
  calib  train の enveda-180 (fold 0-4) の [M+H]+ spectrum 5,000 本で、precursor peak の ppm のずれと相対強度 (D2 の上限の元)。結果を見る前に固定する値
  count  対象数 (J-np / J-e180 / E180 の [M+NH4]+ を持つ分子、そのうち [M+H]+ も持つ分子)。結果は見ない
  diag   Step 1: [M+NH4]+ の spectrum ごとの NH3 脱離ピーク・intact precursor・ピーク数・CE・同じ分子の [M+H]+ との cosine
  rank   Step 2: z の変種ごとの PubChem 窓・pool 窓の順位・bit AUC・z_MH との相関

z の変種 (NH4 の行にだけ当てる。他の adduct の行はそのまま):
  A   現状 (注記 [M+NH4]+・precursor そのまま)
  B   注記だけ [M+H]+ (PROP-046 の lbl)
  C   注記 [M+H]+・precursor − NH3 (17.026549)。prep_peaks の「precursor + 1.5 Da 超を除く」も新しい precursor で効く (intact の NH4 precursor は落ちる)
  D1  C + NH3 脱離ピーク (旧 precursor − NH3 の ±TOL_PPM) を除く
  D2  C + NH3 脱離ピークの相対強度を CAP (calib の [M+H]+ の precursor peak の相対強度の中央値) で頭打ち
group (z を作る spectrum の集合):
  nh4  NH4 の行だけ (先頭 16 本) → 変種 A/B/C/D1/D2 (主の読み = 読み替えの効き目そのもの)
  full 分子の先頭 16 行 (本番に近い。NH4 の行だけ変種を当てる) → 変種 A/C/D1/D2。J-np の full_A は PROP-048 の all と同じ (identity)
  mh   [M+H]+ の行だけ (先頭 16 本、両方ある分子だけ) → 参照
出力: data/processed/p051/{tasks_meta,ranks,spec_diag}.parquet、experiments/evidence/p051/{calib,count,run_meta}.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_gpu/bin/python scripts/p051_nh4.py --stage rank
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402  Ahmed の窓・AUC・F100 の重みのパス
import p048_np as p48  # noqa: E402  train の行の読み出し・exact mass・PubChem 窓の順位 (work)
from casmi.channels import pubfp  # noqa: E402

SPLIT = os.path.join(ROOT, 'data/processed/splits/split_v2')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
POOL = os.path.join(ROOT, 'data/processed/candidate_db/pool_v1/pool.parquet')
POOL_FP = os.path.join(ROOT, 'data/processed/p008/p1/pool_v1_fp6930.npy')
OUTD = os.path.join(ROOT, 'data/processed/p051')
EV = os.path.join(ROOT, 'experiments/evidence/p051')
NH3 = 17.026549          # 14.003074 + 3 × 1.007825
HPLUS = 1.007276
NH4 = '[M+NH4]+'
MH = '[M+H]+'
TOL_PPM = 20.0           # p051-prereg で固定: train の enveda-180 [M+H]+ の precursor peak のずれ 1-99% = −18〜+14 ppm (calib、±10 では 1 割落とす)
COS_TOL = 0.01           # cosine のピーク対応 (Da)
PPM = 10.0               # 窓 (PubChem・pool とも)
VARS_NH4 = ['A', 'B', 'C', 'D1', 'D2']
VARS_FULL = ['A', 'C', 'D1', 'D2']
COLS = p48.COLS


def calib_cap():
    j = json.load(open(os.path.join(EV, 'calib.json')))
    return float(j['cap_rel'])


# ---------------------------------------------------------------- spectrum の変換
def nh3_peak(mz, prec, tol_ppm=TOL_PPM):
    """NH3 脱離ピーク (prec − NH3) の ±tol_ppm に入るピークの index の配列。"""
    t = prec - NH3
    return np.where(np.abs(mz - t) <= t * tol_ppm * 1e-6)[0]


def transform(df, var, cap):
    """df: spectrum の表 (COLS)。NH4 の行にだけ変種 var を当てた写しを返す。"""
    if var == 'A':
        return df.reset_index(drop=True)
    out = df.copy().reset_index(drop=True)
    for i in np.where(out.adduct.values == NH4)[0]:
        prec = float(out.at[i, 'precursor_mz'])
        out.at[i, 'adduct'] = MH
        if var == 'B':
            continue
        out.at[i, 'precursor_mz'] = prec - NH3
        if var in ('D1', 'D2'):
            mz = np.asarray(out.at[i, 'ms2_mzs'], np.float64); it = np.asarray(out.at[i, 'ms2_normalized_intensities'], np.float64)
            ix = nh3_peak(mz, prec)
            if len(ix):
                if var == 'D1':
                    keep = np.ones(len(mz), bool); keep[ix] = False
                    mz, it = mz[keep], it[keep]
                else:
                    rel = it / it.max()
                    it = it.copy(); it[ix] = np.minimum(rel[ix], cap) * it.max()
                out.at[i, 'ms2_mzs'] = mz; out.at[i, 'ms2_normalized_intensities'] = it
    return out


# ---------------------------------------------------------------- calib
def stage_calib():
    os.makedirs(EV, exist_ok=True)
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct', 'instrument_type'])
    rows = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    grp = pd.read_parquet(os.path.join(SPLIT, 'groups.parquet'), columns=['group_id', 'fold'])
    m = meta.merge(rows, on='row').merge(grp, on='group_id')
    out = {}
    for add in (MH, NH4):
        a = m[(m.ingest_lib == 'enveda-180') & (m.adduct == add) & m.fold.isin(list('01234'))]
        pick = np.sort(np.random.default_rng(51).choice(a.row.values, min(5000, len(a)), replace=False))
        T = p48.read_train_rows(pick)
        ppm, rel, nh3rel = [], [], []
        for r in T.itertuples():
            mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
            if len(mz) == 0 or it.max() <= 0:
                continue
            p = float(r.precursor_mz)
            j = int(np.argmin(np.abs(mz - p))); d = (mz[j] - p) / p * 1e6
            if abs(d) <= 50:
                ppm.append(d)
            ok = abs(d) <= TOL_PPM
            rel.append(float(it[j] / it.max()) if ok else 0.0)
            if add == NH4:
                ix = nh3_peak(mz, p)
                nh3rel.append(float(it[ix].max() / it.max()) if len(ix) else 0.0)
        rel = np.asarray(rel); ppm = np.asarray(ppm)
        o = dict(n=len(rel), n_pool=int(len(a)), prec_present=round(float((rel > 0).mean()), 4),
                 prec_rel_med_present=round(float(np.median(rel[rel > 0])), 4) if (rel > 0).any() else None,
                 prec_rel_med_all=round(float(np.median(rel)), 4),
                 ppm_q=[round(float(x), 2) for x in np.percentile(ppm, [1, 5, 50, 95, 99])] if len(ppm) else None,
                 frac_within_tol=round(float((np.abs(ppm) <= TOL_PPM).sum() / max(len(rel), 1)), 4))
        if add == NH4:
            nh3rel = np.asarray(nh3rel)
            o.update(nh3_present=round(float((nh3rel > 0).mean()), 4), nh3_rel_med_present=round(float(np.median(nh3rel[nh3rel > 0])), 4)
                     if (nh3rel > 0).any() else None)
        out[add] = o
    out['cap_rel'] = out[MH]['prec_rel_med_present']
    out['note'] = 'cap_rel = train の enveda-180 fold 0-4 の [M+H]+ で、precursor peak (±TOL_PPM) がある spectrum の相対強度 (最大 = 1) の中央値。D2 の上限'
    json.dump(out, open(os.path.join(EV, 'calib.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- task
def build_tasks():
    """分子ごとに nh4 / full / mh の spectrum 表。J-np・J-e180 は train の行、E180 は外部 panel の test 表。"""
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct'])
    rows = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    meta = meta.merge(rows, on='row')
    plan, need = [], []
    for pname, lib in (('J-np', 'enveda-np-examples'), ('J-e180', 'enveda-180')):
        P = pan[pan.panel == pname].set_index('group_id')
        a = meta[(meta.ingest_lib == lib) & meta.group_id.isin(P.index)].sort_values('row')
        for gid, s in a.groupby('group_id', sort=True):
            nh = s[s.adduct == NH4].row.head(16).tolist()
            if not nh:
                continue
            full = s.row.head(16).tolist(); mh = s[s.adduct == MH].row.head(16).tolist()
            plan.append((pname, P.at[gid, 'molecule_id'], P.at[gid, 'truth_smiles'], dict(nh4=nh, full=full, mh=mh), sorted(set(s.adduct))))
            need += nh + full + mh
    T = p48.read_train_rows(np.asarray(need))
    tasks = []
    for pname, mid, tsmi, rr, adds in plan:
        g = {k: T.loc[v, COLS].reset_index(drop=True) for k, v in rr.items() if v}
        tasks.append(dict(panel=pname, molecule_id=mid, tsmi=tsmi, groups=g, adducts='|'.join(adds), has_mh=MH in adds))
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet')) for p in ('e180_400', 'e180_rest1172')], ignore_index=True)
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in ('e180_400', 'e180_rest1172')]).set_index('molecule_id')
    for mid, s in te.groupby('molecule_id', sort=True):
        s = s.reset_index(drop=True)
        if not (s.adduct == NH4).any():
            continue
        g = dict(nh4=s[s.adduct == NH4].head(16)[COLS], full=s.head(16)[COLS])
        if (s.adduct == MH).any():
            g['mh'] = s[s.adduct == MH].head(16)[COLS]
        tasks.append(dict(panel='E180', molecule_id=mid, tsmi=truth.at[mid, 'smiles'], groups={k: v.reset_index(drop=True) for k, v in g.items()},
                          adducts='|'.join(sorted(set(s.adduct))), has_mh=bool((s.adduct == MH).any())))
    for t in tasks:
        t['target'], t['charge'] = p48.exact_mass(t['tsmi'])
        assert (t['groups']['nh4'].adduct == NH4).all() and len(t['groups']['nh4']) > 0
    return tasks


def stage_count():
    os.makedirs(EV, exist_ok=True)
    tasks = build_tasks()
    df = pd.DataFrame([dict(panel=t['panel'], has_mh=t['has_mh'], n_nh4=len(t['groups']['nh4']), n_full=len(t['groups']['full']),
                            nh4_in_full=int((t['groups']['full'].adduct == NH4).sum()),
                            pos_only_nh4=all(a == NH4 or a.endswith('-') for a in t['adducts'].split('|'))) for t in tasks])
    out = {}
    for p, s in df.groupby('panel'):
        out[p] = dict(n_mol=len(s), has_mh=int(s.has_mh.sum()), no_mh=int((~s.has_mh).sum()),
                      no_mh_pos_only_nh4=int((~s.has_mh & s.pos_only_nh4).sum()), n_nh4_spec=int(s.n_nh4.sum()),
                      nh4_spec_per_mol_med=float(s.n_nh4.median()), full_without_nh4=int((s.nh4_in_full == 0).sum()))
    json.dump(out, open(os.path.join(EV, 'count.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- Step 1 (spectrum ごとの診断)
def _prep_sqrt(mz, it, upto):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    k = (mz <= upto) & (it > 0)
    mz, it = mz[k], it[k]
    if len(mz) == 0:
        return mz, it
    return mz, np.sqrt(it / it.max())


def cosine(a, b, tol=COS_TOL):
    """ピーク対応 (|Δm/z| ≤ tol、積の大きい順の貪欲) の cosine。入力は (mz, √強度)。"""
    (ma, ia), (mb, ib) = a, b
    if len(ma) == 0 or len(mb) == 0:
        return np.nan
    i, j = np.where(np.abs(ma[:, None] - mb[None, :]) <= tol)
    if len(i) == 0:
        return 0.0
    o = np.argsort(-(ia[i] * ib[j])); ua, ub, s = set(), set(), 0.0
    for k in o:
        if i[k] in ua or j[k] in ub:
            continue
        ua.add(i[k]); ub.add(j[k]); s += ia[i[k]] * ib[j[k]]
    return float(s / (np.linalg.norm(ia) * np.linalg.norm(ib)))


def stage_diag(tasks=None):
    tasks = tasks or build_tasks()
    rows = []
    for t in tasks:
        mhp = t['target'] + HPLUS
        mh_specs = []
        if 'mh' in t['groups']:
            for r in t['groups']['mh'].itertuples():
                mh_specs.append((_prep_sqrt(r.ms2_mzs, r.ms2_normalized_intensities, mhp + 1.5), pubfp.ce_value(r.collision_energy_ev)))
        for k, r in enumerate(t['groups']['nh4'].itertuples()):
            mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
            prec = float(r.precursor_mz)
            rel = it / it.max() if len(it) and it.max() > 0 else it
            ix = nh3_peak(mz, prec)
            jp = np.where(np.abs(mz - prec) <= prec * TOL_PPM * 1e-6)[0]
            nh3_rel = float(rel[ix].max()) if len(ix) else 0.0
            d = dict(panel=t['panel'], molecule_id=t['molecule_id'], k=k, prec=prec, target=t['target'], has_mh=t['has_mh'],
                     n_peaks=int(len(mz)), n_peaks_prepA=int(len(pubfp.prep_peaks(mz, it, prec)[0])),
                     n_peaks_prepC=int(len(pubfp.prep_peaks(mz, it, prec - NH3)[0])), ce=pubfp.ce_value(r.collision_energy_ev),
                     nh3_present=bool(len(ix)), nh3_rel=nh3_rel, nh3_is_base=bool(len(ix)) and nh3_rel >= 0.999,
                     nh3_ppm=float((mz[ix[np.argmax(rel[ix])]] - (prec - NH3)) / (prec - NH3) * 1e6) if len(ix) else np.nan,
                     intact_present=bool(len(jp)), intact_rel=float(rel[jp].max()) if len(jp) else 0.0,
                     frac_int_above_mh=float(it[mz > prec - NH3 + 1.5].sum() / it.sum()) if it.sum() > 0 else np.nan,
                     prec_ppm_vs_exact=float((prec - 18.033823 - t['target']) / t['target'] * 1e6))
            if mh_specs:
                q = _prep_sqrt(mz, it, mhp + 1.5)
                q_nop = (q[0][np.abs(q[0] - mhp) > COS_TOL], q[1][np.abs(q[0] - mhp) > COS_TOL])
                cs = [cosine(q, s) for s, _ in mh_specs]
                cf = [cosine(q_nop, (s[0][np.abs(s[0] - mhp) > COS_TOL], s[1][np.abs(s[0] - mhp) > COS_TOL])) for s, _ in mh_specs]
                ce_d = [abs(d['ce'] - c) for _, c in mh_specs]
                d.update(cos_mh_max=float(np.nanmax(cs)), cos_mh_frag_max=float(np.nanmax(cf)),
                         cos_mh_ce_near=float(cs[int(np.argmin(ce_d))]), n_mh_spec=len(mh_specs))
            rows.append(d)
    df = pd.DataFrame(rows)
    os.makedirs(OUTD, exist_ok=True)
    df.to_parquet(os.path.join(OUTD, 'spec_diag.parquet'), index=False)
    print(f'[p051 diag] {len(df)} spectra', flush=True)
    return df


# ---------------------------------------------------------------- Step 2 (z と順位)
def molecule_z(groups, pairs):
    offs = np.cumsum([0] + [len(g) for g in groups])
    acc = None; stats = []
    for sp, mp in pairs:
        nets = pubfp.load_pair(sp, mp, device='cpu')
        lg, st = pubfp.pair_logits(groups, nets, device='cpu')
        stats.append(st)
        mol = np.stack([lg[offs[k]:offs[k + 1]].mean(0) for k in range(len(groups))])
        acc = mol if acc is None else acc + mol
    Z = acc / len(pairs)
    bad = ~(np.isfinite(Z).all(1) & (np.abs(Z).sum(1) > 0))
    assert not bad.any(), f'logits が 0 / NaN の group {np.where(bad)[0][:10]}'
    return Z, stats


_P = {}


def pool_init():
    g2.init()
    p = pd.read_parquet(POOL, columns=['key', 'mass'])
    _P['mass'] = p.mass.to_numpy(); _P['key'] = p.key.to_numpy()
    _P['fp'] = np.load(POOL_FP, mmap_mode='r')


def _ranks(F, tf, z, keys_same_fp=None):
    """正解の ll 順位。正解と FP が同一の候補は ll が数学的に同値で、float の丸めで上下が入れ替わる (run1 の R0 不通過の原因)
    → 同一 FP の候補は同点として別に数える。opt = 1 + (FP が違い ll が上の候補数)、pess = opt + 同点のうち正解と key が違う候補数
    (eval-protocol §4: 同点は悲観的に。正解自身の重複 = 同じ key は数えない)。"""
    z = z.astype(np.float32)
    lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    w = lp - ln
    same = (F == tf[None, :]).all(1) if len(F) else np.zeros(0, bool)
    ll = F @ w if len(F) else np.zeros(0, np.float32)
    tll = float(tf @ w)
    opt = int(1 + ((ll > tll) & ~same).sum())
    n_other = int(same.sum()) if keys_same_fp is None else int(sum(keys_same_fp))
    return opt, opt + n_other, int(same.sum())


def work(task):
    from casmi.metric import metric_key
    k, target, tsmi, zs = task
    bits = g2._W['bits']
    tf = pubfp._fp_one(tsmi)[bits].astype(np.float32)
    tkey = metric_key(tsmi)
    # PubChem 窓 (Ahmed、±10 ppm、PROP-048 と同じ窓)
    smis = g2.window(float(target))
    F, S = [], []
    for s_ in smis:
        f = pubfp._fp_one(s_)
        if f is not None:
            F.append(f[bits]); S.append(s_)
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    same = (F == tf[None, :]).all(1) if len(F) else np.zeros(0, bool)
    other = [metric_key(S[j]) != tkey for j in np.where(same)[0]]      # 同一 FP の候補のうち正解と別の key
    out = dict(k=k, n_window=len(smis), n_fp=len(F), n_same_fp=int(same.sum()), n_same_fp_other=int(sum(other)))
    for name, z in zs.items():
        out[f'{name}_ll_rank_opt'], out[f'{name}_ll_rank'], _ = _ranks(F, tf, z, other)
        out[f'{name}_bit_auc'] = g2._auc(z.astype(np.float32), tf)
    # pool 窓 (pool_v1 ±10 ppm、正解と同じ key の行は除く。同一 FP の行は全部同点 = 悲観的に数える)
    tol = target * PPM * 1e-6
    a = int(np.searchsorted(_P['mass'], target - tol, 'left')); b = int(np.searchsorted(_P['mass'], target + tol, 'right'))
    keep = np.where(_P['key'][a:b] != tkey)[0] + a
    Fp = np.unpackbits(np.asarray(_P['fp'][keep]), axis=1)[:, :pubfp.N_BITS_PUB].astype(np.float32) if len(keep) else \
        np.zeros((0, pubfp.N_BITS_PUB), np.float32)
    out['n_pool'] = int(len(keep)); out['pool_has_truth'] = bool(b - a > len(keep))
    for name, z in zs.items():
        out[f'{name}_pool_rank_opt'], out[f'{name}_pool_rank'], out['n_pool_same_fp'] = _ranks(Fp, tf, z)
    return out


def stage_rank():
    t0 = time.time()
    import torch
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    torch.set_num_threads(int(os.environ.get('P051_TORCH_THREADS', '8')))
    os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    cap = calib_cap()
    tasks = build_tasks()
    if os.environ.get('P051_SMOKE'):                       # 配線の確認だけ (各 panel 先頭 2 分子、出力は smoke/)
        tasks = [t for p in ('J-np', 'J-e180', 'E180') for t in [x for x in tasks if x['panel'] == p][:2]]
        globals()['OUTD'] = os.path.join(OUTD, 'smoke'); globals()['EV'] = OUTD; os.makedirs(OUTD, exist_ok=True)
    stage_diag(tasks)
    # D で変わった spectrum の数 (D が A・C と同じでも配線切れと区別するため)
    nd = dict(n_nh4_spec=0, d1_changed=0, d2_changed=0)
    for t in tasks:
        g = t['groups']['nh4']
        for v, key in (('D1', 'd1_changed'), ('D2', 'd2_changed')):
            c, x = transform(g, 'C', cap), transform(g, v, cap)
            nd[key] += sum(int(len(a) != len(b) or not np.array_equal(a, b))
                           for a, b in zip(c.ms2_normalized_intensities, x.ms2_normalized_intensities))
        nd['n_nh4_spec'] += len(g)
    print(f'[p051] D の変化 {nd}', flush=True)
    flat = []                                            # (task index, z 名, DataFrame)
    for i, t in enumerate(tasks):
        G = t['groups']
        for v in VARS_NH4:
            flat.append((i, f'nh4_{v}', transform(G['nh4'], v, cap)))
        for v in VARS_FULL:
            flat.append((i, f'full_{v}', transform(G['full'], v, cap)))
        if 'mh' in G:
            flat.append((i, 'mh', G['mh']))
    # 変換の検査: B は注記だけ、C は precursor が NH3 だけずれる、D1 は 1 本以上のピークが減る分子がある
    print(f'[p051] tasks {len(tasks)} groups {len(flat)} {time.time()-t0:.0f}s', flush=True)
    Z, st = molecule_z([g for _, _, g in flat], g2.F100)
    print(f'[p051] logits f100 {st} {time.time()-t0:.0f}s', flush=True)
    zs = [dict() for _ in tasks]
    for k, (i, name, _) in enumerate(flat):
        zs[i][name] = Z[k]
    for i, t in enumerate(tasks):                         # 変種が z を本当に変えたか (配線切れの検出)
        assert not np.allclose(zs[i]['nh4_A'], zs[i]['nh4_C']), (t['molecule_id'], 'C が A と同じ')
    mt = pd.DataFrame([dict(k=i, panel=t['panel'], molecule_id=t['molecule_id'], tsmi=t['tsmi'], target=t['target'], charge=t['charge'],
                            adducts=t['adducts'], has_mh=t['has_mh'], n_nh4=len(t['groups']['nh4']), n_full=len(t['groups']['full']),
                            n_mh=len(t['groups']['mh']) if 'mh' in t['groups'] else 0,
                            **{f'r_{n}_mh': float(np.corrcoef(zs[i][n], zs[i]['mh'])[0, 1]) if 'mh' in zs[i] else np.nan
                               for n in [f'nh4_{v}' for v in VARS_NH4] + [f'full_{v}' for v in VARS_FULL]})
                       for i, t in enumerate(tasks)])
    mt.to_parquet(os.path.join(OUTD, 'tasks_meta.parquet'), index=False)
    np.savez_compressed(os.path.join(OUTD, 'z.npz'), **{f'{i}__{n}': z.astype(np.float32) for i, d in enumerate(zs) for n, z in d.items()})
    jobs = [(i, t['target'], t['tsmi'], zs[i]) for i, t in enumerate(tasks)]
    rows = []
    with get_context('fork').Pool(workers, initializer=pool_init) as P:
        for n, r in enumerate(P.imap_unordered(work, jobs, chunksize=1)):
            rows.append(r)
            if (n + 1) % 50 == 0:
                print(f'  {n+1}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).sort_values('k')
    assert len(df) == len(tasks)
    df.to_parquet(os.path.join(OUTD, 'ranks.parquet'), index=False)
    json.dump(dict(n_tasks=len(tasks), n_groups=len(flat), logits_stats=st, cap_rel=cap, d_changed=nd, empty_window=int((df.n_window == 0).sum()),
                   empty_pool=int((df.n_pool == 0).sum()), secs=round(time.time() - t0)),
              open(os.path.join(EV, 'run_meta.json'), 'w'), indent=1, default=str)
    print(f'[p051] DONE rank {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['calib', 'count', 'diag', 'rank'], required=True)
    a = ap.parse_args()
    dict(calib=stage_calib, count=stage_count, diag=stage_diag, rank=stage_rank)[a.stage]()
