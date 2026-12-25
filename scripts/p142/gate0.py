"""PROP-142 gate 0 (起案の段): スペクトルと候補構造の対を直接採点する公開の模型 (sanpier 型) が、δ の決定の対
(正解 対 δ の最上位) を見分けるか、指紋の点 (fz) が外す対を補うかを、模型の学習外の組で測る。検証だけ (提出物に入れない)。

段 (venv が違うので 3 つに分ける):
  --stage prep  (.venv、CPU 数分): δ@up1 のまとめた C (8 seed の確率の平均) で 7 lane の候補を並べ、決定の対を作る。
                 正解の key を公開の模型の学習の構造 (molecules.parquet の train / validation) と照合し、組 (S_C2・S_C1x・S_MM2) と
                 使う重み (best_validation / final) を分子ごとに決める。模型の値は見ない
                 → data/processed/p142/g0/{pairs.parquet,mols.parquet} と experiments/evidence/p142-g0/prep.json
  --stage score (.venv_gpu の torch、CPU 可): 組に入った分子の全候補を公開の模型で採点 (Ahmed の長い学習版を主、sanpier v1 を記述)。
                 点を 2 つの項 (埋め込みの内積 ctr・指紋の頭 fph) に分けて保存 → data/processed/p142/g0/mscore.parquet
  --stage judge (.venv、CPU): 決定の対の正答率・補い合い・gate の規則 (PROP §3、rule.json に値の前に固定) → evidence/p142-g0/g0.json
usage:
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p142/gate0.py --stage prep
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_gpu/bin/python scripts/p142/gate0.py --stage score
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p142/gate0.py --stage judge
"""
import argparse, hashlib, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
EXT = os.path.realpath(os.path.join(ROOT, 'data/external/p142_pairscore'))
OUT = os.path.join(PR, 'p142/g0')
EVR = os.path.join(ROOT, 'experiments/evidence/p142-g0')
FEAT = os.path.join(PR, 'p134/feat')
MODELS = os.path.join(PR, 'p134/fit/models')
FIT_RULE = os.path.join(ROOT, 'experiments/evidence/p134-base/fit_rule.json')
LANES = ['ev1', 'mb32', 'e180_400', 'e180_rest1172', 'mm2a_0', 'mm2a_1', 'mm2a_2']
COMP = {'mb32': ['p111/judge/comp/mb32'], 'e180_400': ['p033/panels/e180_400'],
        'e180_rest1172': ['p105/s1/comp/rest_0', 'p105/s1/comp/rest_1', 'p105/s1/comp/rest_2'],
        'mm2a_0': ['p111/judge/comp/mm2a_0'], 'mm2a_1': ['p111/judge/comp/mm2a_1'], 'mm2a_2': ['p111/judge/comp/mm2a_2']}
GUARD_LANE = {'mb32': ['mb32'], 'e180_400': ['e180_400'], 'e180_rest1172': ['rest_0', 'rest_1', 'rest_2'],
              'mm2a_0': ['mm2a_0'], 'mm2a_1': ['mm2a_1'], 'mm2a_2': ['mm2a_2']}
BUNDLE = {'ahmed': os.path.join(EXT, 'ahmed_long'), 'sanpier': os.path.join(EXT, 'sanpier_v1/casmi_spectrum_model_v1')}
SHA = {('ahmed', 'final'): '38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80',
       ('ahmed', 'best_validation'): 'f14548fbeebd504374addb04ad558e5a5d65f51da549ab0aabccea2a0b603ee2',
       ('sanpier', 'final'): '44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642',
       ('sanpier', 'best_validation'): '969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'}
T0 = time.time()


def log(*a):
    print(f'[p142 g0 {time.time()-T0:.0f}s]', *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------- prep
def delta_scores(F, feats, boosters):
    return np.mean([b.predict(F[feats]) for b in boosters], axis=0)


def order_lane(F, score):
    """p120_fit.ranks と同じ並び (点の降順、同点は A_a の順位、metric key で重複を除く)。分子ごとに順位つきの行を返す"""
    D = F.assign(dscore=score, k=F.mkey.fillna('#' + F.key))
    D = D.sort_values(['molecule_id', 'dscore', 'A_a_rank'], ascending=[True, False, True], kind='stable')
    D = D.drop_duplicates(['molecule_id', 'k'], keep='first').copy()
    D['drank'] = D.groupby('molecule_id').cumcount() + 1
    return D


def stage_prep():
    import lightgbm as lgb
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import metric_key
    os.makedirs(OUT, exist_ok=True); os.makedirs(EVR, exist_ok=True)
    R = json.load(open(FIT_RULE))
    feats, seeds = R['features'], R['seeds_base']
    assert len(seeds) == 8 and len(feats) == 150
    boosters = [lgb.Booster(model_file=os.path.join(MODELS, f'delta_up1_s{s}.txt')) for s in seeds]
    # 公開の模型の学習の構造 (sanpier の prepare.py の分割、Ahmed も同じ seed の sha256)
    MO = pd.read_parquet(os.path.join(BUNDLE['sanpier'], 'molecules.parquet'), columns=['key', 'split'])
    assert MO.key.is_unique and len(MO) == 273833
    split_of = dict(zip(MO.key, MO.split))
    AV = pd.read_csv(os.path.join(BUNDLE['ahmed'], 'validation_predictions.csv'), usecols=['key'])
    av_in_val = float(AV.key.map(split_of).eq('validation').mean())
    assert av_in_val == 1.0, f'Ahmed の holdout が sanpier の validation と食い違う ({av_in_val})'
    # 塊 (EV1 は roles_v1 の cluster、守りは p119 の cl)
    EM = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/meta.parquet'))
    ST = pd.read_parquet(os.path.join(PR, 'splits/roles_v1/structs.parquet'), columns=['group_id', 'cluster'])
    EM = EM.merge(ST, on='group_id', how='left', validate='many_to_one')
    assert len(EM) == 1571 and EM.cluster.notna().all()
    GS = pd.read_parquet(os.path.join(PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'cl'])
    GS['molecule_id'] = GS.molecule_id.astype(str)
    pairs, mols = [], []
    for lane in LANES:
        F = pd.read_parquet(os.path.join(FEAT, f'{lane}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        assert F.y.any() and F[F.y].smiles.notna().all(), lane
        n_nosmi = int(F.smiles.isna().sum())   # 正解でない候補の数本 (ev1 7・mb32 1) は SMILES が無い = 模型の点は付かない
        D = order_lane(F, delta_scores(F, feats, boosters))
        # 正解の key (metric key)。候補に居ない分子は panel の truth から
        if lane == 'ev1':
            tk = dict(zip(EM.molecule_id.astype(str), EM.key.astype(str)))
            lay = dict(zip(EM.molecule_id.astype(str), EM.layer)); cl = dict(zip(EM.molecule_id.astype(str), EM.cluster.astype(str)))
        else:
            T = pd.concat([pd.read_parquet(os.path.join(PR, c, 'truth.parquet')) for c in COMP[lane]])
            T['molecule_id'] = T.molecule_id.astype(str)
            tk = {m: metric_key(s) for m, s in zip(T.molecule_id, T.smiles)}
            g = GS[GS.lane.isin(GUARD_LANE[lane])]
            cl = dict(zip(g.molecule_id, g.cl.astype(str)))
            lay = {m: {'mb32': 'C2a', 'e180_400': 'C2b', 'e180_rest1172': 'C2b'}.get(lane, 'C1') for m in tk}
        for m, Dm in D.groupby('molecule_id', sort=False):
            yk = Dm[Dm.y]
            key = yk.mkey.iloc[0] if len(yk) else tk.get(m)
            assert key is not None, (lane, m)
            r = int(yk.drank.min()) if len(yk) else 0
            sp = split_of.get(key, 'unseen')
            row = dict(lane=lane, molecule_id=m, layer=lay.get(m, ''), cl=cl.get(m, m), key=key, rank_delta=r,
                       n_cand=len(Dm), m_split=sp)
            mols.append(row)
            if r == 0:
                continue
            t = Dm[Dm.y].iloc[0]
            o = Dm[Dm.drank == (2 if r == 1 else 1)]
            if not len(o):
                continue
            o = o.iloc[0]
            pairs.append(dict(lane=lane, molecule_id=m, side='Dplus' if r == 1 else 'Dminus', rank_delta=r,
                              t_smiles=t.smiles, t_mkey=t.mkey, t_fz=t.fz, t_gl=t.gl_z, t_ice=t.ice_z, t_frag=t.frag_z, t_d=t.dscore,
                              o_smiles=o.smiles, o_mkey=o.mkey, o_fz=o.fz, o_gl=o.gl_z, o_ice=o.ice_z, o_frag=o.frag_z, o_d=o.dscore,
                              o_in_model=split_of.get(o.mkey, 'unseen')))
        log(lane, 'mol', D.molecule_id.nunique(), 'SMILES の無い候補', n_nosmi)
    M = pd.DataFrame(mols); P = pd.DataFrame(pairs)
    # 組と重み (§2.1 の規則)
    lane_ev = M.lane.eq('ev1')
    M['set'] = 'none'; M['weights'] = ''
    M.loc[lane_ev & M.layer.isin(['C2a', 'C2b']) & M.m_split.eq('validation'), ['set', 'weights']] = ['S_C2', 'best_validation']
    M.loc[lane_ev & M.layer.eq('C1') & M.m_split.eq('validation'), ['set', 'weights']] = ['S_C1x', 'best_validation']
    gl = M.lane.isin(['mb32', 'e180_400', 'e180_rest1172'])
    M.loc[gl & M.m_split.eq('unseen'), ['set', 'weights']] = ['S_C2', 'final']
    M.loc[M.lane.str.startswith('mm2a'), ['set', 'weights']] = ['S_MM2', 'final']
    P = P.merge(M[['lane', 'molecule_id', 'set', 'weights', 'layer', 'cl', 'm_split']], on=['lane', 'molecule_id'], validate='one_to_one')
    M.to_parquet(os.path.join(OUT, 'mols.parquet')); P.to_parquet(os.path.join(OUT, 'pairs.parquet'))
    # 記録 (模型の値は見ない)
    cnt = {}
    for (ln, sp), g in M.groupby(['lane', 'm_split']):
        cnt.setdefault(ln, {})[sp] = int(len(g))
    S = {}
    for st, g in P.groupby('set'):
        S[st] = dict(n_mol=int(M.set.eq(st).sum()), n_Dminus=int(g.side.eq('Dminus').sum()), n_Dplus=int(g.side.eq('Dplus').sum()),
                     by_lane={ln: dict(Dminus=int((h.side == 'Dminus').sum()), Dplus=int((h.side == 'Dplus').sum()))
                              for ln, h in g.groupby('lane')},
                     by_layer={ly: dict(Dminus=int((h.side == 'Dminus').sum()), Dplus=int((h.side == 'Dplus').sum()))
                               for ly, h in g.groupby('layer')},
                     n_cl_Dminus=int(g[g.side == 'Dminus'].cl.nunique()),
                     fz_right_Dminus=float((g[g.side == 'Dminus'].t_fz > g[g.side == 'Dminus'].o_fz).mean()),
                     o_in_model_Dminus=g[g.side == 'Dminus'].o_in_model.value_counts().to_dict())
    rec = dict(prop='PROP-142', stage='prep', delta='δ@up1 まとめた C (seed ' + ','.join(map(str, seeds)) + ' の確率の平均)',
               ahmed_holdout_in_sanpier_val=av_in_val, n_ahmed_val=int(len(AV)), truth_split_by_lane=cnt, sets=S,
               sha={f'{a}/{b}': SHA[(a, b)] for a, b in SHA})
    json.dump(rec, open(os.path.join(EVR, 'prep.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    log(json.dumps(dict(cnt=cnt, sets={k: {kk: v[kk] for kk in ('n_mol', 'n_Dminus', 'n_Dplus', 'n_cl_Dminus')} for k, v in S.items()}),
                   ensure_ascii=False))


# ---------------------------------------------------------------- score
def query_spectra():
    """lane → molecule_id → spectrum の dict の list (inference.Scorer の形)"""
    out = {}
    q = pd.read_parquet(os.path.join(PR, 'p134/panels/ev1/test.parquet'))
    qs = {'ev1': [q]}
    for ln, cs in COMP.items():
        qs[ln] = [pd.read_parquet(os.path.join(PR, c, 'test.parquet')) for c in cs]
    for ln, fr in qs.items():
        Q = pd.concat(fr, ignore_index=True)
        Q['molecule_id'] = Q.molecule_id.astype(str)
        ce = 'collision_energy_ev' if 'collision_energy_ev' in Q.columns else 'collision_energy_orig'
        d = {}
        for m, g in Q.groupby('molecule_id', sort=False):
            d[m] = [dict(mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=r.precursor_mz, adduct=r.adduct,
                         ionization_mode=r.ionization_mode, collision_energy=getattr(r, ce)) for r in g.itertuples(index=False)]
        out[ln] = d
    return out


_STRUCT = None


def _fp_init(bundle):
    global _STRUCT
    sys.path.insert(0, bundle)
    from features import structure
    _STRUCT = structure


def _fp_one(s):
    try:
        return _STRUCT(s, 2048)[-1].astype(np.uint8)
    except (ValueError, RuntimeError):
        return None


def stage_score():
    import torch
    for (a, b), h in SHA.items():
        assert sha256(os.path.join(BUNDLE[a], f'{b}_model.pt')) == h, (a, b)
    M = pd.read_parquet(os.path.join(OUT, 'mols.parquet'))
    M = M[M.set != 'none']
    QS = query_spectra()
    torch.set_num_threads(int(os.environ.get('CASMI_MAX_WORKERS', '8')))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    # 候補の指紋を先にまとめて作る (features.structure は 2 つの bundle でバイト一致。tautomer の正規化が重いので並列)
    from concurrent.futures import ProcessPoolExecutor
    allsmi = set()
    for lane in LANES:
        Ml = M[M.lane == lane]
        if len(Ml):
            F = pd.read_parquet(os.path.join(FEAT, f'{lane}.parquet'), columns=['molecule_id', 'smiles'])
            F['molecule_id'] = F.molecule_id.astype(str)
            allsmi |= set(F[F.molecule_id.isin(set(Ml.molecule_id)) & F.smiles.notna()].smiles)
    allsmi = sorted(allsmi)
    nw = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    t1 = time.time()
    with ProcessPoolExecutor(nw, initializer=_fp_init, initargs=(BUNDLE['ahmed'],)) as ex:
        fl = list(ex.map(_fp_one, allsmi, chunksize=256))
    fpc = dict(zip(allsmi, fl))
    tfp = time.time() - t1
    log('指紋', len(allsmi), f'{tfp:.0f}s ({nw} worker、1 候補あたり {tfp * nw / max(len(allsmi), 1) * 1000:.1f} ms・コア)')
    for name in ('ahmed', 'sanpier'):
        sys.path.insert(0, BUNDLE[name])
        for k in ('features', 'model', 'inference'):
            sys.modules.pop(k, None)
        from features import peaks, metadata  # noqa: E402
        from model import SpectrumCandidateModel  # noqa: E402
        cfg = json.load(open(os.path.join(BUNDLE[name], 'config.json')))
        nets = {}
        for w in ('final', 'best_validation'):
            net = SpectrumCandidateModel(cfg).to(dev)
            obj = torch.load(os.path.join(BUNDLE[name], f'{w}_model.pt'), map_location=dev, weights_only=True)
            net.load_state_dict(obj['state_dict']); net.eval(); nets[w] = net
        for lane in LANES:
            Ml = M[M.lane == lane]
            if not len(Ml):
                continue
            F = pd.read_parquet(os.path.join(FEAT, f'{lane}.parquet'), columns=['molecule_id', 'smiles'])
            F['molecule_id'] = F.molecule_id.astype(str)
            F = F[F.molecule_id.isin(set(Ml.molecule_id)) & F.smiles.notna()].drop_duplicates(['molecule_id', 'smiles'])
            wmap = dict(zip(Ml.molecule_id, Ml.weights))
            n_bad = 0
            for m, g in F.groupby('molecule_id', sort=False):
                specs = QS[lane][m]
                rec = []
                for s in specs:
                    try:
                        p, n = peaks(s['mzs'], s['intensities'], s['precursor_mz'], cfg['max_peaks'])
                    except ValueError:
                        continue
                    mt, ai = metadata(s['precursor_mz'], s.get('adduct', ''), s.get('ionization_mode', ''), s.get('collision_energy'))
                    rec.append((p, n, mt, ai))
                assert rec, (lane, m, '有効な spectrum が 0')
                net = nets[wmap[m]]
                with torch.inference_mode():
                    t = [torch.as_tensor(np.array([r[j] for r in rec]), device=dev) for j in range(4)]
                    z, p = net.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
                    z, p = z.mean(0), p.mean(0)
                    smis = g.smiles.tolist()
                    fps = []
                    for s in smis:
                        fps.append(fpc[s])
                    ok = [i for i, f in enumerate(fps) if f is not None]
                    n_bad += len(smis) - len(ok)
                    ctr = np.full(len(smis), np.nan, np.float32); fph = np.full(len(smis), np.nan, np.float32)
                    if ok:
                        fp = torch.as_tensor(np.array([fps[i] for i in ok]), device=dev, dtype=torch.float32)
                        ctr[ok] = ((net.encode_molecules(fp) @ z) / cfg['temperature']).cpu().numpy()
                        fph[ok] = (cfg['fp_score_weight'] * (fp @ p) / cfg['fp_bits']).cpu().numpy()
                for s, c, f in zip(smis, ctr, fph):
                    rows.append((name, lane, m, s, float(c), float(f)))
            log(name, lane, 'mol', F.molecule_id.nunique(), 'SMILES の読めない候補', n_bad)
        sys.path.remove(BUNDLE[name])
    S = pd.DataFrame(rows, columns=['model', 'lane', 'molecule_id', 'smiles', 'ctr', 'fph'])
    json.dump(dict(n_smiles=len(allsmi), fp_sec=tfp, workers=nw, total_sec=time.time() - T0, device=dev,
                   n_mol=int(M.shape[0])), open(os.path.join(EVR, 'score_timing.json'), 'w'), indent=1)
    assert S.ctr.notna().mean() > 0.99 and (S.ctr.abs() > 0).any(), '模型の点が欠けている / 全 0 (配線)'
    S.to_parquet(os.path.join(OUT, 'mscore.parquet'))
    log('rows', len(S))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True, choices=['prep', 'score', 'judge'])
    a = ap.parse_args()
    if a.stage == 'prep':
        stage_prep()
    elif a.stage == 'score':
        stage_score()
    else:
        import gate0_judge
        gate0_judge.main()
