"""PROP-048: 非 [M+H]+ の分子の弱さが E180 に固有か、Enveda の timsTOF の非 [M+H]+ 全般かを切り分ける。CPU のみ。

物差しは PROP-046 g-B2 (`scripts/p046_gB2.py`) と同じ: FPNet の molecule logits z (spectrum ごとの pair_logits の平均) で、
Ahmed の PubChem 索引 (casmi26-p026-pctier) の ±10 ppm の窓の全候補と正解の FP の点 (Bernoulli 対数尤度 ll、副に内積 dot) を比べた順位。
窓の中心は正解の exact mass (論点 3)。identity 用の g-B2 の 220 分子だけ g-B の中心 (per_molecule の target) でも数える。

task (分子 × 窓の中心) ごとに z の変種を複数持つ (窓の FP は共有):
  jnp     J-np 250: all (np-examples の行の先頭 16 本) / panel (J-np の panel の抜粋) / mh・non (MH と正イオン非 MH の両方がある 76 分子、
          それぞれの adduct の行だけの先頭 16 本)
  je180   J-e180 (train の enveda-180 の J): 非 MH 全部 + MH の標本 100 (seed 48)。all / mh・non (両方あるもの)
  e180    E180 全 1,572: all (panel の先頭 16 本 = g-B2 と同じ) / mh・non (両方ある 15 分子)
  ident   g-B2 の 220 分子、g-B の中心、all
モデル: f100 (自前 fp_{single,merged}_all_s{7,17} の 2 対の平均、主) / eng2 (casmi26-fp-models-v2、副)
数える量: n_window / {model}_{var}_ll_rank・dot_rank・bit_auc / ll の上の候補 ≤ 60 なら casmi.metric の key で正解と同じものを除いた順位 (rank_key)
--stage sib: 正解と F100 の学習構造 (split_v2 fold 0-4) の ECFP4 (Morgan r2・2048) Tanimoto の最大・最近傍の main_lib・Murcko 骨格の一致
出力: data/processed/p048/{tasks_meta.parquet, ranks.parquet, sib.parquet}、experiments/evidence/p048/run_meta.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_gpu/bin/python scripts/p048_np.py --stage rank
       CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_gpu/bin/python scripts/p048_np.py --stage sib
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402  窓・AUC・重みのパスは g-B2 と共有
from casmi.channels import pubfp  # noqa: E402

SPLIT = os.path.join(ROOT, 'data/processed/splits/split_v2')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
EV46 = os.path.join(ROOT, 'experiments/evidence/p046-gB')
OUTD = os.path.join(ROOT, 'data/processed/p048')
EV = os.path.join(ROOT, 'experiments/evidence/p048')
POSN = {'[M-H2O+H]+', '[M-2H2O+H]+', '[M+NH4]+', '[M+Na]+', '[M+K]+'}
COLS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'instrument_type', 'collision_energy_ev', 'ionization_mode']
KEY_MAX = 60


def group_of(adds):
    s = set(adds)
    for g, a in (('MH', '[M+H]+'), ('H2O', '[M-H2O+H]+'), ('NH4', '[M+NH4]+'), ('Na', '[M+Na]+'), ('K', '[M+K]+')):
        if a in s:
            return g
    if all(a.endswith('-') for a in s):
        return 'neg'
    return 'other'


def exact_mass(smi):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    m = Chem.MolFromSmiles(smi)
    assert m is not None, smi
    return float(ExactMolWt(m)), int(Chem.GetFormalCharge(m))


def read_train_rows(rows):
    """train.parquet の行番号 (= train_meta の row) で spectrum 列を引く (row group ごとに読む)。"""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(os.path.join(ROOT, 'data/raw/train.parquet'))
    want = np.sort(np.unique(rows)); out = []; start = 0
    for i in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(i).num_rows
        sel = want[(want >= start) & (want < start + n)]
        if len(sel):
            t = f.read_row_group(i, columns=COLS + ['ingest_lib']).take(sel - start).to_pandas()
            t['row'] = sel; out.append(t)
        start += n
    df = pd.concat(out, ignore_index=True).set_index('row')
    assert len(df) == len(want), (len(df), len(want))
    return df


def build_tasks():
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'ingest_lib', 'adduct'])
    rows = pd.read_parquet(os.path.join(SPLIT, 'rows.parquet'), columns=['row', 'group_id'])
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    ps = pd.read_parquet(os.path.join(SPLIT, 'panel_spectra.parquet'))
    meta = meta.merge(rows, on='row')
    tasks = []   # dict(panel, molecule_id, center, target, tsmi, group, groups={var: DataFrame}, extra)
    rng = np.random.default_rng(48)
    need = []
    plan = []
    for pname, lib in (('J-np', 'enveda-np-examples'), ('J-e180', 'enveda-180')):
        P = pan[pan.panel == pname]
        a = meta[(meta.ingest_lib == lib) & meta.group_id.isin(P.group_id)].sort_values('row')
        a = a.groupby('group_id').head(16)
        gmap = a.groupby('group_id').adduct.agg(lambda x: group_of(list(x)))
        ids = P.set_index('group_id')
        if pname == 'J-e180':
            mh = sorted(gmap[gmap == 'MH'].index); non = sorted(gmap[gmap.isin(['H2O', 'NH4', 'Na', 'K'])].index)
            keep = sorted(rng.choice(mh, 100, replace=False).tolist()) + non
        else:
            keep = sorted(gmap.index)
        for gid in keep:
            sub = a[a.group_id == gid]
            mol = ids.loc[gid]
            pr = ps[ps.molecule_id == mol.molecule_id].row.tolist() if pname == 'J-np' else []
            plan.append((pname, mol.molecule_id, mol.truth_smiles, gmap[gid], sub.row.tolist(), sub.adduct.tolist(), pr))
            need += sub.row.tolist() + pr
    T = read_train_rows(np.asarray(need))
    assert (T.loc[[r for p in plan for r in p[4]], 'instrument_type'].notna()).mean() > 0.99
    for pname, mid, tsmi, grp, rl, al, pr in plan:
        g = {'all': T.loc[rl, COLS].reset_index(drop=True)}
        if pr:
            g['panel'] = T.loc[pr, COLS].reset_index(drop=True)
        tasks.append(dict(panel=pname, molecule_id=mid, tsmi=tsmi, group=grp, rows=rl, groups=g,
                          ingest_lib=T.loc[rl[0], 'ingest_lib'], instrument=';'.join(sorted(set(T.loc[rl, 'instrument_type'].astype(str))))))
    # paired は分子の全行から (先頭 16 本の制限の前の行で MH / 非 MH を選ぶ)
    allrows = {}
    for pname, lib in (('J-np', 'enveda-np-examples'), ('J-e180', 'enveda-180')):
        P = pan[pan.panel == pname]
        a = meta[(meta.ingest_lib == lib) & meta.group_id.isin(P.group_id)].sort_values('row')
        for gid, s in a.groupby('group_id'):
            allrows[(pname, P.set_index('group_id').at[gid, 'molecule_id'])] = s
    need2 = []
    for t in tasks:
        s = allrows[(t['panel'], t['molecule_id'])]
        mh = s[s.adduct == '[M+H]+'].row.head(16).tolist(); non = s[s.adduct.isin(POSN)].row.head(16).tolist()
        if mh and non:
            t['_pair'] = (mh, non); need2 += mh + non
    if need2:
        T2 = read_train_rows(np.asarray(need2))
        for t in tasks:
            if '_pair' in t:
                mh, non = t.pop('_pair')
                t['groups']['mh'] = T2.loc[mh, COLS].reset_index(drop=True)
                t['groups']['non'] = T2.loc[non, COLS].reset_index(drop=True)
    # E180 (external、panel の test 表)
    te = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'test.parquet')) for p in ('e180_400', 'e180_rest1172')], ignore_index=True)
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in ('e180_400', 'e180_rest1172')]).set_index('molecule_id')
    for mid, s in te.groupby('molecule_id', sort=True):
        s = s.reset_index(drop=True)
        h = s.head(16)
        g = {'all': h[COLS].reset_index(drop=True)}
        mh = s[s.adduct == '[M+H]+'].head(16); non = s[s.adduct.isin(POSN)].head(16)
        if len(mh) and len(non):
            g['mh'] = mh[COLS].reset_index(drop=True); g['non'] = non[COLS].reset_index(drop=True)
        tasks.append(dict(panel='E180', molecule_id=mid, tsmi=truth.at[mid, 'smiles'], group=group_of(list(h.adduct)), rows=[],
                          groups=g, ingest_lib='E180-external', instrument=';'.join(sorted(set(h.instrument_type.astype(str))))))
    for t in tasks:
        t['target'], t['charge'] = exact_mass(t['tsmi']); t['center'] = 'exact'
    # identity: g-B2 の 220 分子を g-B の中心で
    gb = pd.concat([pd.read_parquet(os.path.join(EV46, 'per_molecule.parquet')),
                    pd.read_parquet(os.path.join(EV46, 'neg', 'per_molecule.parquet'))])
    gb = gb[gb.variant == 'orig'].drop_duplicates('molecule_id').set_index('molecule_id')
    e = {t['molecule_id']: t for t in tasks if t['panel'] == 'E180'}
    for mid in sorted(gb.index):
        b = e[mid]
        tasks.append(dict(panel='ident', molecule_id=mid, tsmi=b['tsmi'], group=b['group'], rows=[], groups={'all': b['groups']['all']},
                          ingest_lib=b['ingest_lib'], instrument=b['instrument'], target=float(gb.at[mid, 'target']), charge=b['charge'], center='gB'))
    return tasks


def molecule_z(tasks, pairs):
    flat = [(i, v, g) for i, t in enumerate(tasks) for v, g in t['groups'].items()]
    groups = [g for _, _, g in flat]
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
    assert not bad.any(), f'logits が 0 / NaN の group: {[flat[k][:2] for k in np.where(bad)[0][:10]]}'
    out = [dict() for _ in tasks]
    for k, (i, v, _) in enumerate(flat):
        out[i][v] = Z[k]
    return out, stats


def work(task):
    from casmi.metric import metric_key
    k, target, tsmi, zs = task
    bits = g2._W['bits']
    smis = g2.window(float(target))
    F, S = [], []
    for s in smis:
        f = pubfp._fp_one(s)
        if f is not None:
            F.append(f[bits]); S.append(s)
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    tf0 = pubfp._fp_one(tsmi)
    assert tf0 is not None, tsmi
    tf = tf0[bits].astype(np.float32)
    tkey = metric_key(tsmi)
    out = dict(k=k, n_window=len(smis), n_fp=len(F))
    for name, z in zs.items():
        z = z.astype(np.float32)
        lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        ll = F @ (lp - ln) + ln.sum(); tll = float(tf @ (lp - ln) + ln.sum())
        dot = F @ z; tdot = float(tf @ z)
        above = np.where(ll > tll)[0]
        out[f'{name}_ll_rank'] = int(1 + len(above))
        out[f'{name}_dot_rank'] = int(1 + (dot > tdot).sum())
        out[f'{name}_bit_auc'] = g2._auc(z, tf)
        if len(above) <= KEY_MAX:
            same = sum(1 for j in above if metric_key(S[j]) == tkey)
            out[f'{name}_rank_key'] = int(1 + len(above) - same)
        else:
            out[f'{name}_rank_key'] = -1
    return out


def stage_rank():
    t0 = time.time()
    import torch
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    os.makedirs(OUTD, exist_ok=True); os.makedirs(EV, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tasks = build_tasks()
    print(f'[p048] tasks {len(tasks)} groups {sum(len(t["groups"]) for t in tasks)} {time.time()-t0:.0f}s', flush=True)
    Zs = {}; st = {}
    for name, pairs in (('f100', g2.F100), ('eng2', [g2.ENG2])):
        Zs[name], st[name] = molecule_z(tasks, pairs)
        print(f'[p048] logits {name} {st[name]} {time.time()-t0:.0f}s', flush=True)
    mt = pd.DataFrame([dict(k=i, **{c: t[c] for c in ('panel', 'molecule_id', 'tsmi', 'group', 'ingest_lib', 'instrument', 'target',
                                                    'charge', 'center')},
                            variants=','.join(t['groups']), n_spec=len(t['groups']['all']),
                            adducts=';'.join(t['groups']['all'].adduct.astype(str)),
                            prec_ppm_med=float(np.median([_center_ppm(r.precursor_mz, r.adduct, t['target'])
                                                          for r in t['groups']['all'].itertuples()])))
                       for i, t in enumerate(tasks)])
    mt.to_parquet(os.path.join(OUTD, 'tasks_meta.parquet'), index=False)
    jobs = [(i, t['target'], t['tsmi'], {f'{m}_{v}': Zs[m][i][v] for m in Zs for v in t['groups']}) for i, t in enumerate(tasks)]
    order = np.argsort([-len(j[3]) for j in jobs], kind='stable')
    rows = []
    with get_context('fork').Pool(workers, initializer=g2.init) as P:
        for n, r in enumerate(P.imap_unordered(work, [jobs[i] for i in order], chunksize=1)):
            rows.append(r)
            if (n + 1) % 100 == 0:
                print(f'  {n+1}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).sort_values('k')
    assert len(df) == len(tasks)
    df.to_parquet(os.path.join(OUTD, 'ranks.parquet'), index=False)
    json.dump(dict(n_tasks=len(tasks), logits_stats=st, empty_window=int((df.n_window == 0).sum()), secs=round(time.time() - t0)),
              open(os.path.join(EV, 'run_meta.json'), 'w'), indent=1, default=str)
    print('[p048] DONE rank', flush=True)


_ADD = {'[M+H]+': (1, 1.007276), '[M+NH4]+': (1, 18.033823), '[M+Na]+': (1, 22.989218), '[M+K]+': (1, 38.963158),
        '[M-H2O+H]+': (1, -17.003289), '[M-2H2O+H]+': (1, -35.013853), '[M-H]-': (1, -1.007276), '[M+Cl]-': (1, 34.969402),
        '[M+CH2O2-H]-': (1, 44.998201), '[M-H2O-H]-': (1, -19.01784)}


def _center_ppm(prec, adduct, target):
    """記述統計: precursor から注記の adduct で直した中性質量と正解の exact mass の差 (ppm)。表に無い adduct は NaN。"""
    if adduct not in _ADD:
        return np.nan
    return float((prec - _ADD[adduct][1] - target) / target * 1e6)


_S = {}


def _sib_init(fps, libs, scaf):
    _S['fps'], _S['libs'], _S['scaf'] = fps, libs, scaf


def _sib_one(arg):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    k, smi = arg
    m = Chem.MolFromSmiles(smi)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)
    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, _S['fps']))
    j = int(sims.argmax())
    try:
        sc = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        sc = ''
    return dict(k=k, tc_max=float(sims[j]), nn_lib=_S['libs'][j], n_ge07=int((sims >= 0.7).sum()),
                n_ge07_e180lib=int(((sims >= 0.7) & (_S['libs'] == 'enveda-180')).sum()),
                scaffold=sc, scaf_in_train=bool(sc) and sc in _S['scaf'])


def _train_fp(smi):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, ''
    try:
        sc = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        sc = ''
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m).ToBinary(), sc


def stage_sib():
    from rdkit import DataStructs
    t0 = time.time()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    g = pd.read_parquet(os.path.join(SPLIT, 'groups.parquet'), columns=['normalized_smiles', 'fold', 'main_lib'])
    g = g[g.fold.isin(list('01234'))].reset_index(drop=True)
    with get_context('fork').Pool(workers) as P:
        res = P.map(_train_fp, g.normalized_smiles.tolist(), chunksize=2000)
    ok = [i for i, (b, _) in enumerate(res) if b is not None]
    assert len(ok) > 0.99 * len(g), (len(ok), len(g))
    fps = [DataStructs.ExplicitBitVect(res[i][0]) for i in ok]
    assert all(f.GetNumBits() == 2048 for f in fps[:100])
    libs = g.main_lib.astype(str).to_numpy()[ok]
    scaf = {res[i][1] for i in ok if res[i][1]}
    print(f'[p048 sib] train {len(fps)} 構造 / 骨格 {len(scaf)} {time.time()-t0:.0f}s', flush=True)
    mt = pd.read_parquet(os.path.join(OUTD, 'tasks_meta.parquet'))
    mt = mt[mt.center == 'exact']
    with get_context('fork').Pool(workers, initializer=_sib_init, initargs=(fps, libs, scaf)) as P:
        out = P.map(_sib_one, list(zip(mt.k, mt.tsmi)), chunksize=4)
    pd.DataFrame(out).to_parquet(os.path.join(OUTD, 'sib.parquet'), index=False)
    print(f'[p048 sib] DONE {len(out)} {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['rank', 'sib', 'smoke'], required=True)
    a = ap.parse_args()
    if a.stage == 'rank':
        stage_rank()
    elif a.stage == 'sib':
        stage_sib()
    else:
        tasks = build_tasks()
        mt = pd.DataFrame([dict(panel=t['panel'], group=t['group'], center=t['center'], v=','.join(t['groups'])) for t in tasks])
        print(mt.groupby(['panel', 'group']).size().to_string()); print(mt.groupby(['panel', 'v']).size().to_string())
