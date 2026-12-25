"""PROP-050 §2.3: fine-tune 版 FPNet の窓の物差し (PROP-048 と同じ関数)。CPU のみ。

物差し = `p048_np.work` (Ahmed の PubChem 索引の ±10 ppm 窓、中心 = 正解の exact mass、z の Bernoulli 対数尤度の順位)。
task は `p048_np.build_tasks` を土台に:
  floor  J-np だけ。モデル f100 (2 対の平均) / f100_s7 / f100_s17 (1 対ずつ) → 床 (R-floor)
  judge  J-np (posnon だけの分子には z の変種 pos・neg を足す) / J-e180 (p048 と同じ標本) / E180 は e180_400 だけ (学習分は除く、assert) /
         JH2O (Zenodo の J-e180 構造の [M-H2O+H]+、p050_data.py) / J-alt・J-c1 の非 MH だけの分子 (panel の抜粋 spectrum)
         モデル f100・f100_s7・f100_s17・ft0・ft0p・ftb・fta (fine-tune 版はそれぞれ s7・s17 の 2 対の平均)
出力: data/processed/p050/{floor,judge}_{tasks_meta,ranks}.parquet、experiments/evidence/p050-{floor,judge}/run_meta.json
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv_gpu/bin/python scripts/p050_eval.py --stage floor
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
import p046_gB2 as g2  # noqa: E402
import p048_np as N  # noqa: E402

SPLIT = os.path.join(ROOT, 'data/processed/splits/split_v2')
PAN = os.path.join(ROOT, 'data/processed/p033/panels')
OUTD = os.path.join(ROOT, 'data/processed/p050')
FD = os.path.join(ROOT, 'data/processed/p008/fpnet')
FTD = os.path.join(OUTD, 'ft')
COLS = N.COLS
POSN = N.POSN


def models(stage):
    m = {'f100': g2.F100, 'f100_s7': [g2.F100[0]], 'f100_s17': [g2.F100[1]]}
    if stage == 'judge':
        for arm, tag in (('ft0', 'ft0'), ('ft0p', 'ft0_d1'), ('ftb', 'ftb'), ('fta', 'fta')):
            m[arm] = [[os.path.join(FTD, f'fp_{v}_{tag}_s{s}.pt') for v in ('single', 'merged')] for s in (7, 17)]
    for k, pairs in m.items():
        for p in pairs:
            for f in p:
                assert os.path.exists(f), f'{k}: {f} が無い'
    return m


def work(task):
    """窓の順位 (同点の扱いを PROP-051 の `_ranks` と同じにした版、p048_np.work の代わり)。正解と FP が同一の候補は ll が数学的に
    同値で float の丸めで上下が入れ替わる → 同点として別に数える。opt = 1 + (FP が違い ll が上の候補数)、主 = opt + (同点のうち正解と
    key が違う候補数) (eval-protocol §4 の悲観、正解自身の重複は数えない)。R0 は p048 の順位が [opt, opt + 同一 FP の行数] に入るかで見る"""
    from casmi.metric import metric_key
    from casmi.channels import pubfp
    k, target, tsmi, zs = task
    bits = g2._W['bits']
    smis = g2.window(float(target))
    F, S = [], []
    for s_ in smis:
        f = pubfp._fp_one(s_)
        if f is not None:
            F.append(f[bits]); S.append(s_)
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    tf0 = pubfp._fp_one(tsmi)
    assert tf0 is not None, tsmi
    tf = tf0[bits].astype(np.float32)
    tkey = metric_key(tsmi)
    same = (F == tf[None, :]).all(1) if len(F) else np.zeros(0, bool)
    n_other = sum(1 for j in np.where(same)[0] if metric_key(S[j]) != tkey)
    out = dict(k=k, n_window=len(smis), n_fp=len(F), n_same_fp=int(same.sum()), n_same_fp_other=int(n_other))
    for name, z in zs.items():
        z = z.astype(np.float32)
        lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        w = lp - ln
        ll = F @ w if len(F) else np.zeros(0, np.float32)
        tll = float(tf @ w)
        opt = int(1 + ((ll > tll) & ~same).sum())
        out[f'{name}_ll_rank_opt'] = opt
        out[f'{name}_ll_rank'] = opt + int(n_other)
        out[f'{name}_bit_auc'] = g2._auc(z, tf)
    return out


def extra_tasks(tasks):
    """judge 用: J-np の posnon 分子の変種・E180 を e180_400 に絞る・JH2O・J-alt / J-c1 の非 MH だけの分子。"""
    learned = set(pd.read_parquet(os.path.join(OUTD, 'e180_learned.parquet')).key)
    e400 = pd.read_parquet(os.path.join(PAN, 'e180_400', 'truth.parquet'))
    keep400 = set(e400.molecule_id)
    out = []
    for t in tasks:
        if t['panel'] == 'ident':
            continue
        if t['panel'] == 'E180':
            if t['molecule_id'] not in keep400:
                continue
            assert t['molecule_id'][len('e180_'):] not in learned
        if t['panel'] == 'J-np' and t['group'] in ('NH4', 'Na', 'H2O', 'K'):
            a = t['groups']['all']
            t['groups']['pos'] = a[a.adduct.isin(POSN)].reset_index(drop=True)
            neg = a[a.adduct.astype(str).str.endswith('-')]
            if len(neg):
                t['groups']['neg'] = neg.reset_index(drop=True)
        out.append(t)
    pan = pd.read_parquet(os.path.join(SPLIT, 'panels.parquet'))
    # JH2O
    z = pd.read_parquet(os.path.join(OUTD, 'zen_spectra.parquet'))
    z = z[z.set == 'JH2O']
    pj = pan[pan.panel == 'J-e180'].set_index('group_id')
    for gid, s in z.groupby('group_id', sort=True):
        mol = pj.loc[gid]
        h = s.sort_values('title').head(16)
        out.append(dict(panel='JH2O', molecule_id=mol.molecule_id, tsmi=mol.truth_smiles, group='H2O', rows=[],
                        groups={'all': h[COLS].reset_index(drop=True)}, ingest_lib='E180-zenodo', instrument='timsTOF'))
    # J-alt / J-c1 の非 MH だけの分子 (panel の抜粋 spectrum)
    ps = pd.read_parquet(os.path.join(SPLIT, 'panel_spectra.parquet'))
    meta = pd.read_parquet(os.path.join(ROOT, 'data/processed/train_meta.parquet'), columns=['row', 'adduct'])
    ps = ps.merge(meta, on='row').merge(pan[['molecule_id', 'panel', 'truth_smiles']], on='molecule_id')
    ps = ps[ps.panel.isin(['J-alt', 'J-c1'])]
    sel = []
    for (p, mid), s in ps.groupby(['panel', 'molecule_id'], sort=True):
        ad = set(s.adduct)
        if '[M+H]+' not in ad and ad & set(POSN):
            sel.append((p, mid, s.truth_smiles.iloc[0].split(',')[0], s.row.tolist(), N.group_of(list(s.adduct))))   # J-alt の 13 分子は同じ key の互変異性体を ',' で並べている → 先頭 (strata と同じ)
    T = N.read_train_rows(np.asarray([r for x in sel for r in x[3]]))
    # instrument_type は null の行がある (非 timsTOF のライブラリ)。astype(str) が NaN を残す dtype があるので 1 つずつ文字列にする
    na_inst = int(T.loc[[r for x in sel for r in x[3]], 'instrument_type'].isna().sum())
    print(f'[p050 judge] J-alt / J-c1 の非 MH だけの分子 {len(sel)}、instrument_type が null の spectrum {na_inst}', flush=True)
    for p, mid, tsmi, rl, grp in sel:
        inst = ';'.join(sorted({'NA' if pd.isna(v) else str(v) for v in T.loc[rl, 'instrument_type'].tolist()}))
        out.append(dict(panel=p, molecule_id=mid, tsmi=tsmi, group=grp, rows=rl, groups={'all': T.loc[rl, COLS].reset_index(drop=True)},
                        ingest_lib=T.loc[rl[0], 'ingest_lib'], instrument=inst))
    for t in out:
        if 'target' not in t:
            t['target'], t['charge'] = N.exact_mass(t['tsmi'])
            t['center'] = 'exact'
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['floor', 'judge'])
    a = ap.parse_args()
    t0 = time.time()
    import torch
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    ev = os.path.join(ROOT, f'experiments/evidence/p050-{a.stage}')
    os.makedirs(ev, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    M = models(a.stage)
    tasks = N.build_tasks()
    if a.stage == 'floor':
        tasks = [t for t in tasks if t['panel'] == 'J-np']
    else:
        tasks = extra_tasks(tasks)
    print(f'[p050 {a.stage}] tasks {len(tasks)} {pd.Series([t["panel"] for t in tasks]).value_counts().to_dict()} {time.time()-t0:.0f}s', flush=True)
    # logits は対ごとに 1 回だけ計算し、2 対の平均は対の z の平均で作る (molecule_z の 2 対と同じ演算順)。CPU の torch は多スレッドで
    torch.set_num_threads(workers)
    pz, st = {}, {}
    for name, pairs in M.items():
        for p in pairs:
            key = tuple(p)
            if key not in pz:
                pz[key], st[os.path.basename(p[0])] = N.molecule_z(tasks, [p])
                print(f'[p050 {a.stage}] logits {os.path.basename(p[0])} {time.time()-t0:.0f}s', flush=True)
    Zs = {}
    for name, pairs in M.items():
        zz = [pz[tuple(p)] for p in pairs]
        Zs[name] = [{v: sum(z[i][v] for z in zz) / len(zz) for v in zz[0][i]} for i in range(len(tasks))]
    np.savez_compressed(os.path.join(OUTD, f'{a.stage}_z.npz'), **{f'{n}|{i}|{v}': z for n in Zs for i, d in enumerate(Zs[n]) for v, z in d.items()})
    mt = pd.DataFrame([dict(k=i, **{c: t[c] for c in ('panel', 'molecule_id', 'tsmi', 'group', 'ingest_lib', 'instrument', 'target', 'charge', 'center')},
                            variants=','.join(t['groups']), n_spec=len(t['groups']['all']),
                            adducts=';'.join(map(str, t['groups']['all'].adduct.tolist())),
                            adducts_non=';'.join(map(str, t['groups']['non'].adduct.tolist())) if 'non' in t['groups'] else '') for i, t in enumerate(tasks)])
    mt.to_parquet(os.path.join(OUTD, f'{a.stage}_tasks_meta.parquet'), index=False)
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
    df.to_parquet(os.path.join(OUTD, f'{a.stage}_ranks.parquet'), index=False)
    json.dump(dict(n_tasks=len(tasks), models={k: v for k, v in M.items()}, logits_stats=st, empty_window=int((df.n_window == 0).sum()),
                   secs=round(time.time() - t0)), open(os.path.join(ev, 'run_meta.json'), 'w'), indent=1, default=str)
    print(f'[p050 {a.stage}] DONE', flush=True)


if __name__ == '__main__':
    main()
