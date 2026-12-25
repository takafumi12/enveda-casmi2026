"""PROP-051 rerank (司令指示 2026-10-12): PROP-048・PROP-046 g-B2・PROP-049 R-d の「窓の中の正解の順位」を、同点の扱いを固定して数え直す。
旧定義 (1 + 点が正解より上の候補数) は、正解と FP が同一の行 (立体異性体の重複など) の同値の点を float の丸めで上下に数えていた。

同点の扱い (p051-rerank-prereg で固定、p051_nh4._ranks と同じ):
  same      = 窓の中で正解と FP が完全に同じ行 (同点)。そのうち正解と casmi.metric key が同じ行は正解自身 (数えない)
  opt       = 1 + (FP が違い点が正解より上の候補数)
  pess (主) = opt + (同点のうち key が違う行の数)            … 同点を正解より上に数える
  exp       = opt + (同点のうち key が違う行の数) / 2         … 同点をランダムに並べたときの期待順位
  legacy    = 旧定義の再計算 (identity 用)
stage:
  p048   p048_np.build_tasks() の全 task (J-np・J-e180・E180・ident) を F100・engine 2 で数え直す (z は p048 と同じ作り方)
  p049rd PROP-049 R-d: data/processed/p049/logits/t0/{ctl,apos,amh}.npy の分子平均 z (F100) で、J-np・J-c1・J-alt の露出分子
  ahmed  PROP-046 g-B2 の Ahmed の FPNet (FP 空間 = chem.raw_fingerprint[bits]) で、正解と FP が同じで key が違う行の数 (`.venv_fwd`)
出力: data/processed/p051/rerank/*.parquet、z48.npz
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=24 scripts/run_limited.sh --cores 24 .venv_gpu/bin/python scripts/p051_rerank.py --stage p048
"""
import argparse, json, os, sys, time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
OUTD = os.path.join(ROOT, 'data/processed/p051/rerank')
EVD = os.path.join(ROOT, 'experiments/evidence/p051/rerank')


def ranks_all(F, tf, same, n_other, score):
    """score: 候補の点 (配列) と正解の点 (float) を返す関数。→ opt, pess, exp, legacy。"""
    s, ts = score
    above = s > ts
    opt = int(1 + (above & ~same).sum())
    return opt, opt + n_other, opt + n_other / 2, int(1 + above.sum())


def window_fp(smis, tsmi, tkey, bits):
    from casmi.channels import pubfp
    from casmi.metric import metric_key
    F, S = [], []
    for s_ in smis:
        f = pubfp._fp_one(s_)
        if f is not None:
            F.append(f[bits]); S.append(s_)
    F = np.asarray(F, np.float32) if F else np.zeros((0, len(bits)), np.float32)
    tf = pubfp._fp_one(tsmi)[bits].astype(np.float32)
    same = (F == tf[None, :]).all(1) if len(F) else np.zeros(0, bool)
    n_other = sum(1 for j in np.where(same)[0] if metric_key(S[j]) != tkey)
    return F, tf, same, n_other


def work_pub(task):
    """PubChem 窓 (Ahmed 索引 ±10 ppm) で z ごとに ll・dot の 4 種の順位と bit AUC。"""
    import p046_gB2 as g2
    from casmi.metric import metric_key
    k, target, tsmi, zs = task
    smis = g2.window(float(target))
    F, tf, same, n_other = window_fp(smis, tsmi, metric_key(tsmi), g2._W['bits'])
    out = dict(k=k, n_window=len(smis), n_fp=len(F), n_same=int(same.sum()), n_same_other=int(n_other))
    for name, z in zs.items():
        z = z.astype(np.float32)
        lp, ln = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        ll = (F @ (lp - ln) + ln.sum(), float(tf @ (lp - ln) + ln.sum()))
        dot = (F @ z, float(tf @ z))
        for nm, sc in (('ll', ll), ('dot', dot)):
            o, p, e, lg = ranks_all(F, tf, same, n_other, sc)
            out[f'{name}_{nm}_rank_opt'], out[f'{name}_{nm}_rank'], out[f'{name}_{nm}_rank_exp'], out[f'{name}_{nm}_rank_legacy'] = o, p, e, lg
        out[f'{name}_bit_auc'] = g2._auc(z, tf)
    return out


def stage_p048():
    import torch
    import p046_gB2 as g2
    import p048_np as p48
    assert not torch.cuda.is_available(), 'CPU のみで回す (CUDA_VISIBLE_DEVICES= を付ける)'
    torch.set_num_threads(int(os.environ.get('P051_TORCH_THREADS', '8')))
    t0 = time.time(); os.makedirs(OUTD, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    tasks = p48.build_tasks()
    print(f'[rerank p048] tasks {len(tasks)} {time.time()-t0:.0f}s', flush=True)
    Zs = {}
    for name, pairs in (('f100', g2.F100), ('eng2', [g2.ENG2])):
        Zs[name], st = p48.molecule_z(tasks, pairs)
        print(f'[rerank p048] logits {name} {st} {time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(os.path.join(OUTD, 'z48.npz'), **{f'{i}__{m}_{v}': Zs[m][i][v].astype(np.float32)
                                                          for m in Zs for i in range(len(tasks)) for v in tasks[i]['groups']})
    mt = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    assert len(mt) == len(tasks) and (mt.molecule_id.values == np.array([t['molecule_id'] for t in tasks])).all(), 'p048 の task 順と違う'
    jobs = [(i, t['target'], t['tsmi'], {f'{m}_{v}': Zs[m][i][v] for m in Zs for v in t['groups']}) for i, t in enumerate(tasks)]
    order = np.argsort([-len(j[3]) for j in jobs], kind='stable')
    rows = []
    with get_context('fork').Pool(workers, initializer=g2.init) as P:
        for n, r in enumerate(P.imap_unordered(work_pub, [jobs[i] for i in order], chunksize=1)):
            rows.append(r)
            if (n + 1) % 200 == 0:
                print(f'  {n+1}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows).sort_values('k')
    assert len(df) == len(tasks)
    df.to_parquet(os.path.join(OUTD, 'p048_ranks.parquet'), index=False)
    print(f'[rerank p048] DONE {time.time()-t0:.0f}s', flush=True)


def stage_p049rd():
    import p046_gB2 as g2
    t0 = time.time(); os.makedirs(OUTD, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    sel = pd.read_parquet(os.path.join(ROOT, 'data/processed/p049/sel_t0.parquet'))
    q = pd.read_parquet(os.path.join(ROOT, 'data/processed/p002/queries.parquet')).set_index('qid')
    exp_q = sel.groupby('qid').apply(lambda g: (~g.keep_apos).any() or (~g.keep_amh).any())
    exp_q = sorted(exp_q[exp_q].index)
    se = sel[sel.qid.isin(exp_q) & sel.set.isin(['J-np', 'J-c1', 'J-alt'])]
    L = {v: np.load(os.path.join(ROOT, f'data/processed/p049/logits/t0/{v}.npy'), mmap_mode='r') for v in ('ctl', 'apos', 'amh')}
    jobs, meta = [], []
    for i, (qid, g) in enumerate(se.groupby('qid', sort=True)):
        zs = {}
        for v in L:
            X = np.asarray(L[v][g.qs_pos.to_numpy()]).astype(np.float32)
            X = X[np.isfinite(X).all(1)]
            assert len(X) > 0, (qid, v)
            zs[f'f100_{v}'] = X.mean(0)
        assert not np.allclose(zs['f100_ctl'], zs['f100_apos']) or not np.allclose(zs['f100_ctl'], zs['f100_amh']), (qid, '変種が同じ')
        from rdkit import Chem
        from rdkit.Chem.Descriptors import ExactMolWt
        tsmi = q.at[qid, 'truth_smiles'].split(',')[0]       # 複数の正解 (同じ key の互変異性体) は先頭を使う
        target = float(ExactMolWt(Chem.MolFromSmiles(tsmi)))
        jobs.append((i, target, tsmi, zs))
        meta.append(dict(k=i, qid=qid, n_truth_smiles=len(q.at[qid, 'truth_smiles'].split(',')), set=g.set.iloc[0], layer=g.layer.iloc[0], target=target,
                         x_apos=bool((~g.keep_apos).any()), x_amh=bool((~g.keep_amh).any())))
    print(f'[rerank p049rd] {len(jobs)} 分子 {time.time()-t0:.0f}s', flush=True)
    rows = []
    with get_context('fork').Pool(workers, initializer=g2.init) as P:
        for r in P.imap_unordered(work_pub, jobs, chunksize=1):
            rows.append(r)
    df = pd.DataFrame(meta).merge(pd.DataFrame(rows), on='k')
    assert len(df) == len(jobs)
    df.to_parquet(os.path.join(OUTD, 'p049rd_ranks.parquet'), index=False)
    print(f'[rerank p049rd] DONE {time.time()-t0:.0f}s', flush=True)


# ---------------------------------------------------------------- Ahmed (g-B2、.venv_fwd)
def work_ahmed(task):
    import probe_core2 as pc
    W = pc._W
    chem = W['chem']; Chem = W['Chem']
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mid, target, tsmi = task
    tkey = chem.score_key(tsmi); tform = CalcMolFormula(Chem.MolFromSmiles(tsmi))
    tfp = chem.raw_fingerprint(tsmi)[W['bits']]
    smis = pc._window(float(target))
    n_same = n_truth = n_other = 0
    for s_ in smis:
        fp = chem.raw_fingerprint(s_)
        if fp is None or not np.array_equal(fp[W['bits']], tfp):
            continue
        n_same += 1
        m = Chem.MolFromSmiles(s_)
        if m is not None and CalcMolFormula(m) == tform and chem.score_key(s_) == tkey:   # p046_gB の「正解の行」と同じ判定
            n_truth += 1
        else:
            n_other += 1
    return dict(molecule_id=mid, n_window_ahmed=len(smis), ahmed_n_same=n_same, ahmed_n_same_truth=n_truth, ahmed_n_same_other=n_other)


def stage_ahmed():
    t0 = time.time(); os.makedirs(OUTD, exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    A = os.path.join(ROOT, 'data/processed/kaggle_assets')
    V3CODE = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v3-models/code')
    POOL = os.path.join(A, 'casmi26-p026-b420-assets/casmi26-v2-pool')
    PCDIR = os.path.join(A, 'casmi26-p026-pctier')
    os.environ.setdefault('CASMI_POP_DIR', os.path.join(A, 'casmi26-p026-b420-assets/casmi26-pubchem-popularity-prior'))
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.join(ROOT, 'data/processed/p044/g0/k100'))
    import probe_core2 as pc
    ev = os.path.join(ROOT, 'experiments/evidence/p046-gB')
    gb = pd.concat([pd.read_parquet(os.path.join(ev, 'per_molecule.parquet')), pd.read_parquet(os.path.join(ev, 'neg', 'per_molecule.parquet'))])
    gb = gb[gb.variant == 'orig'].drop_duplicates('molecule_id').set_index('molecule_id')
    PAN = os.path.join(ROOT, 'data/processed/p033/panels')
    truth = pd.concat([pd.read_parquet(os.path.join(PAN, p, 'truth.parquet')) for p in ('e180_400', 'e180_rest1172')]).set_index('molecule_id')
    tasks = [(m, float(gb.at[m, 'target']), truth.at[m, 'smiles']) for m in sorted(gb.index)]
    rows = []
    with get_context('fork').Pool(workers, initializer=pc.init_worker,
                                  initargs=(PCDIR, os.path.join(POOL, 'fp_bits.npy'), os.path.join(POOL, 'pool_meta.parquet'), V3CODE)) as P:
        for r in P.imap_unordered(work_ahmed, tasks, chunksize=1):
            rows.append(r)
    df = pd.DataFrame(rows)
    assert len(df) == len(tasks) and (df.n_window_ahmed > 0).all()
    df.to_parquet(os.path.join(OUTD, 'ahmed_ties.parquet'), index=False)
    print(f'[rerank ahmed] DONE {len(df)} {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['p048', 'p049rd', 'ahmed'], required=True)
    a = ap.parse_args()
    dict(p048=stage_p048, p049rd=stage_p049rd, ahmed=stage_ahmed)[a.stage]()
