"""PROP-093 §3.2 の手元の層による拒否 (M1): 本線 p086 (= p084 の engine 2 + P+) の全段の再生で、engine 2 の list と合意の表を
p093 の版 (scripts/p093_e2.py --mode live の出力) に替えたときの最終の 25 本を、本線のままの再生と比べる。

仕組みは scripts/p086_replay.py --base p084 の腕 P+ (本線) と同じ (P79.build_inputs → セルを exec)。腕は 2 つだけ:
  old : ENG = data/processed/p084/e2/pcl、合意 = data/processed/p086/e2p84 (本線)。identity: v4・c19・xf・post が保存物
        data/processed/p086/replay_p084/<panel>/p086_variants.parquet の P+ と全分子一致 (assert)
  new : ENG = data/processed/p093/e2/live、合意 = 同じ dir の p086_agree.json・p085_inj.pkl
ICE・GL の点 = P79 の保存物 ∪ PROP-084 の足した点 ∪ p093 で初めて候補になる文字列の点 (stage cands → gpu、p084_replay と同じ作り方)。
XF の 2 回目の GL は保存物 (無い候補は None = XF は動かさない側、p084・p086 の再生と同じ近似。数を記録する)。
stage:
  cands (CPU, .venv_fwd) / gpu (GPU, .venv_fwd) / replay (CPU, .venv_fwd) / score (CPU, .venv = rdkit 2026.3.3、casmi.metric の key)
score の拒否の規則 (PROP-093 §3.2、eval-protocol §4.1): MB116 非ペプチド・E180 兄弟なし (PROP-048 の tc_max < 0.7、e180_400 + e180_rest1172) の
どちらかで、触った分子 (最終の 25 本が公式 key で変わった分子) ≥ 10 かつ paired 95% CI (分子の bootstrap 2,000) の上端 < 0 → 拒否
出力: data/processed/p093/g0/<panel>/・experiments/evidence/p093-m1/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p093_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_replay.py --stage replay
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p093_replay.py --stage score
"""
import argparse, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
DATA = os.path.realpath(os.path.join(ROOT, 'data'))
OUT = os.path.join(DATA, 'processed/p093/g0')
EV = os.path.join(ROOT, 'experiments/evidence/p093-m1')
PANELS = ['e180_400', 'e180_rest1172', 'mb116']
ENG_D = {'old': os.path.join(DATA, 'processed/p084/e2/pcl'), 'new': os.path.join(DATA, 'processed/p093/e2/live/e2k25')}
AG_D = {'old': os.path.join(DATA, 'processed/p086/e2p84/e2k25'), 'new': os.path.join(DATA, 'processed/p093/e2/live/e2k25')}
P84G0 = os.path.join(DATA, 'processed/p084/g0')
REF86 = os.path.join(DATA, 'processed/p086/replay_p084')
N_CTRL = 12


def eng(arm, panel):
    return json.load(open(os.path.join(ENG_D[arm], panel, 'eng_lists.json')))


def agree(arm, panel):
    d = os.path.join(AG_D[arm], panel)
    A = json.load(open(os.path.join(d, 'p086_agree.json')))
    X = pickle.load(open(os.path.join(d, 'p085_inj.pkl'), 'rb'))['rec']
    assert A and sum(len(v['rank']) for v in A.values()) > 0, (arm, panel)
    if arm == 'new':
        chk = json.load(open(os.path.join(d, 'p093_check.json')))
        assert chk.get('ok') and chk.get('mode') == 'live' and not chk.get('stub'), ('p093 live の check', chk)
    return A, X


def targets(panel):
    import numpy as np
    a, b = eng('old', panel), eng('new', panel)
    assert set(a) == set(b) and len(a), panel
    Ao, _ = agree('old', panel); An, _ = agree('new', panel)
    tgt = sorted(m for m in a if a[m]['keys'] != b[m]['keys'] or Ao.get(m) != An.get(m))
    rest = sorted(set(a) - set(tgt))
    ctrl = sorted(np.random.default_rng(93).choice(rest, size=min(N_CTRL, len(rest)), replace=False).tolist()) if rest else []
    return tgt, ctrl


def stage_cands(panels):
    import pandas as pd
    import rdkit
    import p070_gate0 as G
    import p071_replay as R71
    import p084_replay as R84
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    chem, ice_fuse, _ = R84._mods()
    form = R84._form_fn()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        work = G.PANELS[panel]
        wk = os.path.join(ROOT, work, G.WK)
        tgt, ctrl = targets(panel)
        mids = tgt + ctrl
        BASE, ICE, GL, src_n, unresolved = G.build_base(panel, work, mids, workers, chem)
        PC = json.load(open(os.path.join(wk, 'pc_lists.json')))
        n_align = R84.align_base(BASE, PC, panel, mids, chem)
        te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
        te['molecule_id'] = te.molecule_id.astype(str)
        has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
        for od_add in (R71.pdir(panel), os.path.join(P84G0, panel)):       # 本線の土台の点 (PROP-071・084 で足した点)
            for name, D in (('gl', GL), ('ice', ICE)):
                for m, d in R71._load_add(od_add, name).items():
                    tg = D.setdefault(m, {})
                    for c, v in d.items():
                        tg.setdefault(c, v)
        C = {a: R84.ice_union(BASE, PC, eng(a, panel), mids, ice_fuse, form) for a in ('old', 'new')}
        miss_gl, miss_ice, n_old_unscored = {}, {}, 0
        for m in mids:
            old = C['old'].get(m, [])
            si, sg = set(ICE.get(m) or {}), set(GL.get(m) or {})
            n_old_unscored += sum(c not in sg for c in old) if m in has_h else 0
            new = [c for c in C['new'].get(m, []) if c not in set(old)]
            g = [c for c in new if c not in sg]
            if g and m in has_h:
                miss_gl[m] = g
            gl_any = any(v is not None for v in (GL.get(m) or {}).values())
            i = [c for c in new if c not in si]
            if i and not gl_any:
                miss_ice[m] = i
        od = os.path.join(OUT, panel)
        os.makedirs(od, exist_ok=True)
        meta = dict(panel=panel, n_target=len(tgt), n_ctrl=len(ctrl), targets=tgt, controls=ctrl, smiles_source=src_n,
                    n_base_aligned=n_align, old_gl_unscored=n_old_unscored, new_cand=sum(len(v) for v in C['new'].values()),
                    miss_gl_mol=len(miss_gl), miss_gl_cand=sum(map(len, miss_gl.values())),
                    miss_ice_mol=len(miss_ice), miss_ice_cand=sum(map(len, miss_ice.values())))
        json.dump(dict(gl=miss_gl, ice=miss_ice), open(os.path.join(od, 'missing.json'), 'w'))
        json.dump(meta, open(os.path.join(od, 'cands_meta.json'), 'w'), indent=1)
        print('[p093 cands]', panel, json.dumps({k: v for k, v in meta.items() if k not in ('targets', 'controls')}), flush=True)


def stage_gpu(panels):
    import p084_replay as R84
    R84.OUT = OUT          # pdir = OUT/<panel> (missing.json・gl_add・ice_add)
    R84.REDO = {}
    R84.stage_gpu(panels)


def stage_replay(panels):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G  # noqa: F401
    import p071_replay as R71
    import p076_funnel as F
    import p079_replay as P79
    import p086_replay as P86
    cells0 = F.code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    i22 = F.one(cells0, '# [PROP-033 置換 A+p4')
    i24 = F.one(cells0, '# [PROP-070 追加] 昇格の条件 rel > 150 の健全性')
    assert cells0[i22].count(P86.COND_OLD) == 1
    for panel in panels:
        t0 = time.time()
        od = os.path.join(os.environ.get('P093_REPLAY_DIR', OUT), panel, 'replay')   # 試し回しは別の dir に (既定は OUT)
        assert not os.path.exists(os.path.join(od, 'p093_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        I = P79.build_inputs(panel, workers)
        n_add = {}
        for od_add in (os.path.join(P84G0, panel), os.path.join(OUT, panel)):
            for name in ('gl', 'ice'):
                D = I['GL'] if name == 'gl' else I['ICE']; k = 0
                for m, d in R71._load_add(od_add, name).items():
                    tg = D.setdefault(m, {})
                    for c, v in d.items():
                        if c not in tg:
                            tg[c] = v; k += 1
                n_add[f'{os.path.basename(os.path.dirname(od_add))}:{name}'] = k
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        V86 = pd.read_parquet(os.path.join(REF86, panel, 'p086_variants.parquet'))
        V86 = V86[V86.arm == 'P+']
        S86 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V86.groupby('variant')}
        allrows, metas, S = [], {}, {}
        for arm in ('old', 'new'):
            E = eng(arm, panel)
            assert set(mids) <= set(E), (arm, panel)
            A, _ = agree(arm, panel)
            ag_path = os.path.join(od, f'agree_{arm}.json'); json.dump(A, open(ag_path, 'w'))
            J = dict(I); J['ENG'] = E
            cells = list(cells0)
            hdr, rest = cells0[i22].split('\n', 1)
            c24 = cells0[i24]
            for old, new in P86.C24_REPL:
                assert c24.count(old) == 1, ('cell 24 の置換', old[:60])
                c24 = c24.replace(old, new)
            c22 = rest.replace(P86.COND_OLD, P86.COND_NEW['P+']) + '\n' + c24 + '\n' + P86.HEALTH86
            cells[i22] = hdr + '\n' + f"_AG86_PATH = {ag_path!r}\n" + P86.AG_DEFS + c22
            rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), {}, od)
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            meta['health_ok'] = dict(p070='[p070] HEALTH_OK' in L, p086='[p086] HEALTH_OK' in L)
            assert all(meta['health_ok'].values()), f'{panel} {arm}: hidden の健全性が通らない {meta["health_ok"]}'
            S[arm] = {}
            for a, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            allrows += rows
            if arm == 'old':
                ic = {st: sum(S['old'][st][m] != S86[st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
                meta['diff_vs_p086_Pplus'] = ic
                assert not any(ic.values()), f'identity: {panel} old が p086 の P+ の再生と違う {ic}'
            else:
                meta['diff_vs_old'] = {st: sum(S['new'][st][m] != S['old'][st][m] for m in mids) for st in ('v4', 'c19', 'xf', 'post')}
            metas[arm] = meta
            print(f'[p093 replay] {panel} {arm} {meta["secs"]}s', json.dumps({k: v for k, v in meta.items() if k.startswith('diff') or k == 'health_ok'}), flush=True)
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p093_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_add=n_add, arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p093_meta.json'), 'w'), indent=1, default=str)


def stage_score():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from casmi.metric import metric_key, rdkit_version_ok
    from p047_analyze import is_peptide
    from rdkit import Chem
    assert rdkit_version_ok()
    sib = pd.read_parquet(os.path.join(DATA, 'processed/p048/sib.parquet'))
    tm = pd.read_parquet(os.path.join(DATA, 'processed/p048/tasks_meta.parquet'), columns=['k', 'panel', 'molecule_id'])
    se = tm[tm.panel == 'E180'].merge(sib[['k', 'tc_max']], on='k')
    sibE = dict(zip(se.molecule_id, se.tc_max >= 0.7))
    rows = []
    kc = {}

    def key(s):
        if s not in kc:
            kc[s] = metric_key(s)
        return kc[s]
    for panel in PANELS:
        V = pd.read_parquet(os.path.join(OUT, panel, 'replay', 'p093_variants.parquet'))
        V = V[V.variant == 'post']
        tr = pd.read_parquet(os.path.join(DATA, 'processed/p033/panels', panel, 'truth.parquet')).set_index('molecule_id')
        P = {a: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for a, g in V.groupby('arm')}
        for m in P['old']:
            ks = {}
            for a in ('old', 'new'):
                L = []
                for x in P[a][m].split(';'):
                    k = key(x) if x else None
                    if k and k not in L:
                        L.append(k)
                ks[a] = L[:25]
            t = tr.at[m, 'key']
            rr = {a: (1.0 / (ks[a].index(t) + 1) if t in ks[a] else 0.0) for a in ks}
            pep = bool(is_peptide(Chem.MolFromSmiles(tr.at[m, 'smiles']))) if panel == 'mb116' else None
            rows.append(dict(panel=panel, molecule_id=m, rr_old=rr['old'], rr_new=rr['new'], touched=ks['old'] != ks['new'],
                             peptide=pep, sib=sibE.get(m) if panel != 'mb116' else None))
    df = pd.DataFrame(rows)
    df['d'] = df.rr_new - df.rr_old
    rng = np.random.default_rng(93)
    layers = {'MB116_nonpep': df[(df.panel == 'mb116') & (df.peptide == False)],  # noqa: E712
              'E180_nosib': df[(df.panel != 'mb116') & (df.sib == False)],      # noqa: E712
              'MB116_all': df[df.panel == 'mb116'], 'E180_all': df[df.panel != 'mb116']}
    out = {}
    for nm, sub in layers.items():
        d = sub.d.to_numpy()
        b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]) if len(d) else np.zeros(1)
        out[nm] = dict(n=int(len(d)), touched=int(sub.touched.sum()), d=round(float(d.mean()), 5) if len(d) else None,
                       ci=[round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)],
                       up=int((d > 0).sum()), down=int((d < 0).sum()),
                       mrr_old=round(float(sub.rr_old.mean()), 4), mrr_new=round(float(sub.rr_new.mean()), 4))
    for nm in ('MB116_nonpep', 'E180_nosib'):
        o = out[nm]
        o['reject'] = bool(o['touched'] >= 10 and o['ci'][1] < 0)
    out['reject_any'] = bool(out['MB116_nonpep']['reject'] or out['E180_nosib']['reject'])
    assert len(layers['E180_nosib']) > 900 and len(layers['MB116_nonpep']) > 25, {k: len(v) for k, v in layers.items()}
    os.makedirs(EV, exist_ok=True)
    df.to_parquet(os.path.join(OUT, 'per_molecule.parquet'), index=False)
    json.dump(out, open(os.path.join(EV, 'm1.json'), 'w'), indent=1)
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['cands', 'gpu', 'replay', 'score'], required=True)
    ap.add_argument('--panel', action='append')
    a = ap.parse_args()
    ps = a.panel or PANELS
    {'cands': stage_cands, 'gpu': stage_gpu, 'replay': stage_replay}.get(a.stage, lambda _: stage_score())(ps)
