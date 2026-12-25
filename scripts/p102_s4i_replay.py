"""PROP-102 段 4 の I6 の切り分け (`submission-p102-s4-i6-rule`): 部品の腕の全段の再生 (.venv_fwd、rdkit 2025.3.6)。
scripts/p102_s4_replay.py (= p102_s3_replay の関数) をそのまま使い、腕・出力先・既知の add だけ替える。

腕 (再生の名前 → list): own3d_nodv_q (測る版の主、lists/own3d_nodv) / sub_q (smoke の capture、lists/sub_s4) /
    s4i_<arm>_q (写し scripts/p102_s4i_nb.py の capture、lists/s4i_<arm>)。腕 sub (写しの全 train) は H1 で sub_s4 と一致を見るので再生しない
stage sublists: data/processed/p102/s4i/run/<arm>/<panel>/ の cell 10 の BASE → lists/s4i_<arm>/<panel>.json
stage cands/gpu/replay: p102_s3_replay と同じ。GL/ICE の既知 = s3 + s4 + s4i の add
stage idt (10-25 追加): own3d_nodv_q・sub_q を replay_s4 と同じ GL/ICE (s3 + s4 の add、s4i の add なし) で再生 → replay_s4i/idt/<panel>/。
    replay の腕は s4i の add (他の腕の候補に付けた GL の点) も使うので、c19 で GL の点が付いた候補が動く分子は replay_s4 と違いうる
    (1 回目の採点で e180 1・mb116 1+1 分子)。再生の配線の identity はこの stage の出力で replay_s4 と全分子一致を見る
出力: data/processed/p102/replay_s4i/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage sublists
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage replay --panel mb116
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p102_s4_replay as S4  # noqa: E402  (S3 の腕・OUT を s4 に替えた状態)
import p102_s3_replay as S3  # noqa: E402
import p102_replay as PR  # noqa: E402

OUT3, OUT4 = S4.OUT3, S4.OUT
OUT = os.path.join(S3.MAIN, 'processed/p102/replay_s4i')
RUN = os.path.join(S3.MAIN, 'processed/p102/s4i/run')
ARMS = ('revQ', 'revD', 'revF', 'revQD', 'revQF', 'revDF', 'revQDF')
S3.OUT = OUT
S3.NEW = dict({'own3d_nodv_q': 'own3d_nodv', 'sub_q': 'sub_s4'}, **{f's4i_{a}_q': f's4i_{a}' for a in ARMS})
S3.MAIN_ARM = 'own3d_nodv_q'
S3.ARMS = ('none', 'own_d_q_fix') + tuple(S3.NEW)
_G0 = S4._G0
_MODE = {'cands': False}


def _gl_ice(I, panel, with_new):
    import p071_replay as R
    GL, ICE, n = _G0(I, panel, False)
    if not (with_new or _MODE['cands']):
        return GL, ICE, n
    srcs = [('s3', os.path.join(OUT3, 'add', panel)), ('s4', os.path.join(OUT4, 'add', panel))]
    if with_new:
        srcs.append(('s4i', os.path.join(OUT, 'add', panel)))
    for tag, d in srcs:
        n[f'gl_{tag}'] = PR._merge_add(GL, R._load_add(d, 'gl'))
        n[f'ice_{tag}'] = PR._merge_add(ICE, R._load_add(d, 'ice'))
    return GL, ICE, n


S3._gl_ice = _gl_ice


def stage_sublists(panels):
    v4 = os.path.join(S3.MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    for arm in ARMS:
        od = os.path.join(S3.P102, 'lists', f's4i_{arm}')
        os.makedirs(od, exist_ok=True)
        for panel in panels:
            R = json.load(open(os.path.join(RUN, arm, panel, 'run.json')))
            assert R['ok'], f'{arm} {panel}: 写しが落ちた'
            c = [c for c in R['cells'] if c.get('capture')]
            assert len(c) == 1, f'{arm} {panel}: capture が {len(c)} 本'
            B = pickle.load(open(c[0]['capture'], 'rb'))['names']['BASE']
            L = {str(m): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4])) for m, v in B.items()}
            assert L and all(len(x['smis']) > 0 for x in L.values()), f'{arm} {panel}: 空の list'
            L3 = json.load(open(os.path.join(S3.P102, 'lists', 'own3d_nodv', f'{panel}.json')))
            assert set(L) == set(L3), f'{arm} {panel}: 分子の集合が own3d_nodv の list と違う'
            json.dump(L, open(os.path.join(od, f'{panel}.json'), 'w'))
            same1 = sum(L[m]['keys'][:1] == L3[m]['keys'][:1] for m in L)
            same25 = sum(L[m]['keys'][:25] == L3[m]['keys'][:25] for m in L)
            print(f'[p102 s4i sublists] {arm} {panel} n {len(L)} top1 一致 {same1} top25 一致 {same25} (vs own3d_nodv、記述)', flush=True)


def stage_cands(panels):
    _MODE['cands'] = True
    # S3.stage_cands は「BASE が own_d_fix と 1 分子も違わない」を assert する。revQDF は own3d_nodv と同じでありうるが own_d_fix とは違う
    S3.stage_cands(panels)


def stage_idt(panels):
    """identity: own3d_nodv_q・sub_q を replay_s4 と同じ入力 (BASE・pc_q・GL/ICE = s3 + s4 の add) で再生し、全段を保存する。"""
    import time
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p079_replay as P79
    import p097_replay as P97
    from p097_gl import inputs
    c97 = P97.code_cells(P97.NB97)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'idt', panel)
        assert not os.path.exists(os.path.join(od, 'p102_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        raw = os.path.join(S3.MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
        I = inputs(panel, workers)
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        PCq = json.load(open(os.path.join(PR.OUT, 'cands', panel, 'pc_q.json')))
        GL4, ICE4, n4 = S4._gl_ice(I, panel, True)          # replay_s4 の新しい腕と同じ (s3 + s4 の add)
        assert 'gl_s4' in n4 and 'gl_s4i' not in n4, n4
        qc = PR.q_cells(P97.compose(c97, panel, raw, True))
        V0 = pd.read_parquet(os.path.join(OUT4, 'replay', panel, 'p102_variants.parquet'))
        allrows, metas, MI = [], {}, {}
        for arm in ('own3d_nodv_q', 'sub_q'):
            p4, pi = (os.path.join(d, 'cands', panel, f'base_arm_{arm}.json') for d in (OUT4, OUT))
            B4, Bi = json.load(open(p4)), json.load(open(pi))
            assert B4 == Bi, f'{panel} {arm}: BASE が replay_s4 と replay_s4i で違う'
            B = {m: (list(B4[m][0]), list(B4[m][1]), float(I['BASE'][m][2]), [0.0] * len(B4[m][0]), [''] * len(B4[m][0])) for m in mids}
            J = dict(I, BASE=B, PC=PCq, GL=GL4, ICE=ICE4)
            rel0 = G.REL_TH
            G.REL_TH = PR.TAU600
            try:
                rows, meta = P79.run_arm(panel, J, qc, arm, 1.0, False, set(), MI, od)
            finally:
                G.REL_TH = rel0
            L = open(os.path.join(od, f'exec_{arm}.log')).read()
            for h in ('[p070] HEALTH_OK', '[p086] HEALTH_OK', '[p097] HEALTH_OK'):
                assert h in L, f'{panel} {arm}: {h} が無い'
            allrows += rows
            S = {}
            for _, st, m, x in rows:
                S.setdefault(st, {})[m] = x
            W = V0[V0.arm == arm]
            R0 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in W.groupby('variant')}
            meta['diff_vs_replay_s4'] = {st: sum(S[st][m] != R0[st][m] for m in mids) for st in R0}
            metas[arm] = meta
            print(f'[p102 s4i idt] {panel} {arm} {meta["secs"]}s diff_vs_replay_s4 {meta["diff_vs_replay_s4"]} gl2_missing {meta["gl2_missing_cand"]}', flush=True)
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p102_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), n_added=n4, arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p102_meta.json'), 'w'), indent=1, default=str)
        print(f'[p102 s4i idt] {panel} DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['sublists', 'cands', 'gpu', 'replay', 'idt'])
    ap.add_argument('--panel', choices=list(PR.PANELS))
    a = ap.parse_args()
    ps = [a.panel] if a.panel else list(PR.PANELS)
    {'sublists': stage_sublists, 'cands': stage_cands, 'gpu': S3.stage_gpu, 'replay': S3.stage_replay, 'idt': stage_idt}[a.stage](ps)
