"""PROP-102 段 4 (`submission-p102-s4-rule`): 全段の再生 (.venv_fwd、rdkit 2025.3.6)。scripts/p102_s3_replay.py の関数をそのまま使い、腕と出力先だけ替える。

腕: none (p097 B と identity) / own_d_q_fix (p102-s0fix と identity) / own3d_fix_q (p102-s3 の主、記述の identity: s3 の保存物と比べる) /
    own3d_nodv_q (測る版の主、derivation 19 列なし) / sub_q (提出物そのものの cell 17 の BASE = smoke の capture、枠は測る版の pc_q.json)
stage sublists: smoke の capture (psmoke_s4/<panel>/、cell 17 の BASE) → data/processed/p102/lists/sub_s4/<panel>.json (arm_base が読む形)
stage cands/gpu/replay: p102_s3_replay と同じ。GL/ICE は cands で s3 の add も既知として数え、replay の新しい腕は s3 + s4 の add
出力: data/processed/p102/replay_s4/{cands,add,replay}/<panel>/
usage:
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage sublists
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage cands
  CUDA_VISIBLE_DEVICES=<gpu> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage gpu
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4_replay.py --stage replay --panel mb116
"""
import argparse, json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p102_s3_replay as S3  # noqa: E402
import p102_replay as PR  # noqa: E402

OUT3 = S3.OUT
OUT = os.path.join(S3.MAIN, 'processed/p102/replay_s4')
SM = os.environ.get('P102S_SM') or os.path.join(S3.MAIN, 'processed/p102/psmoke_s4')
S3.OUT = OUT
S3.NEW = {'own3d_fix_q': 'own3d_fix', 'own3d_nodv_q': 'own3d_nodv', 'sub_q': 'sub_s4'}
S3.MAIN_ARM = 'own3d_nodv_q'
S3.ARMS = ('none', 'own_d_q_fix') + tuple(S3.NEW)
_G0 = S3._gl_ice
_MODE = {'cands': False}


def _gl_ice(I, panel, with_s3):
    import p071_replay as R
    GL, ICE, n = _G0(I, panel, False)
    if not (with_s3 or _MODE['cands']):
        return GL, ICE, n
    for tag, d in [('s3', os.path.join(OUT3, 'add', panel))] + ([('s4', os.path.join(OUT, 'add', panel))] if with_s3 else []):
        n[f'gl_{tag}'] = PR._merge_add(GL, R._load_add(d, 'gl'))
        n[f'ice_{tag}'] = PR._merge_add(ICE, R._load_add(d, 'ice'))
    return GL, ICE, n


S3._gl_ice = _gl_ice


def stage_sublists(panels):
    v4 = os.path.join(S3.MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
    sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
    od = os.path.join(S3.P102, 'lists', 'sub_s4')
    os.makedirs(od, exist_ok=True)
    for panel in panels:
        R = json.load(open(os.path.join(SM, panel, 'run.json')))
        c = [c for c in R['cells'] if c.get('capture')]
        assert len(c) == 1, f'{panel}: capture が {len(c)} 本'
        B = pickle.load(open(c[0]['capture'], 'rb'))['names']['BASE']
        L = {str(m): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4])) for m, v in B.items()}
        assert L and all(len(x['smis']) > 0 for x in L.values()), f'{panel}: 空の list'
        L3 = json.load(open(os.path.join(S3.P102, 'lists', 'own3d_nodv', f'{panel}.json')))
        assert set(L) == set(L3), f'{panel}: 分子の集合が own3d_nodv の list と違う'
        json.dump(L, open(os.path.join(od, f'{panel}.json'), 'w'))
        same1 = sum(L[m]['keys'][:1] == L3[m]['keys'][:1] for m in L)
        same25 = sum(L[m]['keys'][:25] == L3[m]['keys'][:25] for m in L)
        print(f'[p102 s4 sublists] {panel} n {len(L)} top1 一致 {same1} top25 一致 {same25} (vs own3d_nodv、記述)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['sublists', 'cands', 'gpu', 'replay'])
    ap.add_argument('--panel', choices=list(PR.PANELS))
    a = ap.parse_args()
    ps = [a.panel] if a.panel else list(PR.PANELS)
    if a.stage == 'cands':
        _MODE['cands'] = True
    {'sublists': stage_sublists, 'cands': S3.stage_cands, 'gpu': S3.stage_gpu, 'replay': S3.stage_replay}[a.stage](ps)
