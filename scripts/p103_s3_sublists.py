"""PROP-103 段 3: δ′4 の提出 NB の smoke の capture (s3/psmoke/<panel>/、cell 17 の BASE) → 再生の腕 sub103 の list
data/processed/p103/s3/lists_sub103/<panel>.json (arm_base が読む形、p102_s4_replay.stage_sublists と同じ変換)。
記述: 測る版 p2nodv_s11 の list (s3/nodv/lists_p2nodv_s11) と 1 位・上位 25 本の key の一致 (I6 の配線の目安、線ではない)。
usage: CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p103_s3_sublists.py
"""
import json, os, pickle, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
S3 = os.path.join(MAIN, 'processed/p103/s3')
v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p103-assets/casmi26-v4b-models/code')
sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
od = os.path.join(S3, 'lists_sub103')
os.makedirs(od, exist_ok=True)
out = {}
for panel in ('e180_400', 'mb116'):
    R = json.load(open(os.path.join(S3, 'psmoke', panel, 'run.json')))
    c = [c for c in R['cells'] if c.get('capture')]
    assert len(c) == 1, f'{panel}: capture が {len(c)} 本'
    B = pickle.load(open(c[0]['capture'], 'rb'))['names']['BASE']
    L = {str(m): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4])) for m, v in B.items()}
    assert L and all(len(x['smis']) > 0 for x in L.values()), f'{panel}: 空の list'
    L3 = json.load(open(os.path.join(S3, 'nodv/lists_p2nodv_s11', f'{panel}.json')))
    assert set(L) == set(L3), f'{panel}: 分子の集合が p2nodv_s11 の list と違う'
    json.dump(L, open(os.path.join(od, f'{panel}.json'), 'w'))
    out[panel] = dict(n=len(L), top1_same=sum(L[m]['keys'][:1] == L3[m]['keys'][:1] for m in L),
                      top25_same=sum(L[m]['keys'][:25] == L3[m]['keys'][:25] for m in L),
                      keyset60_same=sum(set(L[m]['keys']) == set(L3[m]['keys']) for m in L))
    print(f'[p103 s3 sublists] {panel} {json.dumps(out[panel])} (vs p2nodv_s11、記述)', flush=True)
json.dump(out, open(os.path.join(ROOT, 'experiments/evidence/p103-s3/sublists.json'), 'w'), indent=1)
