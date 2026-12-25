"""PROP-110: 保存済みの capture (本線 NB の名前を含む pkl) の BASE を json に写す (identity と MM2-jnp の相手)。
Ahmed の casmi の code を自前の src より先に置いて unpickle する (p100_jnp.py と同じ)。
出力: data/processed/p110/ref/{P_jnpc1,delta_mb116}.json (BASE と同じ形: smis・keys・lib_max・scs・forms、git 外)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p110_cap2json.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
v4 = os.path.join(MAIN, 'processed/kaggle_assets/casmi26-p071-assets/casmi26-v4b-models/code')
sys.path[:0] = [v4, os.path.join(v4, 'fe_v4')]
CAPS = {'P_jnpc1': ('processed/p096/c1/none', 'c83a4a3a'), 'delta_mb116': ('processed/p102/psmoke_s4r/mb116', 'ba1de4ee')}
for name, (d, want) in CAPS.items():
    rj = json.load(open(os.path.join(MAIN, d, 'run.json')))
    assert rj['nb_sha256'].startswith(want), (name, rj['nb_sha256'])
    D = pickle.load(open(os.path.join(MAIN, d, 'capture/cell10.pkl'), 'rb'))
    assert D['head'].startswith('# all molecules -> base lists'), D['head']
    B = D['names']['BASE']
    out = {str(k): dict(smis=list(v[0]), keys=list(v[1]), lib_max=float(v[2]), scs=[float(x) for x in v[3]], forms=list(v[4])) for k, v in B.items()}
    json.dump(out, open(os.path.join(MAIN, 'processed/p110/ref', f'{name}.json'), 'w'))
    print(name, len(out), 'mol', rj['nb_sha256'][:8])
