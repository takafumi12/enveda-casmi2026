# PROP-125 R4′ (Kaggle の CPU の対照、GPU の前): 保存した C の表 (smoke の final の visible・e180_b) に casmi26-p125-c の重み 16 本で
# 推論を掛け、点と 25 本の順を /kaggle/working に書く。同じ入力で 2 回走らせ run の間で同じ値かも見る (rules.json R4_prime・B1 の先見)。
# 比べるのは手元 (scripts/p125_r4p.py compare)。この kernel は CPU のみ・internet off で、src (casmi26-p125{b,d}-src) と同じ docker image に pin する。
import hashlib, json, os, platform, sys, time

import numpy as np
import pandas as pd
import lightgbm as lgb

IN = os.environ.get('R4P_INPUT', '/kaggle/input'); WK = os.environ.get('R4P_OUT', '/kaggle/working')   # 手元の dry 用に差し替えられる
MAN_SHA = '11915e14c23fdb0412472ca38f6995720eb400cb10d98c93e1b77d90c1ff895f'   # casmi26-p125-c の MANIFEST (src の NB の P125_MAN_SHA と同じ)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def find(name):
    hits = sorted(os.path.join(r, name) for r, _, fs in os.walk(IN, followlinks=True) if name in fs)
    assert len(hits) == 1, ('[r4p] 見つからない・複数', name, hits)
    return hits[0]


t0 = time.time()
CD = [r for r, _, fs in os.walk(IN, followlinks=True) if 'MANIFEST.json' in fs and os.path.isfile(os.path.join(r, 'c125', 'feat.py'))]
assert len(CD) == 1, ('[r4p] casmi26-p125-c が見つからない・複数', CD)
CD = CD[0]
assert sha256(os.path.join(CD, 'MANIFEST.json')) == MAN_SHA, ('[r4p] casmi26-p125-c の MANIFEST の版が違う', sha256(os.path.join(CD, 'MANIFEST.json'))[:12])
MAN = json.load(open(os.path.join(CD, 'MANIFEST.json')))
bad = [f for f, h in sorted(MAN['files'].items()) if sha256(os.path.join(CD, f)) != h]
assert not bad, ('[r4p] casmi26-p125-c のファイルが MANIFEST と違う', bad)
sys.dont_write_bytecode = True
sys.path.insert(0, CD)
import c125
from c125 import feat as CF
sys.path.remove(CD)
assert os.path.realpath(CF.__file__).startswith(os.path.realpath(CD) + os.sep), CF.__file__
B = {a: [lgb.Booster(model_file=os.path.join(CD, 'models', f'{a}_s{s}.txt')) for s in CF.SEEDS] for a in CF.ARMS}
CF.check_boosters(B)

RD = os.path.dirname(find('r4p_manifest.json'))
RM = json.load(open(os.path.join(RD, 'r4p_manifest.json')))
bad = [f for f, h in sorted(RM['files'].items()) if sha256(os.path.join(RD, f)) != h]
assert not bad, ('[r4p] casmi26-p125-r4p のファイルが manifest と違う', bad)

cpu = ''
try:
    cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
except Exception as e:
    cpu = f'不明 {e!r}'
info = dict(lightgbm=lgb.__version__, numpy=np.__version__, pandas=pd.__version__, python=platform.python_version(), cpu=cpu,
            n_cpu=os.cpu_count(), c125=c125.VERSION, manifest_sha=MAN_SHA, r4p_files=RM['files'], lanes={})
print('[r4p]', {k: v for k, v in info.items() if k not in ('r4p_files', 'lanes')}, flush=True)
for f in sorted(RM['files']):
    lane = f[len('ctab_'):-len('.parquet')]
    F = pd.read_parquet(os.path.join(RD, f))
    assert len(F) > 0 and F.molecule_id.nunique() > 0, ('[r4p] C の表が空', f)
    out = pd.DataFrame({'molecule_id': F.molecule_id.values, 'key': F.key.values})
    lists = {}
    for rep in (1, 2):
        for a in CF.ARMS:
            p = CF.predict_agg(B[a], F, CF.ARMS[a])
            assert np.isfinite(p).all() and np.ptp(p) > 0, ('[r4p] 点が非有限・定数', lane, a)
            out[f'p_{a}_r{rep}'] = p
            lists[f'{a}_r{rep}'] = {str(m): l for m, l in CF.order(F, p).items()}
    out.to_parquet(f'{WK}/r4p_{lane}.parquet', index=False)
    json.dump(lists, open(f'{WK}/r4p_lists_{lane}.json', 'w'))
    rr = {a: dict(max_abs_r1_r2=float(np.abs(out[f'p_{a}_r1'] - out[f'p_{a}_r2']).max()),
                  lists_r1_eq_r2=lists[f'{a}_r1'] == lists[f'{a}_r2']) for a in CF.ARMS}
    info['lanes'][lane] = dict(n_rows=int(len(F)), n_mol=int(F.molecule_id.nunique()), runs=rr)
    print('[r4p]', lane, info['lanes'][lane], flush=True)
info['secs'] = round(time.time() - t0, 1)
json.dump(info, open(f'{WK}/r4p_info.json', 'w'), indent=1)
print('[r4p] DONE', info['secs'], 's', flush=True)
