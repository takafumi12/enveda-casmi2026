# PROP-136 p136-repro (1) の (動) の検証の量: pool のずれ (P の重みを pool_v1 の窓・同じ検証の組で測った値 − Ahmed の log の同じ step の値)。
# rules.json (p136-rule) の moving_bands_descriptive の predictor_val・full_val・D_val に当てる材料。
# 1 process で Data (work_s = pool_v1・Ahmed の fold) を 1 回作り、予測器 6 本 (P の A・B・full1 と R_s の s_a・s_b・s_full) と
# D 2 本 (P の fe_D と R_s の d_s) を同じ窓で測る。
# identity control: R_s の s_a・s_b (best EMA の ckpt) は ckpt に保存された val (学習中の同じ器の値) と一致するはず (assert ≤ 0.005、bf16 の順位の揺れ 1 問い ~4e-4 を許す)。
# 実行: cwd 不問。P136_ROOT=data/processed/p136/run_d_d_s (work → work_s と np_split.parquet を持つ)、.venv_p136、GPU 1 枚
#   CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_p136/bin/python scripts/p136/repro_pool_shift.py
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(WT, 'data'))
P136 = os.path.join(MAIN, 'processed/p136')
V4B = os.path.join(MAIN, 'external/pub420/ds/casmi26-v4b-models')
FULL1 = os.path.join(MAIN, 'external/pub420/ds/casmi26-fpnet-full1/fpnet_full1.pt')
ROOT = os.path.join(P136, 'run_d_d_s')
OUT = os.path.join(WT, 'experiments/evidence/p136-repro/pool_shift.json')
sys.path.insert(0, os.path.join(HERE, 'ahmed')); sys.path.insert(0, os.path.join(HERE, 'ahmed/dreams_ft'))
os.chdir(ROOT)
import numpy as np, pandas as pd, torch
from casmi import fpnet
from casmi.traindata import Data, window_mrr
import dreams_model as dm

dev = 'cuda'
t0 = time.time()
D = Data(dev, K=63, seed=7)
# 予測器の検証の組 (06_train_fpnet.py と同じ: rng 123 で nplib → syn の順に引く)
rng = np.random.default_rng(123)
np_ids = np.where((D.fold[D.sid] == 'np') & (D.lib == 9))[0]
nplib_ids = np.where(D.fold[D.sid] == 'nplib')[0]; nplib_ids = rng.choice(nplib_ids, min(2000, len(nplib_ids)), replace=False)
syn_ids = np.where(D.fold[D.sid] == 'syn')[0]; syn_ids = rng.choice(syn_ids, min(1500, len(syn_ids)), replace=False)
assert (len(np_ids), len(nplib_ids), len(syn_ids)) == (1184, 2000, 1500), (len(np_ids), len(nplib_ids), len(syn_ids))
# D の検証の組 (review_fixes/train_dreams_fp.py と同じ: np_split の dev、rng 123 の nplib 2,000)
nps = pd.read_parquet('work/analysis/fpnet_v2/np_split.parquet')
dev_sids = set(nps.sid.values[nps.split == 'dev'])
npdev_ids = np.array([i for i in np_ids if D.sid[i] in dev_sids])
rng_v = np.random.default_rng(123)
nplib_d = np.where(D.fold[D.sid] == 'nplib')[0]; nplib_d = rng_v.choice(nplib_d, min(2000, len(nplib_d)), replace=False)
assert len(npdev_ids) == 636, len(npdev_ids)
print(f'[shift] Data {time.time()-t0:.0f}s pool {len(D.pmass) if hasattr(D, "pmass") else "?"}', flush=True)


def sha(p):
    h = hashlib.sha256(); f = open(p, 'rb')
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def meta(p):
    ck = torch.load(p, map_location='cpu', weights_only=False)
    v = ck.get('val'); st = ck.get('step')
    return st, ({k: float(x) for k, x in v.items()} if isinstance(v, dict) else None)


res = {}
for name, p in [('P_A', f'{V4B}/fe_A.pt'), ('P_B', f'{V4B}/fe_B.pt'), ('P_full1', FULL1),
                ('Rs_a', f'{P136}/fpnet/fpnet_s_a.pt'), ('Rs_b', f'{P136}/fpnet/fpnet_s_b.pt'), ('Rs_full', f'{P136}/fpnet/fpnet_s_full.pt')]:
    t = time.time(); st, v = meta(p)
    m = fpnet.load_model(p, dev)
    r = dict(np=window_mrr(m, D, np_ids, dev)[0], npm=window_mrr(m, D, np_ids, dev, merged=True)[0],
             nplib=window_mrr(m, D, nplib_ids, dev)[0], syn=window_mrr(m, D, syn_ids, dev)[0])
    res[name] = dict(path=p, sha256=sha(p), ckpt_step=st, ckpt_val=v, pool_v1=r, secs=round(time.time() - t))
    print(name, st, v, r, flush=True)
    del m; torch.cuda.empty_cache()
for name, p in [('P_D', f'{V4B}/fe_D.pt'), ('Rs_d', f'{P136}/dreams/dreams_d_s.pt')]:
    t = time.time(); st, v = meta(p)
    m = dm.load_dreams_fp(p, dev)
    r = dict(npdev=window_mrr(m, D, npdev_ids, dev)[0], npm=window_mrr(m, D, npdev_ids, dev, merged=True)[0],
             nplib=window_mrr(m, D, nplib_d, dev)[0])
    res[name] = dict(path=p, sha256=sha(p), ckpt_step=st, ckpt_val=v, pool_v1=r, secs=round(time.time() - t))
    print(name, st, v, r, flush=True)
    del m; torch.cuda.empty_cache()

# identity control: R_s の best の ckpt の保存の val (学習中の同じ器・同じ窓) を再現する
ident = {}
for n in ('Rs_a', 'Rs_b'):
    v = res[n]['ckpt_val']; r = res[n]['pool_v1']
    ident[n] = {k: round(r[k] - v[k], 6) for k in ('np', 'npm', 'nplib', 'syn')}
res['identity'] = ident
res['identity_ok'] = all(abs(x) <= 0.005 for d in ident.values() for x in d.values())
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
print('identity', ident, 'ok', res['identity_ok'], flush=True)
assert res['identity_ok'], ident
print(f'[shift] DONE {time.time()-t0:.0f}s -> {OUT}', flush=True)
