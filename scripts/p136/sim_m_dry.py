"""PROP-136 段 1: R_m の模擬の問い (simulate_v1ctx.py の P136_SIM_MODE=m) の Ctx の draw・args を CPU で確かめる (engine は回さない)。
  scripts/run_limited.sh --cores 2 .venv_p136/bin/python scripts/p136/sim_m_dry.py
"""
import os, sys, time
R='/path/to/enveda/data/processed/p136/tab_m'
os.environ.update(P136_SIM_MODE='m', P136_SIDS_FILE=R+'/sim_m/sids.txt', P136_PPM_NPY=R+'/sim_m/ppm_pool.npy', P136_ROW_EXCL=R+'/work/row_excl.npy')
WT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, R+'/work/analysis/v1fe/code'); sys.path.insert(1, R+'/work/analysis/fe_v4')
import shutil; shutil.copy(WT+'/scripts/p136/ahmed/fe_v4/simulate_v1ctx.py', R+'/work/analysis/fe_v4/simulate_v1ctx.py')  # chain と同じく写しをそろえる
os.chdir(R)
import numpy as np, pandas as pd
import importlib.util
# simulate_v1ctx を import (main は走らせない)。v1engine は torch を読むので CPU で import だけ
spec = importlib.util.spec_from_file_location('sim', R+'/work/analysis/fe_v4/simulate_v1ctx.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import EngineCfg
t=time.time(); L=Library('work'); P=Pool('work'); print('load', time.time()-t, len(L.sid))
ctx=S.Ctx(L,P); ctx.scfg=EngineCfg(generate=True).search
sids=np.sort(np.array([int(x) for x in open(os.environ['P136_SIDS_FILE']).read().split()]))
rng=np.random.default_rng(0); sub=np.sort(rng.choice(sids, 300, replace=False))
cnt=dict(structs=0, draws=0, c1=0, c2=0, c3=0, readd=[], ncopy=[], ncand=[]); t=time.time()
for sid in sub:
    qs=ctx.draw(int(sid), 21, ['c1','c2','c3']); cnt['structs']+=1; cnt['draws']+=len(qs)
    for q in qs:
        cnt[q['regime']]+=1
        a=ctx.args(q); ex=a['exclude']
        assert ex[q['qidx']].all()
        own=ctx.spec_idx(int(sid))
        if q['regime']=='c1':
            cnt['readd'].append(int((~ex[own]).sum())); cnt['ncopy'].append(q['n_copy']); cnt['ncand'].append(q['n_cand'])
            assert (~ex[own]).sum()==len(q['readd'])
            assert not np.isin(L.lib[own[~ex[own]]], [q['qlib']]).any()
        else:
            assert ex[own].all()
        # up1 の学んだ行は隠さない (rx の外は自分の行以外 False)
        o = ~ctx.rx; o[own]=False
        assert not ex[o].any()
print('secs', round(time.time()-t,1))
print({k:(v if not isinstance(v,list) else (len(v), float(np.mean(v)) if v else None, int(np.sum(np.array(v)>0)))) for k,v in cnt.items()})
print('c1skip', len(ctx.c1skip), ctx.c1skip[:5])
print('ppm q', np.percentile(ctx.ppm_pool,[5,50,95]))
