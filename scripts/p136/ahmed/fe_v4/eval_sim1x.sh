#!/usr/bin/env bash
# after the final sim1x build: OOF (bag 3) control (v1 94 feats) vs + families, on the v3.6 backbone rows
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8
export FE_SIM=work/analysis/v1fe/sim1x/rows FE_CTX=work/analysis/v1fe/sim1x/ctx FE_FEATS=work/analysis/v1fe/sim1x/feats FE_EVAL=work/analysis/v1fe/sim1x/eval
until grep -q "FINAL BUILD DONE" work/analysis/fe_v4/build_sim1x_loop.log; do sleep 60; done
V4=$(cat work/analysis/fe_v4/v4_only.txt)
E="python work/analysis/fe_v4/evalfe.py --bag 3"
$E --fams derivation,frag2,analog_struct,model_views --only $V4 --tag v1_all4_b3
$E --fams derivation,frag2,analog_struct,model_views,fragnet --only $V4,$(python -c "
import sys; sys.path.insert(0,'work/analysis/fe_v4'); import glob, numpy as np
f=sorted(glob.glob('work/analysis/v1fe/sim1x/feats/fragnet/*.npz'))[0]; print(','.join('fragnet:'+str(n) for n in np.load(f)['names']))") --tag v1_all5_b3
echo "EVAL DONE $(date)"
