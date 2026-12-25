#!/usr/bin/env bash
# incremental family builds on sim1x contexts while the simulation runs; one final pass after it ends
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
export FE_SIM=work/analysis/v1fe/sim1x/rows FE_CTX=work/analysis/v1fe/sim1x/ctx FE_FEATS=work/analysis/v1fe/sim1x/feats
FAMS=ids,derivation,frag2,analog_struct,model_views,fragnet
while true; do
  running=$(powershell -c "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? {\$_.CommandLine -like '*simulate_v1ctx*'} | measure).Count")
  n=$(ls work/analysis/v1fe/sim1x/ctx 2>/dev/null | wc -l)
  if [ "$n" -gt 0 ]; then python work/analysis/fe_v4/build_feats.py --fams $FAMS --procs 2 2>&1 | tail -1; fi
  if [ "$running" -eq 0 ]; then sleep 70; python work/analysis/fe_v4/build_feats.py --fams $FAMS --procs 3 2>&1 | tail -1; echo "FINAL BUILD DONE $(date)"; break; fi
  sleep 300
done
