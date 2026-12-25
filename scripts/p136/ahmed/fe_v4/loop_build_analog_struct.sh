#!/bin/bash
# incremental build of fe_v4 family analog_struct while the replay runs (build_feats skips finished chunks)
cd /c/Users/omen/Desktop/envedaCasmi
while true; do
  n=$(powershell -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? {\$_.CommandLine -like '*replay_ctx*'} | measure | % Count" | tr -d '\r')
  python work/analysis/fe_v4/build_feats.py --fams analog_struct --procs 2 2>&1 | tail -1
  echo "$(date +%H:%M) replay procs: $n  feats: $(ls work/analysis/fe_v4/feats/analog_struct | wc -l)  ctx: $(ls work/analysis/fe_v4/ctx | wc -l)"
  if [ "$n" = "0" ]; then echo REPLAY_DONE; break; fi
  sleep 600
done
