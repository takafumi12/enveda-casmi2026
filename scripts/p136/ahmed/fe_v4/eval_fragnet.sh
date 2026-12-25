#!/usr/bin/env bash
# fragnet evaluation chain (runs queue behind the machine-wide evalfe lock)
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8
FRG="mix_rank,cov_rank,mix_vs_lead,cov_grp_gap,covw1,grp_gap,cov_vs_lead,excl_loss,grp_rank,mix_grp_gap,llr_vs_lead,excl_gain,dl_sup_gap"
CORE="fn_score,fn_rank,fn_gap,fn_grp_gap,fn_vs_lead,fn_raw_rank,fn_sp_rank"
q() { local fam=$1 list=$2; echo "$list" | tr ',' '\n' | sed "s/^/$fam:/" | paste -sd, -; }
F=$(q frag2 $FRG); C=$(q fragnet $CORE)
E="python work/analysis/fe_v4/evalfe.py"
$E --fams fragnet --tag fragnet_v1 > work/analysis/fe_v4/eval_fragnet_v1.log 2>&1
$E --fams fragnet --only $C --tag fragnet_v2_core > work/analysis/fe_v4/eval_fragnet_v2_core.log 2>&1
$E --fams frag2,fragnet --only $F,$C --tag frag2_fragnet_v2 > work/analysis/fe_v4/eval_frag2_fragnet_v2.log 2>&1
