#!/usr/bin/env bash
# fragnet final evaluation (bag 3): fragnet alone (all 14 features), frag2 recommended alone and frag2 + fragnet on the
# same group set -> paired_rr.py frag2_fragnet_b3 - frag2_only_b3 answers "does fragnet add beyond frag2?"
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8
FRG="mix_rank,cov_rank,mix_vs_lead,cov_grp_gap,covw1,grp_gap,cov_vs_lead,excl_loss,grp_rank,mix_grp_gap,llr_vs_lead,excl_gain,dl_sup_gap"
FN="fn_score,fn_score_max,fn_rank,fn_gap,fn_grp_rank,fn_grp_gap,fn_vs_lead,fn_raw_rank,fn_raw_gap,fn_raw_grp_gap,fn_raw_vs_lead,fn_pk_rank,fn_fc_rank,fn_sp_rank"
q() { local fam=$1 list=$2; echo "$list" | tr ',' '\n' | sed "s/^/$fam:/" | paste -sd, -; }
F=$(q frag2 $FRG); N=$(q fragnet $FN)
E="python work/analysis/fe_v4/evalfe.py --bag 3"
L=work/analysis/fe_v4
$E --fams fragnet --tag fragnet_final_b3 > $L/eval_fragnet_final_b3.log 2>&1
$E --fams frag2,fragnet --only $F --tag frag2_only_b3 > $L/eval_frag2_only_b3.log 2>&1
$E --fams frag2,fragnet --only $F,$N --tag frag2_fragnet_b3 > $L/eval_frag2_fragnet_b3.log 2>&1
python $L/paired_rr.py --a frag2_fragnet_b3 --b frag2_only_b3 > $L/paired_frag2_fragnet_b3.log 2>&1
python $L/paired_rr.py --a fragnet_final_b3 --b frag2_only_b3 > $L/paired_fragnet_vs_frag2_b3.log 2>&1
