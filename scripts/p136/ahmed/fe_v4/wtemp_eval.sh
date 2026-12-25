#!/usr/bin/env bash
# after combo_eval.sh: training-weight levers (COCONUT-like chemistry importance weights; lonely-regime weights)
cd /c/Users/omen/Desktop/envedaCasmi
export PYTHONIOENCODING=utf-8
until [ $(grep -c "^done " work/analysis/fe_v4/combo_eval.log) -ge 5 ]; do sleep 60; done
DER="dp_hit,dp_best_sim,dp_best_sim_nz,dp_zd_only,dp_site_logfr,dp_rank_sim,dp_iso_n_hit,dp_iso_nz_gap,dg_min_steps,dg_n_combo,dg_tf_logfr,dg_site_logfr,dg_sib_rank,dg_n_sib,dg_zd_only,dg_rank_site,dg_rank_sup,dj_rank_site_der,dj_rank_sim"
FRG="mix_rank,cov_rank,mix_vs_lead,cov_grp_gap,covw1,grp_gap,cov_vs_lead,excl_loss,grp_rank,mix_grp_gap,llr_vs_lead,excl_gain,dl_sup_gap"
ANA="st_rank,st_ap,st_gap,st_fgap,subf_ac_max,subf_ca_max,sub_ca_max,sub_ac_max,rs_jac_wmean,sc_gen_wsum,fx_max,fd_wmean,dr_ring_wabs"
MVD="fzD_gap,fzD_rank,fzD_z,fzABD_gap,fzABD_rank,rank_spread,rank_worst"
q() { local fam=$1 list=$2; echo "$list" | tr ',' '\n' | sed "s/^/$fam:/" | paste -sd, -; }
D=$(q derivation $DER); F=$(q frag2 $FRG); A=$(q analog_struct $ANA); M=$(q model_views $MVD)
E="python work/analysis/fe_v4/evalfe.py --bag 3"
$E --fams '' --train_w wtemp --tag base_wtemp_b3
$E --fams derivation,frag2,analog_struct,model_views --only $D,$F,$A,$M --train_w wtemp --tag combo_all_wtemp_b3
$E --fams '' --train_w regime:c2L0.55=2,c2L0.70=1.5,c3L0.85=1.5,c1=0.7 --tag base_lonelyw_b3
