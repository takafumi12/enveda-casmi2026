#!/usr/bin/env bash
# PROP-020 F100+R1: J の PubChem 候補 (F100×2 の logits) → pool_m1c → MetFrag → PROP-017 の表 → R1 の固定枠 → J の採点 2 本。
#   CASMI_MEM_GB=0 setsid nohup scripts/notify_run.sh p020-r1 <log> -- bash scripts/p020_r1_chain.sh &
# 前提: data/processed/p020/base_f100_ap{,_bag} (scripts/p020_r1_base.py)。R1 (data/processed/p017/ranker/r1_m50_s*) は学習し直さない
set -euo pipefail
cd "$(dirname "$0")/.."
F=data/processed/p020
export CASMI_MAX_WORKERS=16
declare -A OWN=([t0]=data/processed/p008/own [t101]=data/processed/p008/own_rs101 [t102]=data/processed/p008/own_rs102)
declare -A F1=([t0]=$F/f100 [t101]=$F/f100_rs101 [t102]=$F/f100_rs102)
declare -A SETS=([t0]=J-alt,J-np,J-c1 [t101]=J-alt [t102]=J-alt)
# 1. 作業 dir: J の A' 側の logits を F100×2 の平均に (h0 = h1 = 平均 → J の 2 half 平均 = F100)。学習行は使わない (--sets で J だけ)
for e in t0 t101 t102; do
  D=$F/f100r1/$e; mkdir -p $D
  for f in queries.parquet query_spectra.parquet cand.parquet fpnet_logit_rows.npy fpnet_h0_logits.npy fpnet_h1_logits.npy; do
    ln -sfn "$(pwd)/${OWN[$e]}/$f" $D/$f; done
  for h in 0 1; do ln -sfn "$(pwd)/${F1[$e]}/logits_all_avg.npy" $D/logits_h$h.npy; done
done
# 2. PubChem 候補 (2 段: A の FPNet で K1 = 2,000 → F100 で並べて上位 100)
mkdir -p $F/pc
for e in t0 t101 t102; do
  test -s $F/pc/$e.parquet || CASMI_P002_DIR=$F/f100r1/$e scripts/run_limited.sh --cores 16 .venv/bin/python \
    scripts/p010_pubchem_cands.py --k1 2000 --k 100 --a-logits-dir ${OWN[$e]} --sets ${SETS[$e]} --out $F/pc/$e.parquet
done
# 3. pool_m1c = pool_v1 + (旧 J・学習・T-alt の表 ∪ 新しい J の表) の PubChem key
P10=data/processed/p010/pc
test -s $F/pool_m1c/fp6930.npy || scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p010_pool_m1.py \
  --pc $P10/t0_k1x2000_fix.parquet $P10/t101_k1x2000.parquet $P10/t102_k1x2000.parquet $P10/talt_t0_k1cmp_v2.parquet \
       $F/pc/t0.parquet $F/pc/t101.parquet $F/pc/t102.parquet --out $F/pool_m1c
# 4. MetFrag (引き継ぎ + 足りない組だけ計算)
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_r1_mf.py prepare
for e in t0 t101 t102; do
  W=$F/mf_work/$e
  if [ "$(.venv/bin/python -c "import pandas as pd; print(len(pd.read_parquet('$W/cand.parquet')))")" -gt 0 ]; then
    CASMI_P002_DIR=$W CASMI_POOL_DIR=$F/pool_m1c scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p002_metfrag.py --workers 16
  fi
done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p020_r1_mf.py merge
# 5. PROP-017 の表 (J だけ)
P017_VARIANT=f100 P017_POOL=$F/pool_m1c P017_OUT=$F/r1data scripts/run_limited.sh --cores 16 .venv/bin/python \
  scripts/p017_data.py --sets jt0,jt101,jt102
# 6. R1 の固定枠 (A' 側 = F100×2 の 5 本平均)
P017_OUT=$F/r1data P017_BASE=$F/base_f100_ap_bag scripts/run_limited.sh --cores 16 .venv/bin/python \
  scripts/p017_build_arm.py --m 50 --seeds all --out $F/judge_f100r1
# 7. J の採点: (i) F100+R1 − R1、(ii) F100+R1 − F100
.venv/bin/python -c "
import pandas as pd
k = set()
for p in ['data/processed/p016/judge/pubchem_keys.parquet', 'data/processed/p017/judge/pubchem_keys.parquet', '$F/judge_f100r1/pubchem_keys.parquet']:
    k |= set(pd.read_parquet(p)['key'])
pd.DataFrame({'key': sorted(k)}).to_parquet('$F/judge_f100r1/pubchem_keys_union.parquet', index=False); print('keys', len(k))"
E=experiments/evidence/p020-r1; mkdir -p $E/vs_r1 $E/vs_f100
A="" ; B1="" ; B2=""
for e in t0 t101 t102; do
  A="$A --arm $e:0:$F/judge_f100r1/s_all/$e/cands_s0.parquet"
  B1="$B1 --base $e:0:data/processed/p017/judge/s_all/$e/cands_s0.parquet"
  B2="$B2 --base $e:0:$F/base_f100_ap_bag/$e/cands_s0.parquet"
done
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py $A $B1 --base-has-extra --scoring bag5 \
  --extra-source pubchem:structure_db:$F/judge_f100r1/pubchem_keys_union.parquet --out $E/vs_r1/ --strata-id p020-r1-vs-r1
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py $A $B2 --scoring bag5 \
  --extra-source pubchem:structure_db:$F/judge_f100r1/pubchem_keys_union.parquet --out $E/vs_f100/ --strata-id p020-r1-vs-f100
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/test_like_weight.py --strata experiments/strata/p020-r1-vs-r1.json > $E/test_like_vs_r1.json
echo "DONE p020-r1"
