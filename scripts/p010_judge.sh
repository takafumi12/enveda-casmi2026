#!/usr/bin/env bash
# PROP-010 §3: J の判定 (1 回だけ)。論点 2 の選択 (T-alt) = $V。M1 と M1\PC を採点し、A' と paired で比べる。
set -euo pipefail
cd "$(dirname "$0")/.."
V=${V:?V (natural / cap30) を指定}
P=data/processed/p010
FEAT="--feat t0:$P/m1b/t0 --feat t101:$P/m1b/t101 --feat t102:$P/m1b/t102"
for m in m1 m1pc; do
  test -s $P/j_${m}_$V/t102/cands_s4.parquet || scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p010_score.py --mode $m $FEAT \
    --queries data/processed/p002/queries.parquet --booster-dir $P/ranker_$V --pool-dir $P/pool_m1b \
    --sets J-alt,J-np,J-c1 --out $P/j_${m}_$V
done
# arm の追加候補源 (structure_db) = M1 の J の PubChem 候補の key + PubChem にある正解の key (正解の質量窓で見つかったもの)。
# PROP-006 (p006_m2.py) と同じ定義。候補の key だけだと A' の自然被覆の窓と重複除去してあるので COCONUT と重ならず、
# eval_panels の配線検査 (COCONUT と 1 件以上重なる) に掛かる
scripts/run_limited.sh --cores 2 .venv/bin/python -c "
import pandas as pd, glob
ks = set()
for f in glob.glob('$P/j_m1_$V/*/cands_s0.parquet'):
    c = pd.read_parquet(f); ks |= set(c.loc[c['source'] == 'pubchem', 'key'])
n_c = len(ks)
tp = pd.read_parquet('$P/truth_pc_v2/truth_pc.parquet', columns=['truth_keys', 'pc_in_truth_mass'])
for k, ok in zip(tp['truth_keys'], tp['pc_in_truth_mass']):
    if ok:
        ks.update(k)
pd.DataFrame({'key': sorted(ks)}).to_parquet('$P/pubchem_keys_m1_$V.parquet', index=False); print('pubchem keys', n_c, '+ 正解', len(ks) - n_c)"
for m in m1 m1pc; do
  args=""
  for e in t0 t101 t102; do for s in 0 1 2 3 4; do
    args="$args --arm $e:$s:$P/j_${m}_$V/$e/cands_s$s.parquet --base $e:$s:data/processed/p008/own_cands/$e/cands_s$s.parquet"
  done; done
  id=p010-$( [ $m = m1 ] && echo m1 || echo m1pc )
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py $args \
    --extra-source pubchem:structure_db:$P/pubchem_keys_m1_$V.parquet --out experiments/evidence/$id --strata-id $id
done
echo "DONE p010-judge"
