#!/usr/bin/env bash
# PROP-067: 学習データの前処理 chain (U1・U2 に依らない段)。データ選び → ms-pred の形 → MAGMa → 部分式 → 強度 → F50 の別名。
# ms-pred のスクリプトは無改変 (p065_probe.sh と同じ 3 段)。各段は成果物があれば飛ばす (やり直し可)。
# 実行: nohup scripts/notify_run.sh p067-prep data/processed/p067/logs/prep.log -- scripts/run_limited.sh --cores 24 bash scripts/p067_prep.sh &
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/.venv_fwd/bin/python
MSP=$ROOT/data/external/ms-pred
WORK=$ROOT/data/processed/p067/work
DS=data/spec_datasets/p067
NW=${CASMI_MAX_WORKERS:-24}
EV=$ROOT/experiments/evidence/p067-data
mkdir -p "$EV" "$WORK"
t() { local s=$(date +%s); "$@"; echo "[p067] $* : $(( $(date +%s) - s )) s" | cut -c1-200 | tee -a "$EV/times.log"; }

[ -f "$ROOT/data/processed/p067/sel.parquet" ] || t "$ROOT/.venv/bin/python" "$ROOT/scripts/p067_data.py"
[ -f "$WORK/$DS/labels_all.tsv" ] || t "$PY" "$ROOT/scripts/p067_write.py" write
cd "$WORK"
[ -f "$DS/magma_outputs/magma_tree.hdf5" ] || t "$PY" "$MSP/src/ms_pred/magma/run_magma.py" --spectra-dir "$DS/spec_files.hdf5" \
  --output-dir "$DS/magma_outputs" --spec-labels "$DS/labels_all.tsv" --max-peaks 50 --ppm-diff 20 --workers "$NW"
[ -f "$DS/subformulae/no_subform.hdf5" ] || t "$PY" "$MSP/data_scripts/forms/01_assign_subformulae.py" --data-dir "$DS" \
  --labels-file "$DS/labels_all.tsv" --use-all --output-dir-name no_subform.hdf5 --num-workers "$NW"
[ -f "$DS/magma_outputs/magma_tree_with_inten.hdf5" ] || t "$PY" "$MSP/data_scripts/dag/add_dag_intens.py" \
  --pred-dag-path "$DS/magma_outputs/magma_tree.hdf5" --true-dag-path "$DS/subformulae/no_subform.hdf5" \
  --out-dag-path "$DS/magma_outputs/magma_tree_with_inten.hdf5" --num-workers "$NW" --magma-output
[ -f "$EV/alias_info.json" ] || t "$PY" "$ROOT/scripts/p067_write.py" alias
# MAGMa の木の付いた割合 (層ごと、中止条件 5%)
EV="$EV" "$PY" - <<'EOF'
import json, os, h5py, pandas as pd
from pathlib import Path
ds = Path("data/spec_datasets/p067"); ev = Path(os.environ["EV"])
lab = pd.read_csv(ds / "labels_all.tsv", sep="\t", usecols=["spec"])
with h5py.File(ds / "magma_outputs/magma_tree_with_inten.hdf5", "r") as h5:
    have = {k.rsplit("_collision", 1)[0] for k in h5.keys()}
lab["layer"] = lab.spec.map(lambda s: "M" if s.startswith("MassSpecGym") else "tr")
sel = pd.read_parquet(Path.cwd().parents[0] / "sel.parquet", columns=["row", "layer"])
lay = dict(zip("tr" + sel.row.astype(str), sel.layer))
lab["layer"] = [lay.get(s, l) for s, l in zip(lab.spec, lab.layer)]
lab["tree"] = lab.spec.isin(have)
out = {l: {"n": int(len(g)), "tree_frac": round(float(g.tree.mean()), 4)} for l, g in lab.groupby("layer")}
(ev / "magma_cover.json").write_text(json.dumps(out, indent=1)); print(out)
bad = {l: v for l, v in out.items() if l in ("E", "O", "M") and v["tree_frac"] < 0.95}
# 5% を超えた層は、司令・ユーザーが承認した逸脱 (ledger p067-prep-deviation、deviation.json) に同じ層が書かれているときだけ通す。
# 木の無い spectrum は ms-pred の dataset が読み込み時に外す (DAGDataset の valid_spec_ids)
dev = ev / "deviation.json"
approved = json.loads(dev.read_text()).get("layers", []) if dev.exists() else []
print("層ごとの除外率:", {l: round(1 - v["tree_frac"], 4) for l, v in out.items()}, "承認済みの逸脱:", approved)
assert set(bad) <= set(approved), f"MAGMa の木の付かない率 > 5% (承認されていない層): {bad}"
EOF
echo "[p067] prep done"
