"""PROP-082 作り直し b: 足す timsTOF の items の公式 GLACIER の予測を保存する。**.venv_fwd 専用** (GPU)。
scripts/p081_gl_dump.py をそのまま使う (INP / OUT だけ差し替え)。保存物から組み直した点 = runner の点を assert。
出力: data/processed/p082b/pred/tims_<s>/{gl_out.json,pred_index.parquet,pred_peaks.npz,done.json}
実行: CUDA_VISIBLE_DEVICES=<1-3> CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082b_gl_dump.py --names tims_0
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p081_gl_dump as D  # noqa: E402

D.INP, D.OUT = ROOT / "data/processed/p082b/items", ROOT / "data/processed/p082b/pred"
if __name__ == "__main__":
    D.main()
