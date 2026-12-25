"""PROP-123 段 0c (v5_J−): p114_replay をそのまま走らせる薄い wrapper (.venv_fwd = rdkit 2025.3.6)。先に p123_v5j_spec を import して
p114_spec の OUT と spec を差し替える (v5j_<ln> = v5 の BASE・identity は NB の submission.csv / v5jm_<ln> = BASE を e1_J− に)。
最終 25 本は <OUT>/replay/<spec>/<tag>/w_base/submission.csv (base の腕の post)、順位は rows.parquet (p114_replay の r_post)。
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p123_v5j_replay.py --spec v5j_j_c1np --arms promote_rel_x1.0 --tag t0  (--arms base だけだと base の行が重複して p114_replay の検査が落ちる。ID_ARMS の 1 本 = base と同じはずの腕を足す)
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p123_v5j_spec  # noqa: E402,F401  (p114_spec の差し替え、先に)
import p114_replay as R  # noqa: E402

if __name__ == '__main__':
    R.main()
