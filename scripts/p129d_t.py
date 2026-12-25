"""PROP-129 段 4 の LB (D+守り) の本番の時間 T: scripts/p129_t.py の式のまま、新 = D の smoke (data/processed/p129/smoke_d) に替える。
旧 = 改修の前の p129 の smoke (smoke_pre131) のまま (v5 の項から PROP-131 の改修で減った秒を引く式が旧を要る)。線 8.5 h (v2 の最大で読む)。
出力: experiments/evidence/p129d-smoke/t_smoke.json
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129d_t.py
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
import p129_t as T  # noqa: E402

T.NEW = T.P / 'p129/smoke_d'
T.EV = WT / 'experiments/evidence/p129d-smoke'
if __name__ == '__main__':
    sys.exit(T.main())
