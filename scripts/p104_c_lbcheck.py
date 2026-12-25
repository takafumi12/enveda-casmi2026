"""PROP-104 段 2 の LB の後の照合 (記述): c1027-C の Web 版 (casmi26-p103s-src v4) の visible の出力を、
手元の smoke (p104/s2c/visible) と δ′4 の Web 版 (p103-s3/web) と metric key の列で並べ、Web の log の [p104c] 行と
LOADED 行を数える。submission-p104c-rule の帯の内なので照合は必須ではないが、「同じ出力」の読みの裏付けとして残す。
出力: experiments/evidence/submission-p104c-lb/lbcheck.json (数だけ、分子ごとの表は保存しない)
実行: .venv/bin/python scripts/p104_c_lbcheck.py
"""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / 'scripts'))
sys.path.insert(0, str(WT / 'src'))
from casmi.metric import rdkit_version_ok  # noqa: E402
from p103_s3_lb import cmp_lists  # noqa: E402

MAIN = Path('/path/to/enveda')
P = MAIN / 'data/processed'
WEB4 = P / 'p104/web/v4'
SMOKE = P / 'p104/s2c/visible/kroot/kaggle/working/submission.csv'
WEB2 = MAIN / 'experiments/evidence/p103-s3/web/submission.csv'   # δ′4 の Web 版 (v2) の出力
LB = P / 'p104/lb/lb_57717401.csv'
OUT = WT / 'experiments/evidence/submission-p104c-lb/lbcheck.json'


def log_lines(f, tag):
    out = []
    for line in f.read_text().splitlines():
        if tag in line:
            try:
                out.append(json.loads(line.lstrip(',[').rstrip(',]'))['data'].strip())
            except Exception:
                out.append(line.strip()[:300])
    return out


def main():
    assert rdkit_version_ok()
    for f in (WEB4 / 'submission.csv', SMOKE, WEB2, LB, WEB4 / 'casmi26-p103s-src.log'):
        assert f.is_file() and f.stat().st_size > 0, f
    lb_row = LB.read_text().strip().split(',')
    assert lb_row[0] == '57717401' and 'COMPLETE' in lb_row[4], lb_row
    log = WEB4 / 'casmi26-p103s-src.log'
    p104c = log_lines(log, '[p104c]')
    loaded = log_lines(log, 'LOADED')
    removed = ('fpnet_full1.pt', 'fe_A.pt', 'fe_B.pt', 'fe_D.pt', 'ranker_v4b.pkl', 'fpnet_0.pt', 'fpnet_1.pt', 'ranker_0.pkl')
    loaded_removed = [x for x in loaded if any(r in x for r in removed)]
    health = json.loads((WEB4 / 'casmi_health.json').read_text())
    res = dict(
        lb=dict(ref=lb_row[0], date=lb_row[2], desc=lb_row[3], status=lb_row[4], public=float(lb_row[5])),
        web4_vs_smoke=cmp_lists(str(WEB4 / 'submission.csv'), str(SMOKE)),
        web4_vs_web2_delta4=cmp_lists(str(WEB4 / 'submission.csv'), str(WEB2)),
        smoke_vs_web2_delta4=cmp_lists(str(SMOKE), str(WEB2)),
        p104c_lines=p104c, n_loaded=len(loaded), loaded_removed=loaded_removed,
        web4_health={k: health.get(k) for k in ('n_mol', 'secs', 'n_errors', 'eng_nonempty', 'sub_rows', 'sub_with_stereo', 'gpu')},
        note='visible は train の抜粋のダミー (実分子 12・CCO 388)。一致の数だけ、統計は取らない')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
