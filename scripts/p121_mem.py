"""PROP-121 M の測り直し (rules.json amend_M_instrument、runner 8)。

A の子プロセス (a121.nb.cli) を NB と同じコマンド・env・4 worker・e180_400 の smoke の cfg で単独で走らせ (out_dir だけ替える)、
子と子孫の /proc/<pid>/smaps_rollup を 1 秒ごとに標本する。

  増え   = 時刻ごとの Σ(Pss_Anon + Pss_Shmem) の最大 (fork の COW の共有ページは共有する本数で割られる)
  全体   = NB の A のセルの前の主 (smoke の p121_health.json の mem_gb の before と anon_before の大きい方)
           + 増え + file の上限 (時刻ごとの max_p(Rss_p − Anonymous_p) の最大)
  旧の計器の再現 = Σ Anonymous の最大 − 0 (子の木だけ)

出力: experiments/evidence/p121-smoke/mem_remeasure.json (集計だけ)、data/processed/p121/mem/{series.jsonl,child.log,...}
起動: scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p121_mem.py
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / 'data').resolve()
SM = DATA / 'processed/p121/smoke/e180_400/kroot/kaggle/working'
OUT = DATA / 'processed/p121/mem'
EV = ROOT / 'experiments/evidence/p121-smoke/mem_remeasure.json'
KEYS = ('Rss', 'Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem', 'Anonymous', 'Private_Clean', 'Private_Dirty', 'Shared_Clean', 'Shared_Dirty', 'Swap')


def tree(pid0):
    kids = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                kids.setdefault(int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1]), []).append(int(d))
            except Exception:
                pass
    st, seen = [pid0], []
    while st:
        p = st.pop()
        if p in seen:
            continue
        seen.append(p)
        st += kids.get(p, [])
    return seen


def rollup(p):
    try:
        t = open(f'/proc/{p}/smaps_rollup').read()
    except Exception:
        return None
    r = {}
    for ln in t.split('\n'):
        k = ln.split(':', 1)[0]
        if k in KEYS:
            r[k] = int(ln.split()[1]) / 1048576   # GB
    return r


def main():
    cfg = json.load(open(SM / 'p121/cfg.json'))
    OUT.mkdir(parents=True, exist_ok=True)
    cfg['out_dir'] = str(OUT / 'child_out')
    os.makedirs(cfg['out_dir'], exist_ok=True)
    assert cfg['workers'] == 4, cfg['workers']
    json.dump(cfg, open(OUT / 'cfg.json', 'w'), indent=1)
    h = json.load(open(SM / 'p121_health.json'))
    mg = h['mem_gb']
    main_before = max(mg['before'], mg['anon_before'])
    p121_dir = cfg['heads'].rsplit('/head', 1)[0]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    series, peak, state = [], {}, dict(run=True, n_proc_max=0)
    at_peak = {}

    def samp(pid0):
        t0 = time.time()
        while state['run']:
            rs = {p: rollup(p) for p in tree(pid0)}
            rs = {p: r for p, r in rs.items() if r}
            if rs:
                s = {k: sum(r.get(k, 0.0) for r in rs.values()) for k in KEYS}
                s['anon_pss'] = s['Pss_Anon'] + s['Pss_Shmem']
                s['file_upper'] = max(r.get('Rss', 0) - r.get('Anonymous', 0) for r in rs.values())
                s['n_proc'] = len(rs)
                s['t'] = round(time.time() - t0, 1)
                series.append(s)
                for k, v in s.items():
                    if k != 't' and v > peak.get(k, -1):
                        peak[k] = v
                        if k == 'anon_pss':
                            at_peak.clear()
                            at_peak.update(t=s['t'], procs={str(p): {k2: round(v2, 3) for k2, v2 in r.items()} for p, r in rs.items()})
            time.sleep(1)

    t0 = time.time()
    with open(OUT / 'child.log', 'w') as lf:
        pr = subprocess.Popen([sys.executable, '-c', f'import sys; sys.path.insert(0, {p121_dir!r}); from a121 import nb; nb.cli({str(OUT / "cfg.json")!r})'],
                              env=env, stdout=lf, stderr=subprocess.STDOUT)
        th = threading.Thread(target=samp, args=(pr.pid,), daemon=True)
        th.start()
        rc = pr.wait(timeout=5 * 3600)
    state['run'] = False
    th.join()
    assert rc == 0, f'子プロセスが落ちた rc {rc} ({OUT}/child.log)'
    assert series and peak.get('anon_pss', 0) > 0, '標本が 0 (配線)'
    with open(OUT / 'series.jsonl', 'w') as f:
        for s in series:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}) + '\n')
    meta = json.load(open(Path(cfg['out_dir']) / 'meta.json')) if (Path(cfg['out_dir']) / 'meta.json').exists() else {}
    inc = peak['anon_pss']
    total = main_before + inc + peak['file_upper']
    res = dict(prop='PROP-121', rule='experiments/evidence/p121-rule/rules.json amend_M_instrument', lane='e180_400', workers=cfg['workers'],
               secs=round(time.time() - t0, 1), n_samples=len(series), n_proc_max=int(peak['n_proc']),
               peak_gb={k: round(v, 3) for k, v in peak.items() if k not in ('n_proc',)},
               main_before_gb=main_before, inc_gb=round(inc, 3), file_upper_gb=round(peak['file_upper'], 3), total_gb=round(total, 3),
               old_instrument=dict(anon_sum_peak_child_tree=round(peak['Anonymous'], 3), nb_smoke=dict(mg, inc_anon=round(mg['anon_peak'] - mg['anon_before'], 2))),
               at_peak=at_peak, child_meta={k: meta.get(k) for k in ('n_tasks', 'n_built', 'probe_secs', 'secs', 'workers', 'n_exception')},
               line=dict(inc_le=6.0, total_le=24.0), pass_=bool(inc <= 6.0 and total <= 24.0))
    EV.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV, 'w'), indent=1, ensure_ascii=False)
    print(f"[p121 mem] inc (ΣPss_Anon+Shmem の最大) {inc:.2f} GB | 全体 {total:.2f} GB (主 {main_before} + file 上限 {peak['file_upper']:.2f}) | "
          f"ΣAnonymous の最大 {peak['Anonymous']:.2f} | ΣPss {peak['Pss']:.2f} | 本数 {int(peak['n_proc'])} | pass {res['pass_']}", flush=True)
    print('=== p121 mem DONE', flush=True)


if __name__ == '__main__':
    main()
