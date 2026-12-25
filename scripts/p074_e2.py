"""PROP-074 gate 0: 本線 p071 の engine 2 (b421 cell 6 = p071-src の ENG_FILES、BIO = new) を ranker の設定だけ替えて手元の panel で回す。

置き方は scripts/p071_e2.py の --bio new と同じ (kroot/input に E2 の資産のリンク、BIO は sergiomalv の 1 組だけ)。
cfg (ranker の設定):
  bag     = dmitriigluzdov v51 の 4 行 (casmi_engine.py RANK.SEEDS (0,1) → (0..5)・RANK.GBM depth 6 → 7、pv.py SEEDS (0..3) → (0..7)・
            CFG.GBM depth 6 → 7)。置き換え後の 2 file が v51 の ENG_FILES と sha256 で一致することを assert
            注 (gate 0 で判明): seed の 2 行は**どちらも効かない**。pv.py の SEEDS はどこからも読まれず (fit_pv_rankers は既定引数
            seeds=(0, 1, 2, 3) で呼ばれる)、casmi_engine の RANK.SEEDS は eng_runner.py (v51・v7c・本線で sha256 同一) が
            `E.RANK.SEEDS = (0, 1)` で上書きする → 実際の変化は depth 6 → 7 (ours 4 GBM・pv 8 GBM の両方) だけ。v51 も同じ
  bagalt  = bag と同じ形で seed 集合だけ別 (ours は eng_runner の上書きを (2, 3) に、pv は既定引数を (4,5,6,7) に) = bag の seed の床
  basealt = 本線と同じ形 (depth 6) で seed 集合だけ別 (同上) = 本線の seed の床
  (1 回目の bagalt・basealt は ours の seed が上書きで戻り pv の seed だけが違った → *_pvseed に改名して残す)
時間の計測のため、どの cfg でも main() に log 行を 3 つ足す (frag 後・ours の採点後・pv の採点後。値は変えない)。
出力: <work>/eng_lists.json・eng_runner.log・meta.json (cfg・置き換えた file の sha256・段ごとの秒)
usage:
  CUDA_VISIBLE_DEVICES=1 CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p074_e2.py \
      --cfg bag --comp data/processed/p033/panels/mb116 --work data/processed/p074/e2/bag/mb116
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p035_e2 as E2  # noqa: E402
import p071_e2 as E71  # noqa: E402

V51 = os.path.join(ROOT, 'data/external/pub_weekly/dmitriigluzdov__casmi-26-from-spectra-to-structures/v51.ipynb')
CE_SEEDS_OLD = '    SEEDS = (0, 1)\n    GBM = dict(max_depth=6, max_iter=500'
PV_SEEDS_OLD = '    SEEDS = (0, 1, 2, 3)\n    GBM = dict(max_depth=6, max_iter=500'
PV_DEF_OLD = 'def fit_pv_rankers(pv_rank_path, priors=(0.30, 0.60), seeds=(0, 1, 2, 3)):'
CE_V51 = ('    SEEDS = (0, 1, 2, 3, 4, 5)  # 6-seed bag (ghazarosbarseghyan91 v14 seeds)\n'
          '    GBM = dict(max_depth=7, max_iter=500')
PV_V51 = ('    SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)  # 8-seed bag (ghazarosbarseghyan91 v14 seeds)\n'
          '    GBM = dict(max_depth=7, max_iter=500')
TIMING = [('    compute_frag(recs, workers)\n', '    compute_frag(recs, workers)\n    log("[p074] frag done")\n'),
          ('    del ours\n', '    log("[p074] ours scored")\n    del ours\n'),
          ('    del pvr\n', '    log("[p074] pv scored")\n    del pvr\n')]


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def v51_files() -> dict:
    nb = json.load(open(V51))
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        for line in ''.join(c['source']).splitlines():
            if line.startswith('ENG_FILES = {'):
                return ast.literal_eval(line.split('=', 1)[1].strip())
    raise SystemExit('v51 に ENG_FILES が無い')


def _rep(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, (old[:60], s.count(old))
    return s.replace(old, new)


def patched(cfg: str) -> dict:
    """cfg の置き換えをした {file: source} (b421 の 4 file から)。"""
    src = E2.sources()
    ce, pv = src['casmi_engine.py'], src['pv.py']
    if cfg in ('bag', 'bagalt'):
        ce, pv = _rep(ce, CE_SEEDS_OLD, CE_V51), _rep(pv, PV_SEEDS_OLD, PV_V51)
        v = v51_files()
        assert _sha(ce) == _sha(v['casmi_engine.py']) and _sha(pv) == _sha(v['pv.py']), 'v51 の engine 2 と一致しない'
        if cfg == 'bagalt':
            ce = _rep(ce, '    SEEDS = (0, 1, 2, 3, 4, 5)  #', '    SEEDS = (6, 7, 8, 9, 10, 11)  #')
            ce = _rep(ce, PV_DEF_OLD, PV_DEF_OLD.replace('seeds=(0, 1, 2, 3)', 'seeds=(4, 5, 6, 7)'))
    elif cfg == 'd7':      # 提出の版 (ユーザー決定 10-17: 効かない seed の 2 行は入れない) = depth の 2 行だけ
        ce = _rep(ce, CE_SEEDS_OLD, CE_SEEDS_OLD.replace('max_depth=6', 'max_depth=7'))
        pv = _rep(pv, PV_SEEDS_OLD, PV_SEEDS_OLD.replace('max_depth=6', 'max_depth=7'))
    elif cfg == 'd6':      # 本線のまま (可視 12 分子の基準を作る用)
        pass
    elif cfg == 'basealt':
        ce = _rep(ce, CE_SEEDS_OLD, CE_SEEDS_OLD.replace('(0, 1)', '(2, 3)'))
        ce = _rep(ce, PV_DEF_OLD, PV_DEF_OLD.replace('seeds=(0, 1, 2, 3)', 'seeds=(4, 5, 6, 7)'))
    else:
        raise SystemExit(cfg)
    er = src['eng_runner.py']
    if cfg in ('bagalt', 'basealt'):      # eng_runner の上書き (E.RANK.SEEDS = (0, 1)) が ours の seed を決める
        er = _rep(er, 'E.RANK.SEEDS = (0, 1);', 'E.RANK.SEEDS = (2, 3);')
    for a, b in TIMING:
        ce = _rep(ce, a, b)
    out = dict(src, **{'casmi_engine.py': ce, 'pv.py': pv, 'eng_runner.py': er})
    return out


def run(cfg: str, comp: str, work: str, bio: str = 'new') -> dict:
    comp = os.path.abspath(comp)
    work = os.path.abspath(work)
    assert '/p074/' in work, 'work dir は data/processed/p074/ の下に限る'
    out = os.path.join(work, 'eng_lists.json')
    assert not os.path.exists(out), f'{out} が既にある (やり直すなら dir ごと消す)'
    inp = os.path.join(work, 'kroot', 'input')
    eng = os.path.join(work, 'eng')
    os.makedirs(inp, exist_ok=True)
    os.makedirs(eng, exist_ok=True)
    name, bdir = E71.BIO[bio]      # 設計レビュー B1: 旧 BIO の土台でも depth 7 を回して ρ を測る
    for d in E2.E2_DIRS:
        if d == 'chebi-lipidmaps-casmi26':
            continue
        dst = os.path.join(inp, d)
        if not os.path.islink(dst):
            os.symlink(os.path.join(E2.P026_ASSETS, d), dst)
    dst = os.path.join(inp, name)
    if not os.path.islink(dst):
        os.symlink(bdir, dst)
    hits = sorted(glob.glob(os.path.join(inp, '**', 'bio_fp.npy'), recursive=True))
    assert len(hits) == 1 and os.path.dirname(os.path.realpath(hits[0])) == os.path.realpath(bdir), hits
    src = patched(cfg)
    ncpu = len(os.sched_getaffinity(0))
    for k, v in src.items():
        v = v.replace('/kaggle/input', inp)
        if k == 'eng_runner.py':
            assert v.count('workers=os.cpu_count()') == 1
            v = v.replace('workers=os.cpu_count()', f'workers={ncpu}')
        open(os.path.join(eng, k), 'w').write(v)
    t0 = time.time()
    cmd = [sys.executable, os.path.join(eng, 'eng_runner.py'), os.path.join(comp, 'test.parquet'),
           os.path.join(comp, 'train.parquet'), os.path.join(comp, 'sample_submission.csv'), out]
    r = subprocess.run(cmd, cwd=eng, env=dict(os.environ), capture_output=True, text=True)
    open(os.path.join(work, 'eng_runner.log'), 'w').write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.load(open(out))
    assert res and all(v['smiles'] for v in res.values()), 'engine 2 の list が空'
    bio_line = [l for l in r.stdout.splitlines() if 'ChEBI/LIPID MAPS' in l]
    assert len(bio_line) == 1 and {'new': '98,433', 'old': '62,744'}[bio] in bio_line[0], bio_line
    # 段ごとの秒 (engine の log() の経過秒)
    T = {}
    for l in r.stdout.splitlines():
        m = re.match(r'\[\s*(\d+)s\] (.*)', l.strip())
        if not m:
            continue
        t, msg = int(m.group(1)), m.group(2)
        for key, pat in (('frag_start', 'MetFrag-lite on'), ('frag_done', '[p074] frag done'), ('ours_fit', 'our ranker:'),
                         ('ours_scored', '[p074] ours scored'), ('pv_fit', 'prvsiyan ranker:'), ('pv_scored', '[p074] pv scored'),
                         ('ready', 'submissions ready')):
            if msg.startswith(pat):
                T[key] = t
    gbm = re.findall(r'(our|prvsiyan) ranker: (\d+) GBMs', r.stdout)
    assert len(T) == 7, T
    meta = dict(cfg=cfg, bio=bio, sha256={k: _sha(src[k]) for k in ('casmi_engine.py', 'pv.py')}, n_gbm=dict(gbm),
                stage_secs=dict(ours_fit=T['ours_fit'] - T['frag_done'], ours_score=T['ours_scored'] - T['ours_fit'],
                                pv_fit=T['pv_fit'] - T['ours_scored'], pv_score=T['pv_scored'] - T['pv_fit']),
                log_t=T, secs=round(time.time() - t0), workers=ncpu, n=len(res), comp=comp, bio_log=bio_line[0].strip())
    json.dump(meta, open(os.path.join(work, 'meta.json'), 'w'), indent=1)
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', choices=['bag', 'bagalt', 'basealt', 'd7', 'd6'])
    ap.add_argument('--comp')
    ap.add_argument('--work')
    ap.add_argument('--bio', choices=['new', 'old'], default='new')
    ap.add_argument('--check', action='store_true', help='置き換えだけ確かめて終わる')
    a = ap.parse_args()
    if a.check:
        for c in ('bag', 'bagalt', 'basealt', 'd7', 'd6'):
            s = patched(c)
            print(c, {k: _sha(s[k])[:12] for k in ('casmi_engine.py', 'pv.py')},
                  re.findall(r'SEEDS = \([^)]*\)|max_depth=\d|seeds=\([^)]*\)', s['casmi_engine.py'] + s['pv.py'] + s['eng_runner.py']))
    else:
        print(run(a.cfg, a.comp, a.work, a.bio), flush=True)
