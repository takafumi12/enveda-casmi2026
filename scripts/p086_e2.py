"""PROP-086 段 1 ①・③: 提出 NB の engine 2 の実装 (混ぜた採点 + 窓だけの採点の 2 回) を手元で回し、保存物と一致するかを確かめる。

engine のソースは PROP-085 の注入のパッチ (scripts/p085_e2.py の sources()) と同じ。runner だけを 2 回採点の版 (RUNNER86) に替える:
  E.score_molecules を包み、main の中の 2 回の呼び出し (ours → pv) ごとに、rec の候補ごとの配列 (PER_CAND) を元の n 行で切った採点もする。
  list (eng_lists.json) = 窓だけの採点 = 本線と同じであるべき。合意の表 (p086_agree.json) = 混ぜた採点の list (40 本) の中の注入の候補の順位。
  p085_inj.pkl (085 と同じ形、inj_blend_rank は混ぜた採点の blend の順位) も書く。
確かめること (panel e180_400・mb116、規則 p086-prereg の stage1 ①):
  (i) eng_lists.json = data/processed/p071/e2/new/<panel>/eng_lists.json (全分子、文字列一致)
  (ii) p086_agree.json = data/processed/p086/agree/<panel>.json (段 0 の合意の入力、全分子)
  (iii) 注入の行の blend の順位 = data/processed/p085/e2/e2k25/<panel>/p085_inj.pkl (全分子)
panel visible (可視 12、③ の計器の手元の側): 出力を残すだけ (Kaggle の commit の値と後で比べる)。
--base p084 (U7、PROP-084 採用時): engine のソース = PROP-084 の casmi_engine.py (本線 + PubChemLite の 17 行、main の
  scripts/p084_parts.engine_sources) に同じ注入のパッチ、入力に PCL Dataset を足す (p084_e2.py と同じ置き方・sha256)。出力 data/processed/p086/e2p84/。
  確かめること: (i) eng_lists.json = data/processed/p084/e2/pcl/<panel>/eng_lists.json (全分子)、PCL の新しい構造の数 = 356,820・skipped なし。
  合意の表と blend の順位は p084 の土台での新しい値 (段 0 の再生の入力になる、比べる保存物は無い)
usage:
  CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p086_e2.py --panel e180_400
"""
from __future__ import annotations

import argparse, json, os, pickle, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_e2 as P5  # noqa: E402

OUT = os.path.join(ROOT, 'data/processed/p086/e2')
VIS = 'data/processed/p033/local/commit12'
VIS_COMP = os.path.join(ROOT, 'data/processed/p086/visible_comp')   # 可視 test の先頭 12 分子 (NB の SMOKE switch と同じ)

RUNNER86 = r'''"""[PROP-086] engine 2 の runner: 混ぜた採点 (窓 ∪ 枠の 25 本) と窓だけの採点 (rec の候補ごとの配列を元の n 行で切る) の 2 回。
list (eng_lists.json) は窓だけの採点 = 本線と同じ。合意の表 (p086_agree.json) は混ぜた採点の list (40 本) の中の注入の候補の順位。"""
import os, sys, json, time, pickle
import numpy as np
PER_CAND = ('cand', 'lib', 'lib_mean', 'libsh', 'lib_cnt', 'frag', 'frag_ad', 'frag_mean', 'frag_pol')


def lists_from(E, recs, bl, n=40):
    res = {}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        order = np.argsort(-bl[mid], kind='mergesort')[:80]
        smis, keys, seen = [], [], set()
        for c in r['cand'][order]:
            s = E.POOL['smiles'][c]; k = E.canon_key(s)
            if k is None or k in seen:
                continue
            seen.add(k); smis.append(s); keys.append(k)
            if len(smis) >= n:
                break
        res[str(mid)] = dict(smiles=smis, keys=keys)
    return res


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    test, train, sample, out = sys.argv[1:5]
    agree_out = os.path.join(os.path.dirname(out), 'p086_agree.json')
    import casmi_engine as E
    _orig_find = E.find
    def _find(n):
        if n == 'fp_bits.npy':
            return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
        return _orig_find(n)
    E.find = _find
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200
    SC = dict(orig=[])
    _score0 = E.score_molecules

    def _slice(r):
        d = E._P85['inj'].get(str(r['mid']))
        if not d or not d['idx'] or not len(r['cand']):
            return r
        n = d['n_orig']
        o = dict(r)
        for k in PER_CAND:
            if k in r and r[k] is not None:
                assert len(r[k]) == len(r['cand']), ('PER_CAND の長さ', k, r['mid'])
                o[k] = r[k][:n]
        assert len(o['cand']) == n and np.all(o['cand'] < E.POOL['n0'])
        return o

    def _score2(recs, rankers, blocks, use_fp):
        SC['orig'].append(_score0([_slice(r) for r in recs], rankers, blocks, use_fp))
        return _score0(recs, rankers, blocks, use_fp)
    E.score_molecules = _score2
    import glob
    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    print('engine fp models', fp_models, flush=True)
    T0 = time.time()
    subs, recs, S = E.main(test, train, sample, E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz'), fp_models,
                           workers=__WORKERS__, w_pv=0.88)
    assert len(SC['orig']) == 2, len(SC['orig'])
    s_ours_o, s_pv_o = SC['orig']                       # main は ours → pv の順に採点する
    bl_o = E.blend_scores(s_pv_o, s_ours_o, 0.88)
    bl_m = E.blend_scores(S['pv'], S['ours'], 0.88)
    recs_o = [_slice(r) for r in recs]
    res = lists_from(E, recs_o, bl_o)
    mix = lists_from(E, recs, bl_m)
    P = E.POOL; X = E._P85
    agree, rec_out = {}, {}
    for r in recs:
        mid = str(r['mid'])
        d = X['inj'].get(mid)
        if not d or not d['idx'] or r['mid'] not in bl_m:
            continue
        inj = [P['smiles'][i] for i in d['idx']]
        s = set(inj)
        agree[mid] = dict(inj=inj, rank={x: i + 1 for i, x in enumerate(mix[mid]['smiles']) if x in s})
        order = np.argsort(-bl_m[r['mid']], kind='mergesort')
        rank = np.empty(len(order), np.int64); rank[order] = np.arange(1, len(order) + 1)
        n = d['n_orig']
        rec_out[mid] = dict(n_orig=n, inj_smiles=inj, inj_pc_rank=d['pc_rank'], inj_blend_rank=rank[n:].tolist(), n_cand=int(len(r['cand'])))
    assert agree, '合意の表が空 (注入の配線)'
    json.dump(res, open(out, 'w'))
    json.dump(agree, open(agree_out, 'w'))
    pickle.dump(dict(rec=rec_out, log=X['log'], n0=X['n0'], n_pool=len(P['mass'])), open(os.path.join(os.path.dirname(out), 'p085_inj.pkl'), 'wb'))
    print('[p086] agree', len(agree), 'molecules; agree<=2', sum(any(v <= 2 for v in a['rank'].values()) for a in agree.values()), flush=True)
    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)
'''


def code_commit() -> str:
    """このスクリプトの最後の commit (作業ツリーに差分があれば '+dirty')。check に刻み、chain の have() が今のコードと照らす"""
    import subprocess
    h = subprocess.run(['git', 'log', '-1', '--format=%H', '--', 'scripts/p086_e2.py'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    d = subprocess.run(['git', 'status', '--porcelain', '--', 'scripts/p086_e2.py'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return h + ('+dirty' if d else '')


def _main_scripts():
    import subprocess
    c = subprocess.run(['git', 'rev-parse', '--git-common-dir'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return os.path.join(os.path.dirname(os.path.abspath(os.path.join(ROOT, c))), 'scripts')


P84_SCRIPTS = next(d for d in (HERE, _main_scripts()) if os.path.exists(os.path.join(d, 'p084_parts.py')))   # 自分の scripts → main の scripts (PROP-084 は merge 済み)


CODE_COMMIT_AT_START = code_commit()   # 起動の時点のコード (終わりの時点で数えると途中の commit を刻んでしまう)


def links_resolved(inp: str) -> None:
    """p085_e2.run が張る資産の link を、先に実体のパス (Path.resolve()) で張っておく (run は既にある link を張り直さない)"""
    import p035_e2 as E2
    import p071_e2 as E71
    os.makedirs(inp, exist_ok=True)
    name, bdir = E71.BIO["new"]
    pairs = [(d, os.path.join(E2.P026_ASSETS, d)) for d in E2.E2_DIRS if d != "chebi-lipidmaps-casmi26"] + [(name, bdir)]
    for nm, src in pairs:
        dst, tgt = os.path.join(inp, nm), str(Path(src).resolve())
        if os.path.islink(dst) and os.readlink(dst) != tgt:
            os.remove(dst)
        if not os.path.islink(dst):
            os.symlink(tgt, dst)


def p84_setup(panel: str) -> str:
    """--base p084: engine のソースを p084 に替え、PCL Dataset を kroot/input に置く。出力 dir を返す"""
    import importlib
    if P84_SCRIPTS not in sys.path:
        sys.path.insert(0, P84_SCRIPTS)
    Q = importlib.import_module('p084_parts')
    import p035_e2 as E2
    import p071_e2 as E71
    _src84 = Q.engine_sources()               # 本線の sources() から作る (差し替えの前に 1 回だけ。再帰しない)
    E2.sources = lambda: dict(_src84)        # P5.sources() が読む engine のソース (+ 注入のパッチ)
    out = os.path.join(ROOT, 'data/processed/p086/e2p84')
    inp = os.path.join(out, 'e2k25', panel, 'kroot', 'input')
    os.makedirs(inp, exist_ok=True)
    dst = os.path.join(inp, Q.PCL_DS_NAME)
    tgt = str(Path(Q.PCL_LOCAL).resolve())                          # link の先は実体のパス (worktree の data を経由しない)
    if os.path.islink(dst) and os.readlink(dst) != tgt:             # 前の起動の古い link を張り直す
        os.remove(dst)
    if not os.path.islink(dst):
        os.symlink(tgt, dst)
    links_resolved(inp)
    assert os.path.exists(os.path.join(dst, 'pubchemlite_fp.npy')), f'PCL が link の先に無い {os.readlink(dst)}'
    sha = {f: E71._sha_file(os.path.join(Q.PCL_LOCAL, f)) for f in Q.PCL_SHA}
    assert sha == Q.PCL_SHA, sha
    return out, Q


def run(panel: str, base: str = 'p071') -> dict:
    P5.RUNNER = RUNNER86
    global OUT
    Q = None
    if base == 'p084':
        OUT, Q = p84_setup(panel)
    P5.OUT = OUT
    if panel == 'visible':
        P5.PCW['visible'] = VIS
        comp = VIS_COMP
    else:
        comp = None
    meta = P5.run('e2k25', panel, comp)            # 085 の run: 置き方・注入の健全性の式・meta.json
    work = os.path.join(OUT, 'e2k25', panel)
    res = json.load(open(os.path.join(work, 'eng_lists.json')))
    ag = json.load(open(os.path.join(work, 'p086_agree.json')))
    out = dict(panel=panel, secs=meta['secs'], n=len(res), n_agree_mol=len(ag), inj=meta['inj'], code_commit=CODE_COMMIT_AT_START)
    if base == 'p084':
        import re
        lg = open(os.path.join(work, 'eng_runner.log')).read()
        n = re.findall(r"\+ PubChemLite CC0 ([0-9,]+) new structures", lg)
        assert 'PubChemLite CC0 skipped' not in lg and len(n) == 1 and int(n[0].replace(',', '')) == Q.N_PCNEW, ('PCL の読み込み', n)
        out.update(base='p084', pcl_new=int(n[0].replace(',', '')))
        refp = os.path.join(ROOT, 'data/processed/p084/e2/pcl', 'visible12' if panel == 'visible' else panel, 'eng_lists.json')
        ref = json.load(open(refp))
        bad1 = [m for m in res if res[m] != ref.get(m)]
        out.update(list_vs_p084=dict(n=len(res), n_ref=len(ref), mismatch=len(bad1), ex=bad1[:5]))
        full = set(res) <= set(ref) if panel == 'visible' else len(res) == len(ref)   # p084 の visible12 は可視 test 全体 (400) を回した保存物
        out['ok'] = bool(not bad1 and full and len(ag) > 0 and meta['inj']['added'] > 0)
    elif panel == 'visible':      # 計器の手元の側: 12 分子の表が全部あり注入がある (ok を明示する、chain の have() は ok の無い check を数えない)
        out['ok'] = bool(len(res) == 12 and len(ag) == 12 and meta['inj']['added'] > 0)
    else:
        ref = json.load(open(os.path.join(ROOT, 'data/processed/p071/e2/new', panel, 'eng_lists.json')))
        bad1 = [m for m in res if res[m] != ref.get(m)]
        ag0 = json.load(open(os.path.join(ROOT, 'data/processed/p086/agree', f'{panel}.json')))
        bad2 = [m for m in set(ag) | set(ag0) if ag.get(m) != ag0.get(m)]
        X1 = pickle.load(open(os.path.join(work, 'p085_inj.pkl'), 'rb'))['rec']
        X0 = pickle.load(open(os.path.join(ROOT, 'data/processed/p085/e2/e2k25', panel, 'p085_inj.pkl'), 'rb'))['rec']
        bad3 = [m for m in X0 if X0[m]['inj_blend_rank'] != X1.get(m, {}).get('inj_blend_rank')]
        out.update(list_vs_p071=dict(n=len(res), n_ref=len(ref), mismatch=len(bad1), ex=bad1[:5]),
                   agree_vs_stage0=dict(mismatch=len(bad2), ex=bad2[:5]),
                   blend_rank_vs_p085=dict(mismatch=len(bad3), ex=bad3[:5]))
        out['ok'] = bool(not bad1 and len(res) == len(ref) and not bad2 and not bad3)
    json.dump(out, open(os.path.join(work, 'p086_check.json'), 'w'), indent=1)
    print('[p086 e2]', json.dumps(out, ensure_ascii=False), flush=True)
    if panel != 'visible' or base == 'p084':
        assert out['ok'], f'段 1 ① / U7: {panel} ({base}) が保存物と違う'
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=['e180_400', 'e180_rest1172', 'mb116', 'visible'], required=True)
    ap.add_argument('--base', choices=['p071', 'p084'], default='p071')
    a = ap.parse_args()
    run(a.panel, a.base)
