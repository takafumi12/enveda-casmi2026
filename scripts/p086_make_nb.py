"""PROP-086: 攻めの本線 casmi26-p071-src v2 に P+ (engine 2 の合意を昇格の追加の引き金に) を入れた提出 NB を作る (push はしない)。

変えるもの (文字列は段 0・段 1 で手元で試したものから作る = parity):
  ① セルの順: cell 10-11 (PubChem 枠の markdown・code) を cell 7 (engine 2 の markdown) の前へ。engine 2 は枠の後に走る
  ② cell 8 (engine 2): casmi_engine.py = scripts/p085_e2.sources() の注入のパッチ版、eng_runner.py = scripts/p086_e2.RUNNER86 (2 回採点、
     workers は os.cpu_count())。subprocess の前に枠の 25 本を /kaggle/working/p086_inj.json に書き、env P085_INJ で渡す
  ③ cell 22: 見出しの次の行に合意の定義 (scripts/p086_replay.AG_DEFS + 合成の追加の表)、昇格の条件に ' or _ag86(mid, p)'
  ④ cell 23 (commit): 合意で新しく昇格する分子を数えて記録 ⑤ cell 24: hidden の会計に合意 (p086_replay.C24_REPL)、commit の合成に
     合意の陽性 (rel 120 + 合意 → 昇格) を足す ⑥ cell 24 の後に合意の健全性セル (hidden: 引けた率・新しい昇格の率の帯、commit: 表の被覆)
他のセルは無改変 (sha256 で assert)。土台 = data/processed/kaggle_push/casmi26-p071-src (nb_build.json の sha256 と照合)。
--base p084 (U7、本線 p084 = p071 + engine 2 に PubChemLite): 土台 = data/processed/kaggle_push/casmi26-p084-src、engine の元の文字列 =
  PROP-084 の casmi_engine.py (scripts/p084_parts.engine_sources)。さらに XF の健全性セルの後に「XF の対象 (c19 の上位 10 本) のうち GL2 の点が
  付いた割合」を記録するセルを足す (PROP-084 §8 派生 #1、記録だけ)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p086_make_nb.py --out data/processed/kaggle_push/casmi26-p086-src --slug casmi26-p086-src [--base p084]
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402
import p035_e2 as E2  # noqa: E402
import p085_e2 as P5  # noqa: E402
import p086_e2 as P6E  # noqa: E402
import p086_replay as P6R  # noqa: E402

BASE_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p071-src')
AG_PATH_NB = '/kaggle/working/p086_agree.json'
INJ_PATH_NB = '/kaggle/working/p086_inj.json'
TAG = '# [PROP-086 追加]'
AG_DEFS_NB = P6R.AG_DEFS.replace("_AG86 = _j86.load(open(_AG86_PATH))\n",
                                 "_AG86 = _j86.load(open(_AG86_PATH))\n_AG86.update(globals().get('_AG86_EXTRA') or {})   # commit の合成の陽性対照だけ\n")
INJ_BLOCK = (f"{TAG} 枠の 25 本 (cell 11 の PC) を engine 2 に渡す。混ぜた採点は合意の判定 (cell 22) にだけ使い、list は窓だけの採点 = 本線と同じ\n"
             "_inj86 = {str(_m): list(_v.get('pc') or [])[:25] for _m, _v in PC.items()}\n"
             "assert PC and sum(map(len, _inj86.values())) > 0, 'PubChem の枠が空 (cell 11 が engine 2 の前に走っていない)'\n"
             f"json.dump(_inj86, open({INJ_PATH_NB!r}, 'w'))\n")
CWD_OLD = "capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR)"
CWD_NEW = f"capture_output=True, text=True, timeout=4 * 3600, cwd=ENG_DIR, env=dict(os.environ, P085_INJ={INJ_PATH_NB!r}))"
ENGLOG_OLD = "    print('engine lists', len(ENG), f'{time.time()-_t0:.0f}s')\n"
ENGLOG_NEW = ENGLOG_OLD + (f"    if not IS_RERUN:   {TAG} 環境のずれの計器 (可視 12 の合意の順位を手元と比べる)\n"
                           f"        print('[p086] AGREE_DIGEST', json.dumps(json.load(open({AG_PATH_NB!r})), sort_keys=True), flush=True)\n")
C23_REPL = [
    ("    _n_old = _n_new = _n_rel = 0\n", "    _n_old = _n_new = _n_rel = _n_ag86 = 0\n"),
    ("        _n_old += int(_old); _n_rel += int(_rel > 150.0); _n_new += int(_old or _rel > 150.0)   # [PROP-070 置換] 250 → 150\n",
     "        _n_old += int(_old); _n_rel += int(_rel > 150.0); _n_new += int(_old or _rel > 150.0)   # [PROP-070 置換] 250 → 150\n"
     "        _n_ag86 += int(not (_old or _rel > 150.0) and bool(_ag86_peek(_m, _p)))   # [PROP-086] 合意で新しく昇格 (記録)\n"),
    ("rel_gt_150=_n_rel, merge=dict(stats))", "rel_gt_150=_n_rel, agree86_new=_n_ag86, merge=dict(stats))"),
]
C24_COMMIT_REPL = [
    ("            _mids = ['syn_rel200', 'syn_rel120', 'syn_rel300']\n", "            _mids = ['syn_rel200', 'syn_rel120', 'syn_rel300', 'syn_rel120ag']   # [PROP-086] 合意の陽性\n"),
    ("enumerate(zip(_mids, (200.0, 120.0, 300.0)))}", "enumerate(zip(_mids, (200.0, 120.0, 300.0, 120.0)))}"),
    ("n_err=0, MAN={'families': None}, dev='cpu', torch=None)",
     "n_err=0, MAN={'families': None}, dev='cpu', torch=None,\n"
     "                       _AG86_EXTRA={'syn_rel120ag': dict(inj=['c1ccccc1O', 'c1ccccc1N'], rank={'c1ccccc1O': 1})})"),
    ("and _top['syn_rel120'] != 'c1ccccc1O'\n                    and _ns['stats']['promoted'] == 2):",
     "and _top['syn_rel120'] != 'c1ccccc1O'\n                    and _top['syn_rel120ag'] == 'c1ccccc1O' and _ns['stats']['promoted'] == 3):"),
    ("(rel 200・300 は昇格、120 は merge のはず)", "(rel 200・300・120+合意 は昇格、120 は merge のはず)"),
]
XFCOV86_NB = (f"{TAG} XF の対象 (c19 の上位 10 本) のうち GL2 (2 回目の GL) の点が付いた割合 — 記録だけ (PROP-084 §8 派生 #1、採点の経路は変えない)\n"
               "P86X = dict(mode='hidden' if IS_RERUN else 'commit', n_mol_gl=int(P62['n_mol_gl']), n_cand=int(P62['n_cand']), n_scored=int(P62['n_scored']),\n"
               "            rate=round(P62['n_scored'] / max(1, P62['n_cand']), 4))\n"
               "json.dump(P86X, open('p086_xf_gl2.json', 'w'), indent=1)\n"
               "print('[p086] XF_GL2_COVERAGE', json.dumps(P86X), flush=True)\n")
HEALTH86_NB = (f"{TAG} engine 2 の合意 (昇格の追加の引き金) の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので帯で見る\n"
               "_bad86 = []\n"
               "_pc86 = [_m for _m in te.molecule_id.unique() if (PC.get(_m) or {}).get('pc')]\n"
               "_elig86 = sum(1 for _m in _pc86 if BASE.get(_m, ([], [], 0.0))[2] < LIB_TAU)\n"
               "P86 = dict(mode='hidden' if IS_RERUN else 'commit', stats=dict(_AG86_STATS), eligible=_elig86, promoted=int(stats['promoted']),\n"
               "           agree_table=len(_AG86), with_pc=len(_pc86))\n"
               "P86['table_cover'] = sum(1 for _m in _pc86 if str(_m) in _AG86) / max(1, len(_pc86))\n"
               "if P86['table_cover'] < 0.95:\n"
               "    _bad86.append(f\"合意の表に枠のある分子が無い (被覆 {P86['table_cover']:.3f} < 0.95)\")\n"
               "if IS_RERUN:\n"
               "    P86['found_rate'] = _AG86_STATS['found'] / max(1, _AG86_STATS['lookup'])\n"
               "    P86['new_promoted_rate'] = _AG86_STATS['agree'] / max(1, _elig86)\n"
               "    if _AG86_STATS['lookup'] == 0:\n"
               "        _bad86.append('合意を引いた分子が 0 (配線)')\n"
               "    if P86['found_rate'] < 0.95:\n"
               "        _bad86.append(f\"合意の表に分子が無い率が高い (found {P86['found_rate']:.3f} < 0.95)\")\n"
               "    if not (0.005 <= P86['new_promoted_rate'] <= 0.30):\n"
               "        _bad86.append(f\"合意で新しく昇格した率が帯 [0.005, 0.30] の外 ({P86['new_promoted_rate']:.4f})\")\n"
               "json.dump(P86, open('p086_health.json', 'w'), indent=1, default=str)\n"
               "print('[p086] HEALTH', json.dumps(P86, default=str), flush=True)\n"
               "print('[p086] HEALTH_FAIL' if _bad86 else '[p086] HEALTH_OK', _bad86, flush=True)\n"
               "if _bad86 and os.path.exists('submission.csv'):\n"
               "    os.remove('submission.csv')\n"
               "assert not _bad86, _bad86\n")


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def rep(s, pairs, what):
    for old, new in pairs:
        assert s.count(old) == 1, (what, old[:70], s.count(old))
        s = s.replace(old, new)
    return s


def engine_strings(base):
    """(元の engine, 元の runner, 新しい engine, 新しい runner)"""
    if base == 'p084':
        import importlib
        if P6E.P84_SCRIPTS not in sys.path:
            sys.path.insert(0, P6E.P84_SCRIPTS)
        Q = importlib.import_module('p084_parts')
        E0 = Q.engine_sources()
        E2.sources = lambda: dict(E0)          # P5.sources() が読む元 (再帰しないよう 1 回作った値)
    else:
        E0 = E2.sources()
    new_src = P5.sources(4)
    return E0['casmi_engine.py'], E0['eng_runner.py'], new_src['casmi_engine.py'], P6E.RUNNER86.replace('__WORKERS__', 'os.cpu_count()')


def build_cells(srcs, kinds, base='p071'):
    """セルの文字列の列 → (新しい列 (文字列, kind), 変えたセルの情報)。p086_s1_smoke.py も使う"""
    def one(head, kind='code'):
        i = [k for k, s in enumerate(srcs) if kinds[k] == kind and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    ie = one('# Our engine (two-ranker + BIO + AFIX) in a subprocess')
    ime = one('## 3. Engine 2', 'markdown')
    ipm, ipc = one('## 4. PubChem-only channel', 'markdown'), one('V17_PATCH = ')
    i22, i23, i24 = one('# [PROP-033 置換 A+p4'), one('# [PROP-033 追加] arm A+p4'), one('# [PROP-070 追加] 昇格の条件 rel > 150 の健全性')
    assert ime < ie < ipm < ipc and ipc == ipm + 1, (ime, ie, ipm, ipc)
    ixh = one('# [PROP-062 追加] 式をまたぐ GLACIER の健全性')
    # ② cell 8
    old_eng, old_run, new_eng, new_run = engine_strings(base)
    s8 = srcs[ie]
    assert s8.count(repr(old_eng)) == 1 and s8.count(repr(old_run)) == 1, 'cell 8 の engine / runner の文字列が見つからない'
    s8 = s8.replace(repr(old_eng), repr(new_eng)).replace(repr(old_run), repr(new_run))
    s8 = rep(s8, [("ENG = {}\n", INJ_BLOCK + "ENG = {}\n"), (CWD_OLD, CWD_NEW), (ENGLOG_OLD, ENGLOG_NEW)], 'cell 8')
    # ③ cell 22
    hdr, rest = srcs[i22].split('\n', 1)
    s22 = hdr + '\n' + f"_AG86_PATH = {AG_PATH_NB!r}   {TAG}\n" + AG_DEFS_NB + rep(rest, [(P6R.COND_OLD, P6R.COND_NEW['P+'])], 'cell 22')
    s23 = rep(srcs[i23], C23_REPL, 'cell 23')
    s24 = rep(rep(srcs[i24], P6R.C24_REPL, 'cell 24 hidden'), C24_COMMIT_REPL, 'cell 24 commit')
    for nm, s in (('c8', s8), ('c22', s22), ('c23', s23), ('c24', s24), ('h86', HEALTH86_NB), ('x86', XFCOV86_NB)):
        compile(s, nm, 'exec')
    rest_ = [i for i in range(len(srcs)) if i not in (ipm, ipc)]
    k = rest_.index(ime)
    order = rest_[:k] + [ipm, ipc] + rest_[k:]
    assert sorted(order) == list(range(len(srcs)))
    out = []
    for i in order:
        s = {ie: s8, i22: s22, i23: s23, i24: s24}.get(i, srcs[i])
        out.append((s, kinds[i], i))
        if i == i24:
            out.append((HEALTH86_NB, 'code', None))
        if i == ixh and base == 'p084':
            out.append((XFCOV86_NB, 'code', None))
    info = dict(engine=dict(old=sha(old_eng), new=sha(new_eng)), runner=dict(old=sha(old_run), new=sha(new_run)),
                changed={f'cell{i}': sha(s) for i, s in ((ie, s8), (i22, s22), (i23, s23), (i24, s24))},
                added=dict(health86=sha(HEALTH86_NB), **(dict(xf_gl2=sha(XFCOV86_NB)) if base == 'p084' else {})),
                order=order)
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--base', choices=['p071', 'p084'], default='p071')
    a = ap.parse_args()
    bdir = BASE_DIR if a.base == 'p071' else os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p084-src')
    assert os.path.abspath(a.out) != os.path.abspath(bdir), '土台の dir に書かない'
    nb = json.load(open(os.path.join(bdir, f'casmi26-{a.base}.ipynb')))
    md = json.load(open(os.path.join(bdir, 'kernel-metadata.json')))
    bb = json.load(open(os.path.join(bdir, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    n0 = {'p071': 38, 'p084': 40}[a.base]
    assert len(cells) == n0
    hs = list(bb['added'].values()) + [v for k, v in bb['changed'].items()]
    assert all(h in map(sha, srcs) for h in hs), f'土台が push した {a.base}-src と違う'
    out, info = build_cells(srcs, [c['cell_type'] for c in cells], a.base)
    new_cells = []
    for s, kind, i in out:
        if i is not None and s == srcs[i]:
            new_cells.append(cells[i])
        else:
            new_cells.append(code_cell(s))
    unchanged = [sha(s) for s, k, i in out if i is not None and s == srcs[i]]
    assert len(unchanged) == n0 - 4, len(unchanged)
    nb['cells'] = new_cells
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p086.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info.update(arm=f'本線 {a.base} + P+ (engine 2 の合意を昇格の追加の引き金に)', slug=a.slug, base=f'casmi26-{a.base}-src',
                n_cells_base=len(cells), n_cells_out=len(new_cells), dataset_sources=md['dataset_sources'], docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
