"""PROP-097: 攻めの本線 (既定 casmi26-p086-src、PROP-093 が採用なら --base p093) に N1 challenger を入れた提出 NB を作る (push はしない)。

変えるもの (他のセルは無改変で sha256 を assert。土台は cell 10 以外が同じ p086 / p093 のどちらでも同じ置換が当たる):
  ① cell 19 (CLAW FIX) の `def gl_of(m):` の前: 公開 ahmedberatozer/casmi26-v22-n1-challenger v1 の cell 21 の N1A_MCE の塊を逐語で
     (sha256 で照合、N1_COMPLEMENT=False = challenger)。塊が GL_SCORES に足した N1 の点は後ろで外して N1_RAW97 に移し、
     /kaggle/working/n1_work/n1_gl_raw.json に書く (再生はこのファイルを差し替えて同じ経路を通る)
  ② cell 19 の `def gl_rerank` の後・c15 のループの前: 範囲 N1_SCOPE97 ('ice' = N1-ice だけ = 案 B、'all' = 案 A) で N1 の点を選んで
     GL_SCORES に足す。_n1_first (cell 29 と正の対照が通る唯一の判定) と _n1_note (合わせの行の数え上げ) を定義
  ③ cell 19 の c15 (PubChem 枠の並べ替え): ICE だけの順を残して _n1_note('c15', …) で数える (順は変えない)
  ④ cell 29 (最終): N1 の分子だけ [ICE, proxy GL] (`_n1_first`)。_n1_note('c29', …) で数える
  ⑤ cell 32 (fraggap の健全性) の後に新しい健全性セル: hidden の数の記録と assert、commit の正の対照 (合成 N1 に元の分子の ICE を写す)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p097_make_nb.py --out data/processed/kaggle_push/casmi26-p097-src \
         --slug casmi26-p097-src [--base p086|p093] [--scope ice|all]
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402

AHMED_NB = os.path.join(MAIN, 'external/pub_weekly/ahmedberatozer__casmi26-v22-n1-challenger/v1.ipynb')
BLOCK_SHA256 = 'e47ae87e78bee9df8b0f49d6dd47f6e8bd6a2381779c25805ce2de41a9592dd5'
TAG = '# [PROP-097 追加]'
RAW_PATH = '/kaggle/working/n1_work/n1_gl_raw.json'
BEGIN, END = '# [PROP-097 N1 塊 開始]', '# [PROP-097 N1 塊 終了]'

PRE = (f"{BEGIN} 公開 ahmedberatozer/casmi26-v22-n1-challenger v1 の N1A_MCE (Seyit Kaan Gunes の bench → flexonafft v47 の challenger、\n"
       "# Apache 2.0) を逐語で。実の [M+H]+ が無い分子の [M+NH4]+ / [M-H2O+H]+ を [M+H]+ に付け替えて GLACIER に渡す。下の 1 行だけ PROP-097 の追加\n"
       "import math\n")
POST = (f"{TAG} 塊が GL_SCORES に足した N1 の点を外して N1_RAW97 に移す。範囲 (N1_SCOPE97) を選んで足し直すのは gl_rerank の後\n"
        "# (再生は n1_gl_raw.json を差し替えて同じ経路を通る)\n"
        "N1_RAW97 = {str(_m): GL_SCORES.pop(_m) for _m in list(N1_GL_MIDS) if _m in GL_SCORES}\n"
        "os.makedirs(N1_WORK, exist_ok=True)\n"
        f"json.dump(dict(raw=N1_RAW97, mids=sorted(map(str, N1_MIDS)), health=N1_HEALTH, stats=N1_STATS, x_gl=dict(N1X_GL)), open({RAW_PATH!r}, 'w'))\n"
        f"print('[p097] N1 raw', len(N1_RAW97), 'of', len(N1_MIDS), '| synthetic', len(N1X_GL), '|', N1_HEALTH, flush=True)\n"
        f"{END}\n")
MERGE = (f"{TAG} N1 の proxy GL を範囲で選んで GL_SCORES に足す (c15 の枠の並べ替えと cell 29 の最終に効く)。'ice' = ICE の有限の点がある N1 だけ\n"
         "N1_SCOPE97 = '__SCOPE__'\n"
         f"_N1_RAW_PATH97 = {RAW_PATH!r}\n"
         "_n1d97 = json.load(open(_N1_RAW_PATH97)) if os.path.exists(_N1_RAW_PATH97) else dict(raw={}, mids=[], health='N1 NO FILE', stats={}, x_gl={})\n"
         "def _n1_fin97(d):\n"
         "    n = 0\n"
         "    for v in (d.values() if isinstance(d, dict) else ()):\n"
         "        try:\n"
         "            n += v is not None and math.isfinite(float(v))\n"
         "        except (TypeError, ValueError):\n"
         "            pass\n"
         "    return n\n"
         "N1_ALL97 = {str(_k): _v for _k, _v in _n1d97['raw'].items()}\n"
         "N1_ICE97 = {_m for _m in N1_ALL97 if _n1_fin97(ICE_SCORES.get(_m) if isinstance(ICE_SCORES, dict) else None) > 0}\n"
         "assert N1_SCOPE97 in ('ice', 'all'), N1_SCOPE97\n"
         "N1_GL_MIDS = set(N1_ALL97) if N1_SCOPE97 == 'all' else set(N1_ICE97)\n"
         "GL_SCORES = dict(GL_SCORES)\n"
         "GL_SCORES.update({_m: N1_ALL97[_m] for _m in N1_GL_MIDS})\n"
         "N1_97 = dict(scope=N1_SCOPE97, n1_block=len(_n1d97['mids']), scored=len(N1_ALL97), n1_ice=len(N1_ICE97), kept=len(N1_GL_MIDS),\n"
         "             block_health=_n1d97['health'], c15_joint=0, c15_changed=0, c29_joint=0, c29_changed=0, ctl_joint=0, ctl_changed=0)\n"
         "def _n1_first(mid, mids=None):\n"
         "    return str(mid) in (N1_GL_MIDS if mids is None else mids)\n"
         "def _n1_note(stage, mid, o_ice, o_new, ice, gl, smis, forms):\n"
         "    # 合わせの行 = 有限の ICE と有限の proxy GL を両方 2 本以上持つ同式群がある分子。changed = ICE だけの順と上位 25 本が違う\n"
         "    grp = {}\n"
         "    for _i, _f in enumerate(forms):\n"
         "        grp.setdefault(_f, []).append(_i)\n"
         "    def _ok(d, s):\n"
         "        v = (d or {}).get(s)\n"
         "        try:\n"
         "            return v is not None and math.isfinite(float(v))\n"
         "        except (TypeError, ValueError):\n"
         "            return False\n"
         "    j = any(len(ix) >= 2 and sum(_ok(ice, smis[i]) for i in ix) >= 2 and sum(_ok(gl, smis[i]) for i in ix) >= 2 for ix in grp.values())\n"
         "    N1_97[stage + '_joint'] += int(j)\n"
         "    N1_97[stage + '_changed'] += int(list(o_ice)[:25] != list(o_new)[:25])\n"
         "print('[p097] N1 merge', json.dumps(N1_97), flush=True)\n")
C15_OLD = "            o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')\n"
C15_NEW = ("            _o_ice97 = o\n"
           + C15_OLD +
           "            if _n1_first(m):   # [PROP-097] 数えるだけ (順は変えない)\n"
           "                _n1_note('c15', m, _o_ice97, o, ice, gl, p['pc'], p['pc_form'])\n")
C29_OLD = ("                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [(ice if CELL19_ICE else {}), _g], "
           "[ICE_LAM, GL_LAM], top_n=len(fsm))\n")
C29_NEW = ("                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [(ice if (CELL19_ICE or _n1_first(mid)) else {}), _g], "
           "[ICE_LAM, GL_LAM], top_n=len(fsm))   # [PROP-097] N1 の分子だけ ICE と proxy GL を合わせる\n"
           "                        if _n1_first(mid):\n"
           "                            _n1_note('c29', mid, ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], ice, lam=ICE_LAM, top_n=len(fsm)), o, ice, _g, fsm,\n"
           "                                     [_form2(x) for x in fsm])\n")
HEALTH = (f"{TAG} N1 challenger の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので数で見る\n"
          "_bad97 = []\n"
          "_ad97 = te.groupby(te.molecule_id.astype(str)).adduct.agg(lambda x: set(map(str, x)))\n"
          "_n1te97 = [_m for _m, _a in _ad97.items() if '[M+H]+' not in _a and ('[M+NH4]+' in _a or '[M-H2O+H]+' in _a)]\n"
          "N1_97.update(mode='hidden' if IS_RERUN else 'commit', n1_te=len(_n1te97),\n"
          "             n1_ice_te=sum(_n1_fin97(ICE_SCORES.get(_m) if isinstance(ICE_SCORES, dict) else None) > 0 for _m in _n1te97),\n"
          "             kept_type=sorted({type(_m).__name__ for _m in N1_GL_MIDS}))\n"
          "if N1_GL_MIDS and N1_97['kept_type'] != ['str']:\n"
          "    _bad97.append(f\"N1_GL_MIDS の鍵の型が str でない {N1_97['kept_type']}\")\n"
          "if IS_RERUN:\n"
          "    if N1_97['n1_te'] >= 5 and N1_97['scored'] == 0:\n"
          "        _bad97.append(f\"N1 の分子が {N1_97['n1_te']} あるのに proxy GL の点が付いた分子が 0 ({N1_97['block_health']})\")\n"
          "    N1_97['kept_ice'] = len(N1_GL_MIDS & N1_ICE97)\n"
          "    if N1_97['kept_ice'] >= 1 and N1_97['c15_joint'] + N1_97['c29_joint'] == 0:\n"
          "        _bad97.append(f\"範囲の N1-ice が {N1_97['kept_ice']} あるのに ICE と proxy GL の合わせの行が 0 (配線)\")\n"
          "else:\n"
          "    # 正の対照: 合成 N1 (n1x:<mid>) に元の分子の ICE の dict (有限) を写し、cell 29 と同じ _n1_first・rerank_multi で並べる\n"
          "    _xg97 = _n1d97.get('x_gl') or {}\n"
          "    _xm97 = set(_xg97)\n"
          "    for _xm, _g in _xg97.items():\n"
          "        _ice = ICE_SCORES.get(_xm.split(':', 1)[1]) if isinstance(ICE_SCORES, dict) else None\n"
          "        _c = [s for s in _g if _g[s] is not None and (_ice or {}).get(s) is not None]\n"
          "        if len(_c) < 2:\n"
          "            continue\n"
          "        _sc = [float(len(_c) - i) for i in range(len(_c))]\n"
          "        _fm = [_form2(s) for s in _c]\n"
          "        _oi = ice_fuse.rerank(_c, _c, _sc, _fm, _ice, lam=ICE_LAM, top_n=len(_c))\n"
          "        _on = gl_fuse.rerank_multi(_c, _c, _sc, _fm, [(_ice if (CELL19_ICE or _n1_first(_xm, _xm97)) else {}), _g], [ICE_LAM, GL_LAM], top_n=len(_c))\n"
          "        _oj = gl_fuse.rerank_multi(_c, _c, _sc, _fm, [_ice, _g], [ICE_LAM, GL_LAM], top_n=len(_c))   # 期待: ICE と proxy GL の両方\n"
          "        _og = gl_fuse.rerank_multi(_c, _c, _sc, _fm, [{}, _g], [ICE_LAM, GL_LAM], top_n=len(_c))      # 配線切れの顔: GL だけ\n"
          "        _n1_note('ctl', _xm, _oi, _on, _ice, _g, _c, _fm)\n"
          "        N1_97['ctl_n'] = N1_97.get('ctl_n', 0) + 1\n"
          "        N1_97['ctl_match'] = N1_97.get('ctl_match', 0) + int(list(_on) == list(_oj))\n"
          "        N1_97['ctl_ice_matters'] = N1_97.get('ctl_ice_matters', 0) + int(list(_oj) != list(_og))\n"
          "    if (N1_97['ctl_joint'] < 1 or N1_97['ctl_changed'] < 1 or N1_97.get('ctl_ice_matters', 0) < 1\n"
          "            or N1_97.get('ctl_match', 0) != N1_97.get('ctl_n', -1)):\n"
          "        _bad97.append(f\"正の対照: 合成 N1 で合わせの行 {N1_97['ctl_joint']}・ICE だけと違う {N1_97['ctl_changed']}・ICE が順を変える \"\n"
          "                      f\"{N1_97.get('ctl_ice_matters')}・cell 29 の経路が [ICE, proxy GL] と一致 {N1_97.get('ctl_match')}/{N1_97.get('ctl_n')}\")\n"
          "json.dump(N1_97, open('p097_health.json', 'w'), indent=1, default=str)\n"
          "print('[p097] HEALTH', json.dumps(N1_97, default=str), flush=True)\n"
          "print('[p097] HEALTH_FAIL' if _bad97 else '[p097] HEALTH_OK', _bad97, flush=True)\n"
          "if _bad97 and os.path.exists('submission.csv'):\n"
          "    os.remove('submission.csv')\n"
          "assert not _bad97, _bad97\n")


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def ahmed_block():
    nb = json.load(open(AHMED_NB))
    s = src(nb['cells'][21])
    a, b = s.index('# ---- N1A_MCE'), s.index('# ---- /N1A_MCE')
    blk = s[a:b]
    assert "N1_COMPLEMENT = False\n" in blk and 'GL_SCORES.update(_n1_real)' in blk
    return blk


def build_cells(srcs, kinds, scope):
    def one(head):
        i = [k for k, s in enumerate(srcs) if kinds[k] == 'code' and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    i19, i29, i32 = one('# --- CLAW FIX'), one('# [PROP-042 置換: cell 19'), one('# [PROP-060 追加] fraggap の健全性')
    blk = ahmed_block()
    assert sha(blk) == BLOCK_SHA256, ('公開の N1 の塊が保存版と違う', sha(blk))
    s19 = srcs[i19]
    for k in ('def gl_of(m):', 'for m in list(BASE):', C15_OLD):
        assert s19.count(k) == 1, k
    s19 = s19.replace('def gl_of(m):', PRE + blk + POST + 'def gl_of(m):')
    s19 = s19.replace('for m in list(BASE):', MERGE.replace('__SCOPE__', scope) + 'for m in list(BASE):')
    s19 = s19.replace(C15_OLD, C15_NEW)
    assert srcs[i29].count(C29_OLD) == 1
    s29 = srcs[i29].replace(C29_OLD, C29_NEW)
    for nm, s in (('c19', s19), ('c29', s29), ('h97', HEALTH)):
        compile(s, nm, 'exec')
    out = []
    for i in range(len(srcs)):
        out.append(({i19: s19, i29: s29}.get(i, srcs[i]), kinds[i], i))
        if i == i32:
            out.append((HEALTH, 'code', None))
    info = dict(scope=scope, block_sha256=sha(blk), changed={f'cell{i19}': sha(s19), f'cell{i29}': sha(s29)}, added=dict(health97=sha(HEALTH)),
                pos=dict(c19=i19, c29=i29, health_after=i32))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    ap.add_argument('--base', choices=['p086', 'p093'], default='p086')
    ap.add_argument('--scope', choices=['ice', 'all'], default='ice')
    ap.add_argument('--print-block-sha', action='store_true')
    a = ap.parse_args()
    if a.print_block_sha:
        print(sha(ahmed_block())); return
    bdir = os.path.join(MAIN, f'processed/kaggle_push/casmi26-{a.base}-src')
    assert os.path.abspath(a.out) != os.path.abspath(bdir), '土台の dir に書かない'
    nb = json.load(open(os.path.join(bdir, f'casmi26-{a.base}.ipynb')))
    md = json.load(open(os.path.join(bdir, 'kernel-metadata.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert len(cells) == 42, len(cells)
    out, info = build_cells(srcs, [c['cell_type'] for c in cells], a.scope)
    new_cells = [cells[i] if (i is not None and s == srcs[i]) else code_cell(s) for s, k, i in out]
    unchanged = [1 for s, k, i in out if i is not None and s == srcs[i]]
    assert len(unchanged) == 40 and len(new_cells) == 43, (len(unchanged), len(new_cells))
    nb['cells'] = new_cells
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p097.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info.update(arm=f'本線 {a.base} + N1 challenger (範囲 {a.scope})', slug=a.slug, base=f'casmi26-{a.base}-src',
                base_cells_sha={str(i): sha(s) for i, s in enumerate(srcs)}, n_cells_out=len(new_cells),
                dataset_sources=md['dataset_sources'], docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != 'base_cells_sha'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
