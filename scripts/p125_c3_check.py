"""PROP-125 rules_add7 C3: push する NB (b・d) と smoke で回した NB (b 2a1f4486・d 1d3506d5) の行の差が、許した行だけに収まるかを確かめる。
S2・S2′・S4 などの smoke の結果を final の NB に移すのは「NB の差が B1・R12・線・r3 の行だけ」の前提による (実装レビュー 4 巡の C3)。
許す差 (セルは C のセル 48 と健全性のセル 51 だけ、他のセルとセルの数は同じ):
  - 消える行: 旧の cov=dict(...) の 4 行、`P125_LINES = None` の 1 行 (線を焼いたとき)
  - 足す行: `# <cov125>` 〜 `# </cov125>` の塊 (make_nb の CELL_C と同じ)、`cov=_cov_count125(...)` の 1 行、
            R12 の 2 行・r3 の 1 行 (make_nb の CELL_H と同じ)、`P125_LINES = <make_nb.json の lines>` の 1 行 (線を焼いたとき)
  - [rules_add8] 健全性のセルで入れ替える 3 行: 消す = 旧の `_LK125 = (3 key)` の 1 行と pc_window_miss の固定値 0.001 の 2 行 (OLD_ADD8)、
            足す = make_nb の CELL_H の `[rules_add8 R11]` の 1 行と `[rules_add8 pc]` の 2 行 (if とその次の行)
  - [rules_add9 R7] 健全性のセルの R11 の注の 1 行の入れ替え: 消す = 旧の「焼いた線は 3 つとも要る」の行 (OLD_R11)、足す = CELL_H の `[rules_add9 R7]` の行
  差は上の集合と完全に一致すること (足りない・余る行があれば落ちる)
  [rules_add9 R4] 許す行の集合 (線の値に依る `P125_LINES =` の 2 行を除く) は make_nb の CELL_C・CELL_H から作るので自分自身を参照する。
            集合の sha256 を ALLOWED_SHA に pin し、違えば落ちる (`<cov125>` の塊の中を後で書き換えた・行を足した NB を通さない)
smoke の NB の写し: data/processed/p125/nb_ref/smoke_{b_2a1f4486,d_1d3506d5}.ipynb (smoke 3 巡目の前に kaggle_push から複製、sha を下で照合)
usage: python3 scripts/p125_c3_check.py   (make_nb.json の kernels の out を調べ、exit 0 = 収まる。make_nb.json の diff_vs_smoke と同じ計算)
"""
import difflib, hashlib, json, os, sys
from collections import Counter
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
REF_DIR = (WT / 'data').resolve() / 'processed/p125/nb_ref'
REFS = {'b': ('smoke_b_2a1f4486.ipynb', '2a1f44868435e61f773f127d43c55ef5f682d7e4b44f2d29e73e3817e2c37160'),
        'd': ('smoke_d_1d3506d5.ipynb', '1d3506d5594580a7549b466c5ecd98dea0ce8a7c623d68ed27d598e44d547ee1')}
CELL_IDX = {'c': 48, 'health': 51}
OLD_COV = ["            cov=dict(gl_app_rows=int(P125_F.molecule_id.isin(P125_APP['gl']).sum()),",
           "                     gl_app_rows_with_pt=int((P125_F.molecule_id.isin(P125_APP['gl']) & P125_F.gl.notna()).sum()),",
           "                     ice_app_rows=int(P125_F.molecule_id.isin(P125_APP['ice']).sum()),",
           "                     ice_app_rows_with_pt=int((P125_F.molecule_id.isin(P125_APP['ice']) & P125_F.ice.notna()).sum())),"]
NEW_COV = '            cov=_cov_count125(P125_F, P125_APP, P125_FB125),'
OLD_ADD8 = ["_LK125 = ('cov_miss_gl', 'cov_miss_ice', 'flat_frac')",
            'if _pcfr125 > 0.001:   # [rules_add4 m5] 6 lane の実測は 0',
            '    _bad125.append(f"PC の smiles が窓に無い割合 {_pcfr125:.4f} > 0.001 ({P125[\'pc_window_miss\']} / {P125[\'pc_rows_total\']})")']
OLD_R11 = 'if P125_LINES is not None and any(P125_LINES.get(k) is None for k in _LK125):   # [rules_add5 R11] 焼いた線は 3 つとも要る'
# [rules_add9 R4] 許す行の集合 (lines=None の add・rem) の sha256。make_nb の CELL_C の <cov125> 塊・cov= の行・CELL_H の R12・r3・add8・R7 の行と
# 消す行 (OLD_COV・OLD_ADD8・OLD_R11) をこの順に json にしたもの。変えるときは rules_add に記録してから pin を更新する
ALLOWED_SHA = '845961d84f81039f3f3b209d4b44290f1799b8d1c67546a25b930f8db9af2588'
LINES_TAIL = '   # 分布型の線 (experiments/evidence/p125-smoke/lines.json、由来は p125-smoke)。None は記録だけ'


def _expected(lines):
    sys.path.insert(0, str(WT / 'scripts'))
    import p125_make_nb as M
    cc = M.CELL_C.split('\n')
    i0 = next(i for i, l in enumerate(cc) if l.startswith('# <cov125>'))
    i1 = next(i for i, l in enumerate(cc) if l.startswith('# </cov125>'))
    hh = M.CELL_H.split('\n')
    j = next(i for i, l in enumerate(hh) if '[rules_add6 R12]' in l)
    r3 = [l for l in hh if '[rules_add7 r3]' in l]
    assert len(r3) == 1 and sum('[rules_add6 R12]' in l for l in hh) == 1
    lk8 = [l for l in hh if '[rules_add8 R11]' in l]
    jp = [i for i, l in enumerate(hh) if '[rules_add8 pc]' in l]
    assert len(lk8) == 1 and len(jp) == 1 and hh[jp[0] + 1].lstrip().startswith('_bad125.append('), (lk8, jp)
    r7 = [l for l in hh if '[rules_add9 R7]' in l]
    assert len(r7) == 1 and OLD_R11 not in hh, (r7, '[rules_add9 R7]')
    add = {'c': cc[i0:i1 + 1] + [NEW_COV], 'health': hh[j:j + 2] + r3 + lk8 + hh[jp[0]:jp[0] + 2] + r7}
    rem = {'c': list(OLD_COV), 'health': list(OLD_ADD8) + [OLD_R11]}
    if lines is not None:
        add['health'].append(f'P125_LINES = {lines!r}' + LINES_TAIL)
        rem['health'].append('P125_LINES = None' + LINES_TAIL)
    return add, rem


def allowed_sha():
    """[rules_add9 R4] 許す行の集合 (線の値に依らない部分) の sha256"""
    add, rem = _expected(None)
    return hashlib.sha256(json.dumps(dict(add=add, rem=rem), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def diff_vs_smoke(kk, out_path, lines):
    ref_name, ref_sha = REFS[kk]
    rb = (REF_DIR / ref_name).read_bytes()
    assert hashlib.sha256(rb).hexdigest() == ref_sha, ('smoke の NB の写しの sha が違う', kk)
    R = [''.join(c['source']) for c in json.loads(rb)['cells']]
    O = [''.join(c['source']) for c in json.loads(Path(out_path).read_text())['cells']]
    rep = dict(kernel=kk, ref_sha=ref_sha[:12], out_sha=hashlib.sha256(Path(out_path).read_bytes()).hexdigest()[:12], n_cells=(len(R), len(O)))
    if len(R) != len(O):
        return dict(rep, ok=False, why='セルの数が違う')
    changed = [i for i, (a, b) in enumerate(zip(R, O)) if a != b]
    add_exp, rem_exp = _expected(lines)
    rep['changed_cells'] = changed
    probs = []
    rep['allowed_sha'] = allowed_sha()[:12]
    if rep['allowed_sha'] != ALLOWED_SHA[:12] or allowed_sha() != ALLOWED_SHA:   # [rules_add9 R4]
        probs.append(f"許す行の集合の sha256 が pin と違う ({rep['allowed_sha']} != {ALLOWED_SHA[:12]}): make_nb の CELL_C・CELL_H の許す行が変わった")
    allowed = {CELL_IDX[k]: k for k in CELL_IDX}
    for i in changed:
        if i not in allowed:
            probs.append(f'許さないセル {i} が変わった'); continue
        k = allowed[i]
        a, b = R[i].split('\n'), O[i].split('\n')
        added, removed = [], []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            if tag in ('replace', 'delete'):
                removed += a[i1:i2]
            if tag in ('replace', 'insert'):
                added += b[j1:j2]
        rep[f'cell{i}'] = dict(added=len(added), removed=len(removed))
        if Counter(added) != Counter(add_exp[k]):
            probs.append(f'cell {i} の足した行が許した行と違う (余り {list((Counter(added) - Counter(add_exp[k])).elements())[:3]}, '
                         f'足りない {list((Counter(add_exp[k]) - Counter(added)).elements())[:3]})')
        if Counter(removed) != Counter(rem_exp[k]):
            probs.append(f'cell {i} の消した行が許した行と違う (余り {list((Counter(removed) - Counter(rem_exp[k])).elements())[:3]}, '
                         f'足りない {list((Counter(rem_exp[k]) - Counter(removed)).elements())[:3]})')
    for k, i in CELL_IDX.items():
        if i not in changed and (add_exp[k] or rem_exp[k]):
            probs.append(f'cell {i} に入るはずの差が無い')
    return dict(rep, ok=not probs, problems=probs)


def main():
    mk = json.load(open(WT / 'experiments/evidence/p125-smoke/make_nb.json'))
    res = {k: diff_vs_smoke(k, mk['kernels'][k]['out'], mk['lines']) for k in ('b', 'd')}
    print('[p125 c3]', json.dumps(res, ensure_ascii=False))
    ok = all(v['ok'] for v in res.values()) and all(mk.get('diff_vs_smoke', {}).get(k, {}).get('ok') for k in ('b', 'd'))
    print('[p125 c3]', 'ok' if ok else 'NG (make_nb.json の diff_vs_smoke も要 ok)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
