"""PROP-032: A (PROP-029 の b421 複製、提出版) に移植 arm を 1 つ足した NB を作る。

土台は scripts/p029_make_nb.py --mode submit --rdkit-main 2025.03.6 の出力 (= 提出した kernel casmi26-p029-b421s v1 と同じセル)。
土台のセルは sha256 で無改変を assert する。例外は arm が置き換えるセル (元の b421 の cell 番号で指定) だけで、
置き換えは元のセルへの文字列置換 (一致数を assert) で作る → 差分は nb_build.json と diff で読める。
  b1: PubChem join (B の pc_join.py と、pop 無し・K 50 の PubChem list) を engine 1 に入れる。昇格規則 (cell 17) はそのまま併用
  b2: cell 13 の pool の人気度 μ を 0.15 → 0.25 (B の値)。commit で μ 0.15 の元セルと比べる配線検査
usage: .venv/bin/python scripts/p032_make_nb_a.py --arm b1 --out <dir> --slug <kernel slug>
"""
import argparse, hashlib, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p029_make_nb as p029
from p032_guard import GUARD_CELL

TAG = '# [PROP-032 追加'
HUS = os.path.join(ROOT, 'data/external/pub420/hus420/hus_v1.ipynb')
HUS_SHA = '476ca2547c3b434c4276abc38ce69f1fbf74c1300d2eacdafad82e17ba0ac49c'   # PROP-031 の v1 (versions.json)


def hus_embed():
    raw = open(HUS, 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == HUS_SHA
    ns = {}
    exec(''.join(json.loads(raw)['cells'][0]['source']), ns)
    return ns['EMBED']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


# ---------------------------------------------------------------- b1: join
def b1_pcj_cell(E):
    files = {'probe_core2.py': E['pc/probe_core2.py'], 'pc_runner.py': E['pc/pc_runner.py'], 'pc_join.py': E['pc_join.py']}
    pins = {k: sha(v) for k, v in files.items()}
    return f'''# [PROP-032 追加] arm b1: join 用の PubChem list を別に作る (B = huseyin v1 の PubChem channel そのもの: pop 無し・N1 5000・K 50)
# A の pop つきの list (PC、merge と昇格に使う) はそのまま。ファイルは B の NB の EMBED から (sha256 を固定)
import hashlib as _hl
PJ_DIR = '/kaggle/working/pcj'; os.makedirs(PJ_DIR, exist_ok=True)
PCJ_FILES = {files!r}
PCJ_PINS = {pins!r}
for _n, _s in PCJ_FILES.items():
    assert _hl.sha256(_s.encode()).hexdigest() == PCJ_PINS[_n], _n
    open(os.path.join(PJ_DIR, _n), 'w').write(_s)
PC_JOIN_N, PC_JOIN_MAX_LIB = 50, 0.7          # B の CFG (v12a-v4b-pcjoin50-lib07)
PCJ = {{}}
_t0 = time.time()
_env = dict(os.environ, CASMI_PC_N1='5000', CASMI_PC_K=str(PC_JOIN_N), CASMI_POP_LAM='0')   # A は cell 2 で CASMI_POP_* を立てている → 0 で切る
try:
    rr = subprocess.run([sys.executable, os.path.join(PJ_DIR, 'pc_runner.py'), V3CODE, V3MOD, POOL_DIR, PC_DIR,
                         os.path.join(COMP, 'test.parquet'), os.path.join(PJ_DIR, 'pcj_lists.json'), '4'],
                        capture_output=True, text=True, timeout=4 * 3600, env=_env)
    print(rr.stdout[-1500:]); print(rr.stderr[-1500:])
    PCJ = json.load(open(os.path.join(PJ_DIR, 'pcj_lists.json')))
except Exception as e:
    if not IS_RERUN:
        raise
    print('PCJ CHANNEL FAILED -> join off:', repr(e))
print('[p032] join lists', len(PCJ), f'{{time.time()-_t0:.0f}}s', flush=True)
'''


B1_ENGINE = '''# [PROP-032 追加] arm b1: engine 1 に join を取り付ける (注入が無ければ今と同じ動き — pc_join.install の docstring)
sys.path.append(PJ_DIR)
import pc_join
from casmi import frag as fragmod
pc_join.install(E, V, 'first')
print('[p032] PubChem join installed: N', PC_JOIN_N, 'max lib', PC_JOIN_MAX_LIB, flush=True)
'''

# 元の cell 13 への置換 (old, new, 期待する一致数)
B1_SUBS = [
    ("BASE, n_err = {}, 0\n",
     "BASE, n_err = {}, 0\nn_join, n_join_mol, n_join_err, n_join_top1 = 0, 0, 0, 0   # [PROP-032 b1]\n", 1),
    ("""        try:
            C, X, F, names, info = V.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
""",
     """        try:
            recs, _out = [], {}                                        # [PROP-032 b1] PubChem join (B の cell 7 と同じ規則)
            try:
                _p = PCJ.get(mid) or PCJ.get(str(mid))
                _gate = PC_JOIN_MAX_LIB if IS_RERUN else None          # commit (可視 = library 一致) は gate 無しで全分子に通す
                if PC_JOIN_N > 0 and _p and _p.get('pc') and (_gate is None or pc_join.library_max(E, spectra, target) < _gate):
                    _ix = pc_join.select_injection(_p, PC_JOIN_N)
                    recs = pc_join.build_records([_p['pc'][i] for i in _ix], [_p['pc_keys'][i] for i in _ix], chem, fragmod,
                                                 P.bits, fz=[_p['pc_fz'][i] for i in _ix])
                    recs = [r for r in recs if abs(r['mass'] - target) <= target * 30e-6]
            except Exception as e:
                if not IS_RERUN:
                    raise
                print('PC JOIN FAILED -> no injection', mid, repr(e)); recs = []; n_join_err += 1
            pc_join.set_injection(E, recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as e:
                if not recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(e)); n_join_err += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            _ji = pc_join.injected_info(E)
            n_join += len(_ji); n_join_mol += int(len(_ji) > 0)
            _out = {len(C.pid) - len(_ji) + t: d['pc_smiles'] for t, d in enumerate(_ji)}   # 注入行の SMILES は PubChem の形に戻す
            if (gi + 1) % 50 == 0:                                     # pid < 0 行の SMILES ごとのキャッシュ (B と同じ)
                for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                    if _fm in V.mods and hasattr(V.mods[_fm], _c):
                        getattr(V.mods[_fm], _c).clear()
            lib_max = float(info.get('lib_max', 0.0))
""", 1),
    ("seen.add(k); smis.append(C.smiles[i]);", "seen.add(k); smis.append(_out.get(int(i), C.smiles[i]));", 1),
    ("""                    if len(smis) >= TOPN: break
""",
     """                    if len(smis) >= TOPN: break
                n_join_top1 += int(int(order[0]) in _out)          # [PROP-032 b1] ranker の 1 位が注入行
""", 1),
    ("print('errors', n_err, '| popularity re-ranked lists', n_pp)",
     "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
     "print('[p032] PC join: injected rows', n_join, 'in', n_join_mol, 'molecules, ranker top-1 injected', n_join_top1, 'failures', n_join_err, flush=True)\n"
     "pc_join.set_injection(E, [])\n"
     "assert IS_RERUN or n_err == 0, 'commit で base list の ERROR (join): 提出前に直す'", 1),
]


def b1_identity(orig13, new13):
    return f'''# [PROP-032 追加] arm b1 の identity control (R4、commit だけ): 置き換えた cell 13 を PC_JOIN_N=0 で回した base list が、
# 元の cell 13 の base list と一致する (engine 1 を 12 分子 × 2 回、数分)。hidden では時間を使わない
if not IS_RERUN:
    _SRC13_ORIG = {orig13!r}
    _SRC13_NEW = {new13!r}
    _g0 = dict(globals()); exec(_SRC13_ORIG, _g0)
    _g1 = dict(globals()); _g1['PC_JOIN_N'] = 0; exec(_SRC13_NEW, _g1)
    pc_join.set_injection(E, [])
    _bad = []
    for _m, _v0 in _g0['BASE'].items():
        _v1 = _g1['BASE'][_m]
        if list(_v0[0]) != list(_v1[0]) or list(_v0[1]) != list(_v1[1]) or list(_v0[4]) != list(_v1[4]) or _v0[2] != _v1[2] \\
                or not np.allclose(np.asarray(_v0[3], float), np.asarray(_v1[3], float), rtol=1e-6, atol=1e-9):
            _bad.append(_m)
    _IDC = dict(n=len(_g0['BASE']), mismatch=_bad, join_rows_at_n0=_g1['n_join'])
    json.dump(_IDC, open('p032_b1_identity.json', 'w'), indent=1)
    print('[p032] b1 identity control', _IDC, flush=True)
    assert len(_g0['BASE']) > 0 and not _bad and _g1['n_join'] == 0, _IDC
'''


B1_HEALTH = '''# [PROP-032 追加] arm b1 の健全性 (記録してから assert)。採点の経路は変えない
_F = 0.9
_n_mol = int(te.molecule_id.nunique())
_hidden = _sig != '654e030e4173780e945252b4a5adf70b'
_scene = 'hidden' if _hidden else ('fullsmoke' if IS_RERUN else 'commit')
_pj = lambda m: (PCJ.get(m) or PCJ.get(str(m)) or {})
_den_c = sum(1 for m in BASE if _pj(m).get('pc'))
_den_h = sum(1 for m in BASE if _pj(m).get('pc') and BASE[m][2] < PC_JOIN_MAX_LIB)
_HB = dict(scene=_scene, n_mol=_n_mol, pcj_lists=len(PCJ), join_rows=int(n_join), join_mol=int(n_join_mol), join_err=int(n_join_err),
           join_top1=int(n_join_top1), den_commit=_den_c, den_hidden=_den_h, promoted=stats.get('promoted'), merge=stats,
           secs=round(time.time() - T0))
json.dump(_HB, open('p032_b1_health.json', 'w'), indent=1, default=str)
print('[p032] b1 HEALTH', json.dumps(_HB, default=str), flush=True)
_bad = []
if _HB['pcj_lists'] < _F * _n_mol: _bad.append('join 用の PubChem list が分子数に足りない')
if _HB['join_err'] > (1 - _F) * _n_mol: _bad.append('join の失敗が多い')
if _scene == 'commit' and _HB['join_mol'] < _F * max(_den_c, 1): _bad.append('commit (gate 無し) で注入分子が足りない')
if _scene == 'hidden' and _den_h >= 10 and _HB['join_mol'] < 0.5 * _den_h: _bad.append('hidden で注入分子が少ない')
print('[p032] b1 HEALTH_FAIL' if _bad else '[p032] b1 HEALTH_OK', _bad)
assert not _bad, _bad
'''


# ---------------------------------------------------------------- b2: pool の人気度 μ 0.15 → 0.25 (B の値)
B2_SUBS = [("POOLPOP_MU = 0.15\n", "POOLPOP_MU = 0.25   # [PROP-032 b2] B (huseyin) の値: 0.15 → 0.25 で 0.404 → 0.409\n", 1)]


def b2_check(orig13):
    return f'''# [PROP-032 追加] arm b2 の配線検査 (R4、commit だけ): 元の cell 13 (μ 0.15) を同じ engine でもう 1 回回し、
# 置き換え後 (μ 0.25) と比べる。候補の集合は分子ごとに同じ (並べ替えだけ)・人気度の並べ替えがある分子が 3 以上なら順が 1 分子以上違う
if not IS_RERUN:
    assert POOLPOP_MU == 0.25, POOLPOP_MU
    _SRC13_ORIG = {orig13!r}
    _g0 = dict(globals()); exec(_SRC13_ORIG, _g0)
    assert _g0['POOLPOP_MU'] == 0.15
    _same_set = all(set(_g0['BASE'][m][1]) == set(BASE[m][1]) for m in BASE)
    _n_diff = sum(list(_g0['BASE'][m][0]) != list(BASE[m][0]) for m in BASE)
    _B2 = dict(n=len(BASE), same_candidate_sets=_same_set, order_diff=_n_diff, n_pp=int(n_pp), mu=POOLPOP_MU)
    json.dump(_B2, open('p032_b2_check.json', 'w'), indent=1)
    print('[p032] b2 check', _B2, flush=True)
    assert len(BASE) > 0 and _same_set and (n_pp < 3 or _n_diff > 0), _B2
'''


def build_base():
    d = tempfile.mkdtemp(prefix='p032a_base_')
    argv = sys.argv
    sys.argv = ['p029_make_nb.py', '--mode', 'submit', '--out', d, '--rdkit-main', '2025.03.6']
    try:
        p029.main()
    finally:
        sys.argv = argv
    return json.load(open(os.path.join(d, 'casmi26-p029-b421.ipynb'))), json.load(open(os.path.join(d, 'nb_build.json')))


def src(c):
    return ''.join(c['source'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['b1', 'b2'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    nb, info0 = build_base()
    base = nb['cells']
    orig_sha = info0['src_cell_sha256']                      # 元の b421 の 21 セル
    pos = {}
    for i, c in enumerate(base):
        h = sha(src(c))
        if h in orig_sha:
            pos[orig_sha.index(h)] = i
    assert sorted(pos) == list(range(21)), sorted(pos)
    E = hus_embed()
    orig13 = src(base[pos[13]])
    assert orig13.startswith('# all molecules -> base lists')
    subs, title = (B1_SUBS, 'b1: cell 13 + PubChem join') if a.arm == 'b1' else (B2_SUBS, 'b2: cell 13 の POOLPOP_MU 0.15 → 0.25')
    new13 = orig13
    for old, new, n in subs:
        assert new13.count(old) == n, (old[:60], new13.count(old))
        new13 = new13.replace(old, new)
    new13 = new13.replace('# all molecules -> base lists', f'# [PROP-032 置換 {title}] all molecules -> base lists', 1)
    compile(new13, f'cell13_{a.arm}', 'exec')
    if a.arm == 'b1':
        after = {pos[8]: [b1_pcj_cell(E)], pos[11]: [B1_ENGINE, b1_identity(orig13, new13)]}
        tail = [B1_HEALTH]
    else:
        assert new13.replace('POOLPOP_MU = 0.25   # [PROP-032 b2] B (huseyin) の値: 0.15 → 0.25 で 0.404 → 0.409', 'POOLPOP_MU = 0.15').replace(
            f'[PROP-032 置換 {title}] ', '') == orig13, '置換が μ の 1 行だけでない'
        after = {pos[13]: [b2_check(orig13)]}
        tail = []
    out = []
    for i, c in enumerate(base):
        if i == pos[13]:
            out.append(p029.p026.code_cell(new13))
        else:
            out.append(c)
        for t in after.get(i, []):
            assert t.startswith(TAG)
            out.append(p029.p026.code_cell(t))
    for t in tail:
        out.append(p029.p026.code_cell(t))
    for c in out:
        if c['cell_type'] == 'code':
            compile(src(c), 'cell', 'exec')
    base_sha = [sha(src(c)) for c in base]
    kept = [sha(src(c)) for c in out if not src(c).startswith((TAG, '# [PROP-032 置換'))]
    assert kept == [h for i, h in enumerate(base_sha) if i != pos[13]], '土台のセルが変わった'
    out = [p029.p026.code_cell(GUARD_CELL)] + out         # 先頭: CPU 版の即終了 (p032_guard.py)
    nb['cells'] = out
    os.makedirs(a.out, exist_ok=True)
    name = f'casmi26-p032-{a.arm}.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, 'cell13_orig.py'), 'w').write(orig13)
    open(os.path.join(a.out, f'cell13_{a.arm}.py'), 'w').write(new13)
    info = dict(arm=a.arm, slug=a.slug, base='p029_make_nb --mode submit --rdkit-main 2025.03.6', n_cells_base=len(base),
                n_cells_out=len(out), replaced={'b421_cell13': dict(orig=sha(orig13), new=sha(new13))},
                added=[sha(src(c)) for c in out if src(c).startswith(TAG)], base_cell_sha256=base_sha)
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != 'base_cell_sha256'}))


if __name__ == '__main__':
    main()
