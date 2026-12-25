"""PROP-121 段 2: v5 の提出 NB (casmi26-p112-src、sha 0e3e9ee4) に A (H′) と α_d の list 変換を挿す (push はしない)。

挿すもの (全セルの序数は v5 のもの。下流 c12〜c33 の source は変えない、§2.2):
  A のセル     : 18 (c11 = engine 1 の健全性) の後。A の特徴は新しい python の子プロセス (a121.nb.cli) で作る — 主プロセスは engine 1 で
                 numba の parallel (GNU OpenMP) を使った後で、そこから fork した worker が prange を呼ぶと libgomp が止める (11-02 の forktest)。
                 alpha_d なら BASE・PC・ENG を a121.alpha.transform で置き換え、pc_lists.json・eng_lists.json も書き直す (R2、v5 は *_v5.json に退避)
  rank のセル  : 23 (c14) と 24 (c15) の間。p086_agree.json を p086_agree_v5.json に退避し、rank を集合で絞った値で書き直す (c15 は読むだけ)
  健全性のセル : 45 (c33) の前。記録してから assert (rules.json health.nb_cell)
  LOADED (36)  : _DS103 に casmi26-p121-a、頭 4 本が LOADED にあり sha256 が MANIFEST と一致する正の対照
  kernel-metadata: id kanekotakafumi/casmi26-p121-src、dataset_sources に kanekotakafumi/casmi26-p121-a (v5 の 4 本はそのまま)
出力: data/processed/kaggle_push/casmi26-p121-src/{casmi26-p121.ipynb,kernel-metadata.json,nb_build.json}、
      evidence experiments/evidence/p121-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p121_make_nb.py
"""
import difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p112-src/casmi26-p103s.ipynb'
BASE_SHA = '0e3e9ee4'
OUTD = KP / 'casmi26-p121-src'
NBNAME = 'casmi26-p121.ipynb'
EV = WT / 'experiments/evidence/p121-smoke'
TAG = '[PROP-121]'
H_A = f'# {TAG} A (H′) の表と α_d の list 変換'
H_R = f'# {TAG} _ag86 の rank を A の集合で絞る'
H_H = f'# {TAG} A (H′) と α_d の健全性'

CELL_A = H_A + ''' — c12 の前。A の特徴は新しい python の子プロセスで作る (主プロセスは engine 1 で numba の OpenMP を使った後なので
# fork した worker が止まる)。P121_MODE = alpha_d (既定) / off (表は作り list は v5 のまま)。A を作れない分子は v5 の list のまま (数と理由を記録)
import copy as _cp121, pickle as _pk121, subprocess as _sp121, threading as _th121, shutil as _sh121
T121 = time.time()
P121_MODE = os.environ.get('P121_MODE', 'alpha_d')
P121_HIDDEN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))   # IS_RERUN は panel の nbrun でも True (sig が違うだけ) なので使わない
assert P121_MODE in ('alpha_d', 'off'), f'[p121] P121_MODE が不正 {P121_MODE}'
assert not P121_HIDDEN or P121_MODE == 'alpha_d', f'[p121] hidden で P121_MODE が alpha_d でない ({P121_MODE})'
P121_DIR = os.path.dirname(find('casmi26-p121-a/MANIFEST.json'))
P121_MAN = json.load(open(os.path.join(P121_DIR, 'MANIFEST.json')))
P121_MAN_SHA = '__P121_MAN_SHA__'   # NB を Dataset の版に縛る (実装レビュー R4: β・δ が新しい版を出しても黙って通らない)
assert sha256(os.path.join(P121_DIR, 'MANIFEST.json')) == P121_MAN_SHA, ('[p121] casmi26-p121-a の MANIFEST の版が NB と違う', sha256(os.path.join(P121_DIR, 'MANIFEST.json'))[:12])
_bad121m = [f for f, h in sorted(P121_MAN['files'].items()) if not os.path.isfile(os.path.join(P121_DIR, f)) or sha256(os.path.join(P121_DIR, f)) != h]
assert not _bad121m and len(P121_MAN['files']) == P121_MAN['n_files'] and sorted(P121_MAN['heads']) == ['17', '27', '37', '7'], \\
    ('[p121] casmi26-p121-a のファイルが MANIFEST と違う', _bad121m)
P121_W = os.path.abspath('p121'); os.makedirs(P121_W, exist_ok=True)
_pk121.dump({str(m): list(v[1]) for m, v in BASE.items()}, open(os.path.join(P121_W, 'base_keys.pkl'), 'wb'))
_cfg121 = dict(paths=dict(probe_dir='/kaggle/working', code=V3CODE, pcdir=PC_DIR, pool=POOL_DIR, pop=os.environ['CASMI_POP_DIR'],
                          work=os.path.abspath('work'), e2=os.path.join(P121_DIR, 'e2_nontrain.parquet')),
               test=os.path.join(COMP, 'test.parquet'), z='/kaggle/working/p096_qz.npz', base_keys=os.path.join(P121_W, 'base_keys.pkl'),
               eng='/kaggle/working/eng_lists.json', heads=os.path.join(P121_DIR, 'head'), shas=P121_MAN['heads'],
               workers=min(4, len(os.sched_getaffinity(0))), out_dir=P121_W)
json.dump(_cfg121, open(os.path.join(P121_W, 'cfg.json'), 'w'), indent=1)


def _mem121(pid0):
    """主プロセスと子孫の (Pss の和, Anonymous の和) (GB、smaps_rollup が無ければ VmRSS を両方に)。M は Anonymous で読む (R6: mmap の
    PC の索引は file-backed で、同時に走る run の間で Pss が割られる)"""
    kids, tot, anon = {}, 0, 0
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                kids.setdefault(int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1]), []).append(int(d))
            except Exception:
                pass
    st, seen = [pid0], set()
    while st:
        p = st.pop()
        if p in seen:
            continue
        seen.add(p); st += kids.get(p, [])
        try:
            t = open(f'/proc/{p}/smaps_rollup').read(); ks = ('Pss:', 'Anonymous:')
        except Exception:
            try:
                t = open(f'/proc/{p}/status').read(); ks = ('VmRSS:', 'VmRSS:')
            except Exception:
                continue
        for l in t.split('\\n'):
            if l.startswith(ks[0]):
                tot += int(l.split()[1])
            if l.startswith(ks[1]):
                anon += int(l.split()[1])
    return tot / 1048576, anon / 1048576


_m0121 = _mem121(os.getpid())
_mpk121 = dict(before=_m0121[0], peak=0.0, anon_before=_m0121[1], anon_peak=0.0, run=True)
def _msamp121():
    while _mpk121['run']:
        _mq121 = _mem121(os.getpid())
        _mpk121['peak'] = max(_mpk121['peak'], _mq121[0]); _mpk121['anon_peak'] = max(_mpk121['anon_peak'], _mq121[1]); time.sleep(2)
_mt121 = _th121.Thread(target=_msamp121, daemon=True); _mt121.start()
_env121 = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
with open(os.path.join(P121_W, 'child.log'), 'w') as _lf121:
    _r121 = _sp121.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {P121_DIR!r}); from a121 import nb; nb.cli({os.path.join(P121_W, "cfg.json")!r})'],
                       env=_env121, stdout=_lf121, stderr=_sp121.STDOUT, timeout=5 * 3600)
_mpk121['run'] = False; _mt121.join()
print(open(os.path.join(P121_W, 'child.log')).read()[-2500:], flush=True)
assert _r121.returncode == 0, f'[p121] A の子プロセスが落ちた (rc {_r121.returncode}、本物の例外は止める)'
P121_A = pd.read_parquet(os.path.join(P121_W, 'A.parquet'))
P121_META = json.load(open(os.path.join(P121_W, 'meta.json')))
assert P121_META['head_sha'] == P121_MAN['heads'], ('[p121] 子が読んだ頭の sha が MANIFEST と違う', P121_META['head_sha'])
import rdkit as _rdk121   # 子と主の rdkit・子の casmi の場所 (ずれると key の所属が黙って壊れる、R8)
assert P121_META['rdkit'] == _rdk121.__version__, ('[p121] 子の rdkit が主と違う', P121_META['rdkit'], _rdk121.__version__)
assert os.path.realpath(P121_META['casmi']).startswith(os.path.realpath(V3CODE) + os.sep), ('[p121] 子の casmi が V3CODE の下でない', P121_META['casmi'])
sys.path.insert(0, P121_DIR)
import a121 as _a121, a121.alpha as _AL121
sys.path.remove(P121_DIR)
assert _a121.VERSION == P121_MAN['a121_version'], (_a121.VERSION, P121_MAN['a121_version'])
assert all(isinstance(_k, str) for _k in BASE), '[p121] BASE の key が str でない (PC・ENG・_ag86 の key と揃わない)'
_St121 = _AL121.lane_sets(P121_A)
_P121_V5 = _cp121.deepcopy((BASE, PC, ENG))
P121 = dict(mode=P121_MODE, hidden=P121_HIDDEN, n_mol=len(BASE), n_built=len(_St121['built']), cannot=P121_META['cannot'],
            n_cannot=len(P121_META['cannot']), rows=int(len(P121_A)), n_B_median=P121_META['n_B_median'], head_sha=P121_META['head_sha'],
            child=dict((k, P121_META.get(k)) for k in ('rdkit', 'lightgbm', 'casmi', 'workers', 'probe_secs', 'core_secs_per_mol', 'secs', 'init')),
            mem_gb=dict(before=round(_mpk121['before'], 2), peak=round(_mpk121['peak'], 2), anon_before=round(_mpk121['anon_before'], 2),
                        anon_peak=round(_mpk121['anon_peak'], 2)), n_exception=P121_META.get('n_exception'),
            pc_empty_v5=sum(1 for v in PC.values() if not (v and v.get('pc'))), n_unk=0, n_b_changed=0, n_pc_top_changed=0)
if P121_MODE == 'alpha_d':
    for _m in list(BASE):
        _ms = str(_m)
        _b, _p, _e, _, _i = _AL121.transform(_St121, _ms, BASE[_m], PC.get(_ms), ENG.get(_ms), None, chem.score_key)
        P121['n_b_changed'] += int(_b[1] != BASE[_m][1]); P121['n_pc_top_changed'] += int(bool(_i.get('pc_top_changed')))
        BASE[_m] = _b
        if _p is not None:
            PC[_ms] = _p
        if _e:
            ENG[_ms] = _e
    for _f in ('pc_lists.json', 'eng_lists.json'):   # 下流がファイルを読み戻す経路も揃える (R2)。v5 の写しを残す
        _sh121.copyfile(f'/kaggle/working/{_f}', f'/kaggle/working/{_f[:-5]}_v5.json')
    json.dump(PC, open('/kaggle/working/pc_lists.json', 'w')); json.dump(ENG, open('/kaggle/working/eng_lists.json', 'w'))
P121['pc_empty'] = sum(1 for v in PC.values() if not (v and v.get('pc')))
_pk121.dump(dict(BASE=BASE, PC=PC, ENG=ENG), open(os.path.join(P121_W, 'lists_c12.pkl'), 'wb'))   # c12 の入口の list (N1・R4 の照合用)
P121['secs_A'] = round(time.time() - T121, 1)
json.dump(P121, open('p121_health.json', 'w'), indent=1, default=str)
print('[p121] A', json.dumps({k: v for k, v in P121.items() if k != 'cannot'}, default=str), '| cannot', P121['cannot'][:10], flush=True)
# 時間の pass (commit = 可視だけ、R4): 可視の先頭 100 分子で A の子プロセスだけを同じ worker 数で走らせ 1 分子あたりの秒を記録する (k_cpu = Web ÷ 手元)。
# z は commit で作られた 12 分子の z を順に使い回す (z は点にしか効かず秒にはほぼ効かない)。表は使わない (list は変えない)
P121['time_pass'] = None
if not IS_RERUN:
    _t0tp = time.time(); _tp121 = os.path.abspath('p121_tp'); os.makedirs(_tp121, exist_ok=True)
    # [smoke 1 の修正] /kaggle/input の test.parquet を読み直さない: COMP は c3 で smoke_comp に替わっており、元の competition の file を
    # ここで読むと I4 (c28、LOADED の記録は c15 から) の outside で落ちる (smoke の visible・visible_off で実踏)。c3 が記録の前に読んだ可視 test の全行 _full を使う
    assert '_full' in globals() and len(_full) > 0, '[p121] 時間の pass: c3 の _full (可視 test の全行) が無い'
    _full121 = _full
    _ids121 = sorted(_full121.molecule_id.astype(str).unique())[:100]
    _full121[_full121.molecule_id.astype(str).isin(_ids121)].to_parquet(os.path.join(_tp121, 'test.parquet'))
    _zd121 = np.load('/kaggle/working/p096_qz.npz'); _zz121 = _zd121['z'][np.argsort(_zd121['molecule_id'].astype(str), kind='stable')]
    np.savez(os.path.join(_tp121, 'qz.npz'), molecule_id=np.array(_ids121), z=np.stack([_zz121[i % len(_zz121)] for i in range(len(_ids121))]))
    json.dump(dict(_cfg121, test=os.path.join(_tp121, 'test.parquet'), z=os.path.join(_tp121, 'qz.npz'), out_dir=_tp121),
              open(os.path.join(_tp121, 'cfg.json'), 'w'), indent=1)
    with open(os.path.join(_tp121, 'child.log'), 'w') as _lf121:
        _rtp121 = _sp121.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {P121_DIR!r}); from a121 import nb; nb.cli({os.path.join(_tp121, "cfg.json")!r})'],
                             env=_env121, stdout=_lf121, stderr=_sp121.STDOUT, timeout=3 * 3600)
    _mtp121 = json.load(open(os.path.join(_tp121, 'meta.json'))) if _rtp121.returncode == 0 else {}
    P121['time_pass'] = dict(rc=_rtp121.returncode, n_mol=len(_ids121), wall=round(time.time() - _t0tp, 1), workers=_cfg121['workers'],
                             n_built=_mtp121.get('n_built'), probe_secs=_mtp121.get('probe_secs'), core_secs_per_mol=_mtp121.get('core_secs_per_mol'),
                             secs_per_mol=round(_mtp121['probe_secs'] / max(_mtp121['n_tasks'], 1), 3) if _mtp121 else None)
    json.dump(P121, open('p121_health.json', 'w'), indent=1, default=str)
    print('[p121] TIME_PASS', json.dumps(P121['time_pass']), flush=True)
    assert _rtp121.returncode == 0, f'[p121] 時間の pass の子プロセスが落ちた (rc {_rtp121.returncode})'
'''

CELL_R = H_R + ''' (c15 の前、c15 の source は変えない)。除いた entry の数だけ順位を上げる。alpha_d だけ
_AG121_PATH = '/kaggle/working/p086_agree.json'
P121['ag'] = dict(done=False)
if P121_MODE == 'alpha_d':
    _ag0_121 = json.load(open(_AG121_PATH))
    _sh121.copyfile(_AG121_PATH, '/kaggle/working/p086_agree_v5.json')
    _ag1_121, _nu121, _nd121 = {}, 0, 0
    for _m, _d in _ag0_121.items():
        _b0 = _P121_V5[0].get(_m) or ([], [], 0.0, [], [])
        _, _, _, _a, _i = _AL121.transform(_St121, str(_m), _b0, _P121_V5[1].get(str(_m)), _P121_V5[2].get(str(_m)), _d, chem.score_key)
        _ag1_121[_m] = _a; _nu121 += int(_i.get('n_unk', 0)); _nd121 += int(_a != _d)
    json.dump(_ag1_121, open(_AG121_PATH, 'w'))
    P121['ag'] = dict(done=True, n=len(_ag1_121), n_changed=_nd121, n_unk=_nu121)
    P121['n_unk'] = _nu121
print('[p121] AG', json.dumps(P121['ag']), flush=True)
'''

CELL_H = H_H + ''' — 記録してから assert (落ちるときは submission.csv を消す)。採点の経路は変えない (rules.json health.nb_cell)
_bad121 = []
_te121 = set(te.molecule_id.astype(str))
_fs121 = pd.read_csv('submission.csv') if os.path.exists('submission.csv') else None
_short121 = int(_fs121[_fs121.molecule_id.astype(str).isin(_te121)].smiles.fillna('').map(lambda s: len([x for x in s.split(';') if x]) < 5).sum()) if _fs121 is not None else -1
_sec121 = {}
for _k, _f in (('ICE', 'ice_work/ice_out.json.meta.json'), ('GL', 'gl_work/gl_out.json.meta.json'), ('GL2', 'gl_work2/gl_out.json.meta.json')):
    try:
        _sec121[_k] = float(json.load(open(f'/kaggle/working/{_f}')).get('seconds'))
    except Exception:
        _sec121[_k] = None
_bud121 = dict(ICE=ICE_BUDGET, GL=GL_BUDGET, GL2=1200.0)
P121.update(short_lists=_short121, sim_secs=_sec121, sim_budget=_bud121, n_te=len(_te121))
json.dump(P121, open('p121_health.json', 'w'), indent=1, default=str)
print('[p121] HEALTH', json.dumps({k: v for k, v in P121.items() if k != 'cannot'}, default=str), flush=True)
_n121 = max(len(_te121), 1)
if P121['n_built'] + P121['n_cannot'] != len(_te121):
    _bad121.append(f"A の表の分子 ({P121['n_built']}) + 作れない分子 ({P121['n_cannot']}) が test の分子数 ({len(_te121)}) と違う")
if (P121_HIDDEN or _n121 >= 100) and P121['n_cannot'] > 0.02 * _n121:
    _bad121.append(f"A を作れない分子が 2% を超える {P121['n_cannot']}/{_n121}")
if P121['head_sha'] != P121_MAN['heads']:
    _bad121.append('頭の sha が MANIFEST と違う')
if P121_HIDDEN and P121_MODE != 'alpha_d':
    _bad121.append(f'hidden で P121_MODE が alpha_d でない {P121_MODE}')
if P121['pc_empty'] > P121['pc_empty_v5'] + 0.01 * _n121:
    _bad121.append(f"変換後の PC が空の分子が v5 + 1% を超える ({P121['pc_empty']} vs {P121['pc_empty_v5']})")
if _short121 < 0 or _short121 > 0.01 * _n121:
    _bad121.append(f'最終の list が 5 本未満の分子が多い ({_short121}、v5 の nbrun 6 lane の最大 0 + 1%)')
if P121_MODE == 'alpha_d' and (P121_HIDDEN or _n121 >= 100):   # 変換の素通りを止める (R5、下限は α_d′ 9 lane の PC の 1 位の替わり 45〜62% から)
    if P121['n_pc_top_changed'] < 0.1 * max(P121['n_built'], 1):
        _bad121.append(f"PC の 1 位が替わった分子が少ない ({P121['n_pc_top_changed']} < 0.1 × {P121['n_built']}、変換の素通り)")
    if not P121['ag'].get('n_changed'):
        _bad121.append('_ag86 の rank が 1 分子も替わらない (変換の素通り)')
    if P121['n_unk'] > 0.01 * _n121:
        _bad121.append(f"key の引けない entry が 1% を超える ({P121['n_unk']})")
if P121_HIDDEN and not (P121_MAN['n_B_median_band'][0] <= P121['n_B_median'] <= P121_MAN['n_B_median_band'][1]):
    _bad121.append(f"集合の大きさの中央値 {P121['n_B_median']} が帯 {P121_MAN['n_B_median_band']} の外")
for _k, _s in _sec121.items():
    if _s is not None and _s >= 0.8 * _bud121[_k]:
        _bad121.append(f'{_k} の経過 {_s:.0f}s が予算 {_bud121[_k]:.0f}s の 0.8 以上')
print('[p121] HEALTH_FAIL' if _bad121 else '[p121] HEALTH_OK', _bad121, flush=True)
if _bad121 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad121, _bad121
'''

LOADED_DS_OLD = "_DS103 = ['casmi26-p103-assets', 'casmi26-p103-pctier', 'casmi26-p103-pcl', 'casmi26-p103-own']"
LOADED_DS_NEW = LOADED_DS_OLD[:-1] + f", 'casmi26-p121-a']   # {TAG} A の Dataset"
LOADED_P_OLD = "P102L = dict(n_main=len(_LM102)"
LOADED_P_NEW = f'''# {TAG} 正の対照: casmi26-p121-a の頭 4 本 (A のセルの MANIFEST の照合で主プロセスが読んだ) が LOADED にあり sha256 が MANIFEST と一致
for _f121, _h121 in sorted(P121_MAN['files'].items()):
    if _f121.startswith('head/'):
        _p121 = os.path.join(P121_DIR, _f121)
        if _p121 not in _LM102 or (_LM102[_p121] or sha256(_p121)) != _h121:
            _bad102L.append(f'[p121] casmi26-p121-a の {{_f121}} が LOADED に無いか MANIFEST と違う')
''' + LOADED_P_OLD


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(src):
    compile(src, 'p121cell', 'exec')
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))


def main():
    raw = BASE.read_bytes()
    assert sha_b(raw).startswith(BASE_SHA), 'v5 の NB の sha が違う'
    nb = json.loads(raw)
    C = nb['cells']
    S = lambda c: ''.join(c['source'])
    orig = [S(c) for c in C]
    heads = {18: '# [PROP-102p 追加] engine 1 (Q + own_d) の健全性', 19: '## 7. ICEBERG + GLACIER', 23: '# [PROP-026 追加] sample_submission と test',
             24: '# [PROP-033 置換 A+p4', 36: '# [PROP-102p 追加] LOADED の検査', 45: '# [PROP-026 追加] 段の健全性'}
    for i, h in heads.items():
        assert orig[i].startswith(h), (i, orig[i][:80])
    s36 = orig[36]
    assert s36.count(LOADED_DS_OLD) == 1 and s36.count(LOADED_P_OLD) == 1
    C[36]['source'] = s36.replace(LOADED_DS_OLD, LOADED_DS_NEW).replace(LOADED_P_OLD, LOADED_P_NEW).splitlines(keepends=True)
    compile(S(C[36]), 'cell36', 'exec')
    ds = json.load(open(EV / 'dataset.json'))
    cell_a = CELL_A.replace('__P121_MAN_SHA__', ds['manifest_sha'])
    assert cell_a.count(ds['manifest_sha']) == 1
    new = C[:19] + [code_cell(cell_a)] + C[19:24] + [code_cell(CELL_R)] + C[24:45] + [code_cell(CELL_H)] + C[45:]
    nb['cells'] = new
    code = [S(c) for c in new if c['cell_type'] == 'code']
    ia, ir, ih = (next(k for k, c in enumerate(code) if c.startswith(h)) for h in (H_A, H_R, H_H))
    i15 = next(k for k, c in enumerate(code) if c.startswith(heads[24]))
    isub = [k for k, c in enumerate(code) if c.startswith('# [PROP-068 追加] rank2 の健全性') or c.startswith('# [PROP-026 追加] 採点経路の唯一の改変')]
    assert (ia, ir, i15, ih) == (12, 16, 17, 35) and isub == [33, 34] and len(code) == 37, (ia, ir, i15, ih, isub, len(code))
    OUTD.mkdir(parents=True, exist_ok=True)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    (OUTD / NBNAME).write_text(out)
    km = json.load(open(KP / 'casmi26-p112-src/kernel-metadata.json'))
    assert km['enable_gpu'] is False and km['enable_internet'] is False and km['is_private'] is True
    km.update(id='kanekotakafumi/casmi26-p121-src', title='casmi26-p121-src', code_file=NBNAME,
              dataset_sources=list(km['dataset_sources']) + ['kanekotakafumi/casmi26-p121-a'])
    json.dump(km, open(OUTD / 'kernel-metadata.json', 'w'), indent=1)
    o_new = [S(c) for c in new]
    diff = '\n'.join(l for l in difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(orig)).split('\n'),
                                                      '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(o_new)).split('\n'),
                                                      'v5 (0e3e9ee4)', 'p121', lineterm='', n=1))
    res = dict(base=str(BASE), base_sha=sha_b(raw), out=str(OUTD / NBNAME), out_sha=sha_b(out.encode()), kernel_id=km['id'],
               dataset_sources=km['dataset_sources'], code_cells=dict(A=ia, rank=ir, c15=i15, health=ih, usable=isub, n=len(code)),
               all_cells=dict(A=19, rank=25, health=47, loaded=37), manifest_sha=ds['manifest_sha'], headers=dict(A=H_A, rank=H_R, health=H_H))
    json.dump(res, open(OUTD / 'nb_build.json', 'w'), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    print('[p121 make_nb]', json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
