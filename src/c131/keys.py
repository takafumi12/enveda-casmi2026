"""PROP-131 M1・M2: key の memo (関数ごとの辞書) と、集合の SMILES の 2 つの key の 4 worker の先回し。

この file は NB にそのまま埋め込む (段 1 の p131_patch_nb.py)。依存は標準ライブラリだけ (rdkit・casmi は呼ぶ側が渡す)。

- memo(f, name): str の入力だけを辞書に入れる。None の結果は入れない (R2)。セルごとの呼び出し・当たり・外れを数える (H)
- canon_src(cell_src): nb35 の source から canonicalize_smiles_to_ik14 の定義の部分 (import・_tautomer_canonicalizer を含む) を抜き出す。
  子も nb35 も同じ文字列を exec する (B2)。sha256 を health に書き、nb35 の後で一致を assert する
- prefetch(...): 新しい python の子プロセス (fork しない) にファイルで渡す。子は chunk を O_EXCL の claim で取り合う
  (重原子数の多い順に小分け)。全体の締切・子の異常終了では終わった chunk だけ使い、残りは主で同じ関数を順に計算する (論点 6)
"""
import hashlib
import json
import os
import subprocess
import sys
import time

CANON_BEGIN = 'from rdkit import Chem, RDLogger\n'
CANON_END = '\ndef heavy_atom_composition('
CHUNK = 32
N_WORKERS = 4
DEADLINE_PER_TASK_S = 0.045      # p131-rule: 締切 = max(600, 2 × n_tasks × 0.045 / 3.9) (jnp_c1 型 400 分子で ~1,640 s)
DEADLINE_MIN_S = 600.0
EFF = 3.9


def sha256_text(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon_src(cell_src):
    """nb35 の source から canonicalize の定義の部分を抜く (1 か所だけにあることを確かめる)"""
    assert cell_src.count(CANON_BEGIN) == 1 and cell_src.count(CANON_END) == 1, '[p131] nb35 の canonicalize の source の目印が 1 つでない'
    i = cell_src.index(CANON_BEGIN)
    j = cell_src.index(CANON_END)
    assert i < j
    src = cell_src[i:j] + '\n'
    assert 'def canonicalize_smiles_to_ik14(' in src and '_tautomer_canonicalizer = rdMolStandardize.TautomerEnumerator()' in src
    return src


def canon_from_src(src):
    ns = {}
    exec(src, ns)
    return ns['canonicalize_smiles_to_ik14']


def memo(f, name):
    """関数ごとの辞書の memo。g.cell に今のセルの名前を入れると、セルごとに [呼び出し, 当たり, 外れ] を数える"""
    d = {}
    stats = {}

    def g(s):
        st = stats.get(g.cell)
        if st is None:
            st = stats[g.cell] = [0, 0, 0]
        st[0] += 1
        if isinstance(s, str):
            r = d.get(s)
            if r is not None:
                st[1] += 1
                return r
            r = f(s)
            st[2] += 1
            if r is not None:
                d[s] = r
            return r
        st[2] += 1
        return f(s)
    g.cell = 'init'
    g.d = d
    g.stats = stats
    g.f = f
    g.name = name
    g.__name__ = getattr(f, '__name__', name)
    g.__doc__ = getattr(f, '__doc__', None)
    return g


def heavy_order(tasks, n_heavy):
    """重原子数の多い順 (同じ数は元の順) に並べた task の番号"""
    return sorted(range(len(tasks)), key=lambda i: (-n_heavy[i], i))


WORKER_SRC = r'''
import hashlib, json, os, resource, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('NUMBA_NUM_THREADS', '1')
task_path, wd, wid = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = json.load(open(task_path))
sys.path.insert(0, T['code'])
from casmi import chem
import rdkit
ns = {}
exec(T['canon_src'], ns)
canon = ns['canonicalize_smiles_to_ik14']
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
out = open(os.path.join(wd, f'out_{wid}.jsonl'), 'w')
out.write(json.dumps(dict(head=1, wid=wid, pid=os.getpid(), rdkit=rdkit.__version__, chem_sha=h(chem.__file__),
                          canon_sha=hashlib.sha256(T['canon_src'].encode('utf-8')).hexdigest())) + '\n'); out.flush()
fault = T.get('fault') or {}
items, chunks = T['items'], T['chunks']
n_done = 0
for c, (a, b) in enumerate(chunks):
    try:
        fd = os.open(os.path.join(wd, 'claim', str(c)), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        continue
    if fault.get('crash') == wid and n_done >= fault.get('after', 0):
        os._exit(3)
    if fault.get('hang') == wid and n_done >= fault.get('after', 0):
        time.sleep(10 ** 6)
    r = []
    for kind, s in items[a:b]:
        t0 = time.perf_counter()
        v = chem.score_key(s) if kind == 'k' else canon(s)
        r.append([v, round(time.perf_counter() - t0, 6)])
    out.write(json.dumps(dict(c=c, r=r)) + '\n'); out.flush()
    n_done += 1
out.write(json.dumps(dict(done=1, wid=wid, n_chunks=n_done, maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)) + '\n')
out.close()
'''


def deadline_for(n_tasks):
    return max(DEADLINE_MIN_S, 2.0 * n_tasks * DEADLINE_PER_TASK_S / EFF)


def prefetch(tasks, n_heavy, f_k, f_m, workdir, code_dir, csrc, chem_file, rdkit_version, n_workers=N_WORKERS,
             deadline_s=None, fault=None, python=None, chunk=CHUNK, poll_s=0.5):
    """tasks = [(kind, smiles)] (kind 'k' = chem.score_key、'm' = canonicalize)。重複の無い列を渡す。
    返り値: (vals: list (tasks と同じ順、None を含む), health)。子が計算しなかった task は主で f_k / f_m を順に呼ぶ (答えは同じ)"""
    t_all = time.time()
    os.makedirs(os.path.join(workdir, 'claim'), exist_ok=True)
    for x in os.listdir(os.path.join(workdir, 'claim')):
        os.remove(os.path.join(workdir, 'claim', x))
    for x in os.listdir(workdir):
        if x.startswith('out_') or x.startswith('err_'):
            os.remove(os.path.join(workdir, x))
    order = heavy_order(tasks, n_heavy)
    items = [list(tasks[i]) for i in order]
    chunks = [(a, min(a + chunk, len(items))) for a in range(0, len(items), chunk)]
    if deadline_s is None:
        deadline_s = deadline_for(len(tasks))
    tp = os.path.join(workdir, 'tasks.json')
    with open(tp, 'w') as fo:
        json.dump(dict(code=code_dir, canon_src=csrc, items=items, chunks=chunks, fault=fault or {}), fo)
    wp = os.path.join(workdir, 'p131_keys.py')
    with open(wp, 'w') as fo:
        fo.write(WORKER_SRC)
    env = dict(os.environ, OMP_NUM_THREADS='1', NUMBA_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='')
    py = python or sys.executable
    procs, errs = [], []
    t0 = time.time()
    reason = []
    if len(items):
        for w in range(n_workers):
            ef = open(os.path.join(workdir, f'err_{w}.log'), 'w')
            errs.append(ef)
            try:
                procs.append(subprocess.Popen([py, wp, tp, workdir, str(w)], env=env, stdout=ef, stderr=subprocess.STDOUT))
            except Exception as ex:   # 子を起こせない → 主で順に
                reason.append(f'popen {w} {ex!r}'[:200])
        while procs and any(p.poll() is None for p in procs):
            if time.time() - t0 > deadline_s:
                reason.append(f'deadline {deadline_s:.0f}s')
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                for p in procs:
                    p.wait()
                break
            time.sleep(poll_s)
    wall_pool = time.time() - t0
    for ef in errs:
        ef.close()
    rcs = [p.returncode for p in procs]
    for w, rc in enumerate(rcs):
        if rc not in (0, None) and not any(r.startswith('deadline') for r in reason):
            reason.append(f'rc {w}={rc}')
    vals = [None] * len(items)
    tsec = [None] * len(items)      # 子の 1 task の秒 (段 1 の H の抜き取りで秒の上位を選ぶ。値の経路には触れない)
    done = [False] * len(items)
    heads, tails = [], []
    child_s = 0.0
    for w in range(len(procs)):
        p = os.path.join(workdir, f'out_{w}.jsonl')
        if not os.path.exists(p):
            reason.append(f'no_out {w}')
            continue
        with open(p) as fi:
            for line in fi:
                try:
                    o = json.loads(line)
                except ValueError:      # 殺されたときの書きかけの行
                    continue
                if 'head' in o:
                    heads.append(o)
                elif 'done' in o:
                    tails.append(o)
                else:
                    a, b = chunks[o['c']]
                    assert len(o['r']) == b - a, ('[p131] 子の chunk の件数', o['c'], len(o['r']), b - a)
                    for k, (v, s) in enumerate(o['r']):
                        vals[a + k] = v
                        tsec[a + k] = s
                        done[a + k] = True
                        child_s += s
    ref_head = dict(rdkit=rdkit_version, chem_sha=sha256_file(chem_file), canon_sha=sha256_text(csrc))
    for hd in heads:   # R3・B2: 子の rdkit・chem.py・canonicalize の source が主と同じ
        assert all(hd[k] == ref_head[k] for k in ref_head), ('[p131] 子の版が主と違う', hd, ref_head)
    n_child = sum(done)
    t1 = time.time()
    n_serial = 0
    for i in range(len(items)):
        if not done[i]:
            kind, s = items[i]
            vals[i] = f_k(s) if kind == 'k' else f_m(s)
            n_serial += 1
    secs_serial = time.time() - t1
    mode = 'pool' if n_serial == 0 and not reason else ('serial' if n_child == 0 else 'partial')
    out = [None] * len(tasks)
    osec = [None] * len(tasks)
    for j, i in enumerate(order):
        out[i] = vals[j]
        osec[i] = tsec[j]
    prefetch.last_secs = osec
    health = dict(mode=mode, reason=reason, n_tasks=len(tasks), n_chunks=len(chunks), n_child=n_child, n_serial=n_serial,
                  deadline_s=round(deadline_s, 1), secs_pool=round(wall_pool, 1), secs_serial=round(secs_serial, 1),
                  secs_total=round(time.time() - t_all, 1), child_task_s=round(child_s, 1),
                  eff=round(child_s / wall_pool, 3) if wall_pool > 0 and n_serial == 0 else None,
                  rc=rcs, n_heads=len(heads), maxrss_kb=[t.get('maxrss_kb') for t in tails], canon_sha=ref_head['canon_sha'])
    return out, health
