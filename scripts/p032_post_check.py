"""PROP-032: B-1 (a1) と A-1 (b1) の commit が終わった後の確認と、B-0 の LB からの w・c の確定。
  .venv/bin/python scripts/p032_post_check.py            → experiments/evidence/p032-post/summary.json と標準出力
確かめること:
  1. Kaggle 上の src の最新版のコード == 手元で生成した NB (コードセルの source を 1 文字まで比較、kernels pull)
  2. commit の log に健全性の行 (a1: '[p032] a1 check' と HEALTH_OK、b1: identity control・b1 HEALTH_OK・HEALTH_OK)
  3. f_B = |LB(B-0) − 0.415|、c_B = max(0.003, f_B)、w_B = max(0.010, 2 f_B) (PROP-032 §3)
どれかが欠ければ ok=false (exit 1)。判定・提出はしない。
"""
import glob, json, os, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ARMS = {'a1': dict(slug='kanekotakafumi/casmi26-p032-a1-src', nb='data/processed/kaggle_push/casmi26-p032-a1/casmi26-p032-a1.ipynb',
                   ev='experiments/evidence/p032-a1/commit', need=[r'\[p032\] a1 check', r'\[casmi\] HEALTH_OK']),
        'b1': dict(slug='kanekotakafumi/casmi26-p032-b1-src', nb='data/processed/kaggle_push/casmi26-p032-b1/casmi26-p032-b1.ipynb',
                   ev='experiments/evidence/p032-b1/commit', need=[r'\[p032\] b1 identity control', r'\[p032\] b1 HEALTH_OK', r'\[casmi\] HEALTH_OK'])}
ARMS['b2'] = dict(slug='kanekotakafumi/casmi26-p032-b2g-src', nb='data/processed/kaggle_push/casmi26-p032-b2/casmi26-p032-b2.ipynb',
                  ev='experiments/evidence/p032-b2/commit', need=[r'\[p032\] gpu guard True', r'\[p032\] b2 check', r'\[casmi\] HEALTH_OK'])
B_LB_PROP031 = 0.415
SEL = sys.argv[1].split(',') if len(sys.argv) > 1 else ['a1', 'b1', 'B0']   # 例: b2


def code_cells(path):
    nb = json.load(open(path))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


out, ok = {}, True
for arm, d in ARMS.items():
    if arm not in SEL:
        continue
    r = {}
    tmp = tempfile.mkdtemp(prefix=f'p032_pull_{arm}_')
    p = subprocess.run(['scripts/kg.sh', 'kernels', 'pull', d['slug'], '-p', tmp, '-m'], capture_output=True, text=True)
    files = glob.glob(os.path.join(tmp, '*.ipynb'))
    if files:
        remote, local = code_cells(files[0]), code_cells(d['nb'])
        r['code_equal'] = remote == local
        r['n_code_remote'], r['n_code_local'] = len(remote), len(local)
        md = json.load(open(os.path.join(tmp, 'kernel-metadata.json'))) if os.path.exists(os.path.join(tmp, 'kernel-metadata.json')) else {}
        r['remote_meta'] = {k: md.get(k) for k in ('enable_gpu', 'enable_internet', 'dataset_sources', 'docker_image')}
    else:
        r['code_equal'] = None; r['pull_err'] = (p.stdout + p.stderr)[-300:]
    L = os.path.join(d['ev'], 'kernel_log.txt')
    txt = open(L).read() if os.path.exists(L) else ''
    r['log'] = bool(txt)
    r['health_lines'] = {pat: bool(re.search(pat, txt)) for pat in d['need']}
    for pat in (r'\[p032\] b2 check (\{.*?\})\n', r'\[p032\] a1 check (\{.*?\})\n', r'\[p032\] b1 identity control (\{.*?\})\n', r'\[p032\] b1 HEALTH (\{.*?\})\n'):
        m = re.search(pat, txt)
        if m:
            r[pat.split()[1] + '_' + pat.split()[2].split('(')[0]] = m.group(1)[:600]
    r['ok'] = bool(r['code_equal']) and r['log'] and all(r['health_lines'].values())
    ok &= r['ok']
    out[arm] = r
lbs = sorted(glob.glob('experiments/evidence/p032-B0/lb_[0-9]*.csv'))
if 'B0' not in SEL:
    pass
elif lbs:
    row = open(lbs[-1]).read().strip().split(',')
    lb = float(row[-2])
    f = abs(lb - B_LB_PROP031)
    out['B0'] = dict(ref=row[0], lb=lb, f_B=round(f, 4), c_B=round(max(0.003, f), 4), w_B=round(max(0.010, 2 * f), 4),
                     B_baseline_mean=round((lb + B_LB_PROP031) / 2, 4))
else:
    out['B0'] = None; ok = False
out['ok'] = bool(ok)
os.makedirs('experiments/evidence/p032-post', exist_ok=True)
json.dump(out, open('experiments/evidence/p032-post/summary' + ('' if SEL == ['a1', 'b1', 'B0'] else '_' + '_'.join(SEL)) + '.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False, indent=1))
sys.exit(0 if ok else 1)
