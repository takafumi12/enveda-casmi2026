"""PROP-132 R1 名前の照合: shim にした module の属性 (定数・下線つきの名前を含む)・CLI の --help の出力を記録する (旧と新で同じ器を走らせて比べる)。
生きている側の `from pXXX import a, b` を AST で集め、全部の名前が在ること (欠け 0) も見る。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/refactor_names.py --out <json>
"""
import argparse, ast, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MODS = ['p114_spec', 'p070_gate0', 'p071_replay', 'p119_score', 'p114_map', 'p117_score', 'p126_s0', 'p120_feat']
CLI = ['p070_gate0', 'p071_replay', 'p119_score', 'p114_map', 'p117_score', 'p120_feat']   # argparse を持つ (p126_s0 は env で動く)


def attrs(m):
    code = f"import sys,json; sys.path.insert(0,{HERE!r}); import {m} as M; print(json.dumps(sorted(k for k in vars(M) if not k.startswith('__'))))"
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, P119_SPECS='mb32'))
    return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else f'ERR {r.stderr[-300:]}'


def helps(m):
    r = subprocess.run([sys.executable, os.path.join(HERE, m + '.py'), '--help'], capture_output=True, text=True, cwd=ROOT)
    return r.stdout


def from_imports():
    inv = json.load(open(os.path.join(ROOT, 'experiments/evidence/p132-golden/inventory.json')))
    need = {}
    for f in inv['live']:
        try:
            t = ast.parse(open(os.path.join(ROOT, f)).read())
        except Exception:
            continue
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom) and n.module in MODS:
                need.setdefault(n.module, set()).update(a.name for a in n.names)
    return {k: sorted(v) for k, v in need.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = dict(attrs={m: attrs(m) for m in MODS}, help={m: helps(m) for m in CLI}, from_imports=from_imports())
    miss = {m: [n for n in ns if isinstance(out['attrs'].get(m), list) and n not in out['attrs'][m]] for m, ns in out['from_imports'].items()}
    out['from_missing'] = {m: v for m, v in miss.items() if v}
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(dict(n_attrs={m: len(v) if isinstance(v, list) else v for m, v in out['attrs'].items()}, from_missing=out['from_missing'])))


if __name__ == '__main__':
    main()
