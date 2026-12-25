"""PROP-086 段 1 ① の parity: 提出 NB の cell 8 に埋めた engine 2 のソース (casmi_engine.py・pv.py・pv_fp.py・eng_runner.py) が、
手元で回した engine 2 (scripts/p086_e2.py の work dir の eng/) と同じかを確かめる。手元の側は '/kaggle/input' を kroot/input に、
eng_runner.py は workers=os.cpu_count() をコア数に替えて書いているので、その 2 点を戻して比べる。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p086_nb_parity.py --nb <ipynb> --work <data/processed/p086/.../e2k25/<panel>>
出力: 標準出力の JSON (s1/u7 の evidence に写す)
"""
import argparse, ast, json, os, re


def nb_files(nb_path):
    nb = json.load(open(nb_path))
    cells = [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
    c8 = [c for c in cells if c.startswith('# Our engine (two-ranker + BIO + AFIX) in a subprocess')]
    assert len(c8) == 1
    c8 = c8[0]
    line = [l for l in c8.splitlines() if l.startswith('ENG_FILES = ')]
    assert len(line) == 1
    files = ast.literal_eval(line[0][len('ENG_FILES = '):])
    rl = [l for l in c8.splitlines() if "open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write(" in l]
    assert len(rl) == 1
    files['eng_runner.py'] = ast.literal_eval(rl[0].split(".write(", 1)[1][:-1])
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nb', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    F = nb_files(a.nb)
    inp = os.path.join(os.path.abspath(a.work), 'kroot', 'input')
    out = {}
    for k, v in F.items():
        loc = open(os.path.join(a.work, 'eng', k)).read().replace(inp, '/kaggle/input')
        if k == 'eng_runner.py':
            loc = re.sub(r'workers=\d+, w_pv=0.88', 'workers=os.cpu_count(), w_pv=0.88', loc)
        out[k] = loc == v
    out['ok'] = all(out.values())
    print(json.dumps(out))
    assert out['ok'], out


if __name__ == '__main__':
    main()
