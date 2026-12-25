"""PROP-147 addendum p147-rule-apnb の再レビュー推奨 R6: 手元の経路 (p117_feat.py・p116_r0.py) の sha256 を ap_nbassert.py の起動の前に記録する。
器 ap_nbassert.py 自体は sha を登録値 (58c7723c…) から変えないため、記録は器の外のこの小さな script で書く。
出力: experiments/evidence/p147-smoke/p147ap/nb_assert_inputs_<lane>_<tag>.json (上書きしない)
使い方: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p147/ap_nbassert_inputs.py --lane mm2a_0 --tag full1
"""
import argparse, hashlib, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
EV = os.path.join(ROOT, 'experiments/evidence/p147-smoke/p147ap')
FILES = ['scripts/p147/ap_nbassert.py', 'scripts/p117_feat.py', 'scripts/p116_r0.py']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True, choices=['mm2a_0', 'mm2a_1'])
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    sha = {}
    for f in FILES:
        p = os.path.join(ROOT, f)
        assert os.path.isfile(p), ('手元の経路の file が無い', p)
        sha[f] = hashlib.sha256(open(p, 'rb').read()).hexdigest()

    def git(*c):
        return subprocess.run(['git', '-C', ROOT, *c], capture_output=True, text=True, check=True).stdout.strip()
    out = dict(prop='PROP-147', rule='p147-rule-apnb', recommend='R6', lane=a.lane, tag=a.tag, date=time.strftime('%Y-%m-%dT%H:%M:%S'),
               sha256=sha, P116_WORK=os.environ.get('P116_WORK'), git_head=git('rev-parse', 'HEAD'), git_dirty=git('status', '--porcelain', '--', *FILES) != '')
    path = os.path.join(EV, f'nb_assert_inputs_{a.lane}_{a.tag}.json')
    with open(path, 'x') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
