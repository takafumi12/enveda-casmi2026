"""PROP-121 段 2: a121.alpha.transform (NB の部品) = p119_lists.transform('alpha_d') (α_d′ の再生、P119_A_SRC = A′) を全分子で照合する
(.venv、rdkit なし: 表に無い SMILES の key は両方に同じ決定的な仮の key を渡す)。
出力: experiments/evidence/p121-a0/alpha_eq.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p121_alpha_eq.py e180_400 ...
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import p114_spec as SP  # noqa: E402

A0 = os.path.join(SP.PR, 'p121/a0/A')
os.environ['P119_A_SRC'] = A0
import p119_lists as PL  # noqa: E402
import a121.alpha as AL  # noqa: E402


def main():
    out = {}
    fn = os.path.join(ROOT, 'experiments/evidence/p121-a0/alpha_eq.json')
    if os.path.exists(fn):
        out = json.load(open(fn))['lanes']
    for name in sys.argv[1:]:
        D = PL.load_lane(name)
        St = AL.lane_sets(pd.read_parquet(os.path.join(A0, f'{name}.parquet'), columns=AL.COLS))
        kf = lambda x: 'UNK:' + x
        bad, n, n_cannot, n_unk = [], 0, 0, 0
        for m in D['BASE']:
            r0 = PL.transform('alpha_d', D, m, keyfn=kf)
            r1 = AL.transform(St, m, D['BASE'][m], D['PC'].get(m), D['ENG'].get(m), D['AG'].get(m), kf)
            n += 1; n_cannot += int(bool(r1[4].get('cannot'))); n_unk += r1[4].get('n_unk', 0)
            if tuple(map(lambda x: json.dumps(x, sort_keys=True, default=list), r0[:4])) != tuple(map(lambda x: json.dumps(x, sort_keys=True, default=list), r1[:4])):
                bad.append(m)
        out[name] = dict(n_mol=n, n_diff=len(bad), diff=bad[:10], n_cannot=n_cannot, n_unk_keys=n_unk)
        print(name, out[name], flush=True)
    json.dump(dict(what='a121.alpha.transform = p119_lists.transform(alpha_d) (A′)', lanes=out), open(fn, 'w'), indent=1)
    assert all(v['n_diff'] == 0 for v in out.values()), 'a121.alpha が再生の変換と違う'


if __name__ == '__main__':
    main()
