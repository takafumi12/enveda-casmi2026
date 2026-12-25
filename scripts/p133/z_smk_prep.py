"""PROP-133 段 1 の smoke の入力 (.venv、CPU 数十秒): feat_chain.sh の CPU の段 (frag → feat120 → cands → table) と hinj を
K6 の 20 問い (experiments/evidence/p133-s0/k6/prep.json の hx.pick) で通すため、lane hx の入力を data/processed/p133/smk/ に絞って写す。

  smi/hx・a_out/hx・feat117/hx.{parquet,jsonl} = 20 問いの行だけ / glice/hx/creuse = そのまま写す /
  glice/hx/c00 = K6 の GL/ICE (p133/glice/k6hx/c00、20 問いの need を全部点を付けた物) / mkey.pkl = 写す
→ scripts/p133/feat_smoke.sh が redirect を p133/smk へ替えて回す (本走の出力 p133/{frag,feat120,cands,hfeat,feat} には触らない)
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133'); S = os.path.join(P, 'smk')


def main():
    assert not os.path.exists(S), f'{S} が既にある (作り直すなら消してから)'
    pick = json.load(open(os.path.join(ROOT, 'experiments/evidence/p133-s0/k6/prep.json')))['hx']['pick']
    ps = set(pick); assert len(ps) == 20
    rep = {}
    for sub, fn in (('smi', 'hx.parquet'), ('a_out', 'hx.parquet'), ('feat117', 'hx.parquet')):
        T = pd.read_parquet(os.path.join(P, sub, fn))
        t = T[T.molecule_id.astype(str).isin(ps)].reset_index(drop=True)
        assert t.molecule_id.astype(str).nunique() == 20, (sub, t.molecule_id.nunique())
        os.makedirs(os.path.join(S, sub), exist_ok=True); t.to_parquet(os.path.join(S, sub, fn), index=False)
        rep[sub] = len(t)
    n = 0
    with open(os.path.join(S, 'feat117/hx.jsonl'), 'w') as fo:
        for ln in open(os.path.join(P, 'feat117/hx.jsonl')):
            if json.loads(ln)['molecule_id'] in ps:
                fo.write(ln); n += 1
    assert n == 20, n
    shutil.copytree(os.path.join(P, 'glice/hx/creuse'), os.path.join(S, 'glice/hx/creuse'))
    os.makedirs(os.path.join(S, 'glice/hx/c00'))
    for f in ('gl_out.json', 'ice_out.json', 'control.json'):
        shutil.copyfile(os.path.join(P, 'glice/k6hx/c00', f), os.path.join(S, 'glice/hx/c00', f))
    shutil.copyfile(os.path.join(P, 'mkey.pkl'), os.path.join(S, 'mkey.pkl'))
    rep['jsonl'] = n
    print(json.dumps(rep))


if __name__ == '__main__':
    sys.exit(main())
