"""PROP-105 線 P: 本線 p097 v2 (casmi26-p097 の腕 B) の下流を CPU で再生し、融合の ALPHA の腕を作る (.venv_fwd、rdkit 2025.3.6)。規則 experiments/evidence/p105-rule/rules.json。
p097_replay.compose (cell 22 + 23 + 24 + 合意の健全性・XF の後に [p097] 健全性) と p079_replay.run_arm をそのまま使い、
alpha<v> の腕は c19 の 'ALPHA, KRR = 0.6, 3.0' を置き換える。入力 = p097_gl.inputs (data/processed/p097/inputs/<panel>.pkl)。
  - GL2 = 保存物 (p062/g01 の gl_out.json) ∪ add (--gl2add)。点が無い候補を腕ごとに need.json に (base も埋める側、rules の add.rule)
  - identity (add の前だけ): base の pc_c15・v4・c19・xf・post = data/processed/p097/replay/<panel> の腕 B (全分子、文字列)
  - add の後は、保存物の腕 B から動いた分子数を記録
  - 止めの線: add の後の GL2 欠測の分子の数が base + 5 を超えた腕があれば exit 3 (出力は書いてから)
出力: data/processed/p105/replay_p/<name>/{variants.parquet, meta.json, need.json, exec_<arm>.log}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel e180_400 --name e180_400_r0
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
from p105_replay_d import GL2Rec  # noqa: E402

OUT = os.path.join(MAIN, 'processed/p105/replay_p')
ALPHA0 = 'ALPHA, KRR = 0.6, 3.0'
STAGES = ('pc_c15', 'v4', 'c19', 'xf', 'post')


def main():
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p076_funnel as F
    import p079_replay as P79
    import p097_replay as P97
    from p097_gl import inputs
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--arms', default='base,alpha0.2,alpha0.3,alpha0.4,alpha0.5')
    ap.add_argument('--gl2add', action='append', default=[])
    a = ap.parse_args()
    panel, arms = a.panel, a.arms.split(',')
    assert arms[0] == 'base'
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    od = os.path.join(OUT, a.name)
    assert not os.path.exists(os.path.join(od, 'variants.parquet')), f'{od} に出力が既にある'
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    raw = os.path.join(MAIN, 'processed/p097/n1gl', panel, 'n1_gl_raw.json')
    c97 = P97.code_cells(P97.NB97)
    cB = P97.compose(c97, panel, raw, True)
    i19 = F.one(cB, '# [PROP-042 置換: cell 19')
    assert cB[i19].count(ALPHA0) == 1, 'ALPHA の行が 1 か所でない'
    I = inputs(panel, workers)
    mids = I['mids']
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    GL2 = {k: dict(v) for k, v in I['GL2'].items()}
    n_add = 0
    for p in a.gl2add:
        for m, d in json.load(open(p)).items():
            tg = GL2.setdefault(m, {})
            for c, v in d.items():
                if c not in tg:
                    tg[c] = v; n_add += 1
    V = pd.read_parquet(os.path.join(MAIN, 'processed/p097/replay', panel, 'p097_variants.parquet'))
    V = V[V.arm == 'B']
    RB = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V.groupby('variant')}
    MI, allrows, metas, NEED = {}, [], {}, {}
    for arm in arms:
        cells = list(cB)
        if arm != 'base':
            assert arm.startswith('alpha'), arm
            cells[i19] = cells[i19].replace(ALPHA0, f'ALPHA, KRR = {float(arm[5:])}, 3.0')
        need = {}
        J = dict(I); J['GL2'] = GL2Rec(GL2, need)
        rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
        L = open(os.path.join(od, f'exec_{arm}.log')).read()
        assert '[p070] HEALTH_OK' in L and '[p086] HEALTH_OK' in L and '[p097] HEALTH_OK' in L, f'{panel} {arm}: 本線の健全性が通らない'
        S = {}
        for _, st, m, x in rows:
            S.setdefault(st, {})[m] = x
        meta['diff_vs_p097B'] = {st: sum(S[st][m] != RB[st][m] for m in mids) for st in STAGES}
        meta['gl2_need_mol'] = len(need); meta['gl2_need_cand'] = sum(len(v) for v in need.values())
        NEED[arm] = {m: sorted(v) for m, v in need.items()}
        metas[arm] = meta
        allrows += rows
        print(f'[p105 replay_p] {a.name} {arm}', json.dumps({k: meta[k] for k in ('secs', 'diff_vs_p097B', 'gl2_need_mol', 'gl2_need_cand', 'xf')}, default=str), flush=True)
    pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'variants.parquet'), index=False)
    json.dump(NEED, open(os.path.join(od, 'need.json'), 'w'))
    b = metas['base']
    chk = dict(identity=(not any(b['diff_vs_p097B'].values())) if not a.gl2add else None,
               moved_by_add=b['diff_vs_p097B'] if a.gl2add else None,
               gl2_stop={arm: mt['gl2_need_mol'] > b['gl2_need_mol'] + 5 for arm, mt in metas.items()})
    json.dump(dict(panel=panel, name=a.name, n_mol=len(mids), gl2_add_cand=n_add, gl2add=a.gl2add, check=chk, arms=metas),
              open(os.path.join(od, 'meta.json'), 'w'), indent=1, default=str)
    print(f'[p105 replay_p] {a.name} CHECK {json.dumps(chk)}', flush=True)
    if not a.gl2add:
        assert chk['identity'], f'identity: base が p097 の腕 B と違う {b["diff_vs_p097B"]}'
    if any(chk['gl2_stop'].values()):
        print(f'[p105 replay_p] STOP {a.name}: GL2 の欠測の分子が base + 5 を超える腕 {chk["gl2_stop"]}', flush=True)
        raise SystemExit(3)
    print(f'[p105 replay_p] {a.name} ALL DONE', flush=True)


if __name__ == '__main__':
    main()
