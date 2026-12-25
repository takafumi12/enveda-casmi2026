"""PROP-082 害の確認: 攻めの本線 casmi26-p071-src の全段の再生 (PROP-079 の仕組み) に対の判別器の腕を足す。規則 experiments/evidence/p082-g0/rules.json。

入力は p079_replay.build_inputs (腕に依らない部分を 1 回)、腕ごとに p079_replay.run_arm で提出 NB のセルを exec する。
腕 none は元のセルのまま (identity control)。腕 d19 / d19ng は cell 19 の 1 か所を scripts/p082_parts.py の CELL19_NEW に置き換え、
先頭に ADJ_SRC と `_P82_ADJ` (前もって作った対の logit の表を引く = scripts/p082_pairs.py) を足す。門の判定は cell 19 の metric_identity の key。
identity: none の v4/c19/xf/post が p076 の保存物と全分子一致、d19・d19ng の v4 = none の v4。
出力: data/processed/p082/replay/<panel>/{p082_variants.parquet,p082_meta.json}
usage: CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082_replay.py --panel e180_400
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import p076_funnel as F
import p079_replay as P79
import p082_parts as PT

OUT = os.path.join(ROOT, os.environ.get('P082_OUT', 'data/processed/p082/replay2'))   # replay/ = 最初の 3 腕 (e180_400 だけ、対の門の版)、replay3 = 作り直し b
P82 = os.path.join(ROOT, 'data/processed/p082')
GATE = {'none': None, 'd19g': 'group', 'd19': 'pair', 'd19ng': 'none', 'd19gb': 'group'}
LTAG = {'d19gb': '_b'}                       # 腕 → 対の logit の表の接尾 (作り直し b の model)
STATE = {}                      # 腕ごとに driver が書き換える (exec したセルから import p082_replay で引く)

PREFIX = (
    "import p082_replay as _P82R\n"
    "exec(_P82R.PT.ADJ_SRC)\n"
    "def _P82_ADJ(mid, smis, keys, forms, g):   # [p082 再生] 前もって作った logit の表を引く\n"
    "    S = _P82R.STATE\n"
    "    def _in_msg(s):\n"
    "        k = metric_identity(s)\n"
    "        return None if k is None else (k[0] in S['msg'])\n"
    "    return _p82_adjust(mid, smis, keys, forms, g, S['pair_L'], _in_msg, S['k_b0'], gate=S['gate'], stats=S['stats'])\n"
)


def load_L(panel, tag=''):
    import pandas as pd
    P = pd.read_parquet(os.path.join(P82, 'pairs', f'{panel}{tag}.parquet'), columns=['mid', 'a', 'b', 'L'])
    T = {}
    for m, a, b, l in zip(P.mid, P.a, P.b, P.L):
        T.setdefault(m, {})[(a, b)] = float(l)
    return T


def make_pair_L(T, log):
    def pair_L(mid, pairs):
        t = T.get(mid, {})
        out = {}
        for a, b in pairs:
            if (a, b) in t:
                out[(a, b)] = t[(a, b)]
            elif (b, a) in t:
                out[(a, b)] = -t[(b, a)]
            else:
                log['miss'] = log.get('miss', 0) + 1
        log['asked'] = log.get('asked', 0) + len(pairs)
        return out
    return pair_L


def main():
    import pandas as pd
    import rdkit
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--arms', default='none,d19g,d19,d19ng')
    a = ap.parse_args()
    sys.modules['p082_replay'] = sys.modules['__main__']    # セルの中の import p082_replay が同じ STATE を引くように
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    panel, arms = a.panel, a.arms.split(',')
    t0 = time.time()
    od = os.path.join(OUT, panel)
    assert not os.path.exists(os.path.join(od, 'p082_variants.parquet')), f'{od} に出力が既にある'
    os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    cells = F.code_cells()
    i19 = F.one(cells, '# [PROP-042 置換: cell 19')
    assert cells[i19].count(PT.CELL19_OLD) == 1, 'cell 19 の置換先が 1 か所でない'
    cells82 = list(cells)
    head, rest = cells[i19].split('\n', 1)                  # 先頭行 (F.one が startswith で探す) の後に足す
    cells82[i19] = head + '\n' + PREFIX + rest.replace(PT.CELL19_OLD, PT.CELL19_NEW)
    man = json.load(open(os.path.join(P82, 'assets/manifest.json')))
    msg = set(open(os.path.join(P82, 'assets/msg_keys.txt')).read().split())
    assert len(msg) == man['msg_keys']['n']
    TT = {t: load_L(panel, t) for t in sorted({LTAG.get(x, '') for x in arms if x != 'none'})}
    KB = {'': float(man['disc']['k_b0'])}
    if '_b' in TT:                # p081_model は import しない (src/ が path に入り、資産の casmi.chem が引けなくなる)
        KB['_b'] = float(json.load(open(os.path.join(ROOT, 'experiments/evidence/p082b-eval/internal.json')))['M82b']['k_b0'])
    I = P79.build_inputs(panel, workers)
    mids = I['mids']
    pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
    print(f'[p082 replay] {panel} inputs {time.time() - t0:.0f}s n_mol {len(mids)} L tables {list(TT)} k {KB}', flush=True)
    V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
    S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
    MI = {}
    allrows, metas, S = [], {}, {}
    for arm in arms:
        log = {}
        STATE.clear()
        tg = LTAG.get(arm, '')
        STATE.update(msg=msg, k_b0=KB.get(tg, 0.0), gate=GATE[arm], stats={}, pair_L=make_pair_L(TT.get(tg, {}), log))
        use = cells if arm == 'none' else cells82
        rows, meta = P79.run_arm(panel, I, use, arm, 1.0, False, set(), MI, od)
        allrows += rows
        S[arm] = {}
        for _, st, m, x in rows:
            S[arm].setdefault(st, {})[m] = x
        ic = {}
        for st in ('v4', 'c19', 'xf', 'post'):
            bad = [m for m in mids if S[arm][st][m] != S76[st][m]]
            ic[st] = dict(n_diff_vs_p076=len(bad), examples=bad[:5])
        meta['vs_p076'] = ic
        meta['p082_stats'] = dict(STATE['stats'])
        meta['p082_lookup'] = dict(log)
        metas[arm] = meta
        print(f'[p082 replay] {panel} {arm} {meta["secs"]}s vs_p076 {json.dumps({k: v["n_diff_vs_p076"] for k, v in ic.items()})} '
              f'stats {meta["p082_stats"]} lookup {log}', flush=True)
        if arm == 'none':
            assert not any(v['n_diff_vs_p076'] for v in ic.values()), f'identity control: {ic}'
        else:
            assert all(S[arm]['v4'][m] == S['none']['v4'][m] for m in mids), f'{arm}: v4 が none と違う'
            assert log.get('miss', 0) <= 0.01 * max(log.get('asked', 0), 1), f'{arm}: logit の表に無い対が多い {log}'
    V = pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles'])
    V.to_parquet(os.path.join(od, 'p082_variants.parquet'), index=False)
    json.dump(dict(panel=panel, n_mol=len(mids), inputs=I['meta'], arms=metas, secs=round(time.time() - t0, 1)),
              open(os.path.join(od, 'p082_meta.json'), 'w'), indent=1, default=str)
    print(f'[p082 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
