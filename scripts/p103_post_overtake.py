"""PROP-103 事後の確認 (`p103-post-overtake-rule` → `p103-post-overtake`、記述、.venv、rdkit 2026.3.3、casmi.metric の key)。

問い: MB116 非ペプチドで δ′4 が 1 位 → 2 位に落とした 2 分子 (GTNWJJTZQLWLEN・VNEAIGHVYDWTTQ) で、各段の最終 list で正解を抜いて
上に来た候補が pool_v1 にだけある 5,908 構造 (v2-pool に無い) に入るか。補助に USOWXEQIAXTOKE・XDOFQFKRPWOURC (記述だけ)。

入力 (git 外):
  最終 list (key 25 本、p085_score.Ranker の出力、'~SMILES' は key を付けなかった文字列):
    data/processed/p103/s3/i6_per_molecule.parquet  k_delta4 (δ4 revF)・k_base_ag・k_sub103
    data/processed/p103/s2/p2_per_molecule.parquet  k_p1・k_p2s11・k_p2s12 (base_ag は両表で同じことを assert)
  P1 の類: data/processed/p103/s2/p1/p1cls_per.json
  pool: data/external/pub420/ds/casmi26-v2-pool/pool_meta.parquet (v2-pool)・data/processed/candidate_db/pool_v1/pool.parquet
  engine 1 の窓 (rows の key) と list:
    v2-pool  = data/processed/p102/rows_fn/jh_own3d_fix/eval/mb116 (δ の測る版 own3d_fix)、list p102/lists/own3d_fix/mb116.json
    P1       = data/processed/p103/s2/p1/rows_fn/jh_own3d_fix/eval/mb116、list p103/s2/p1/lists/mb116.json
    P2 s11/s12 = data/processed/p103/s2/p2/rows_fn_s{11,12}/jh_own3d_fix/eval/mb116、list p103/s2/p2/lists_p2s{11,12}/mb116.json
    sub103 の engine 1 list = data/processed/p103/s3/lists_sub103/mb116.json
出力: experiments/evidence/p103-post-overtake/overtake.json (分子 × 段の表、key と所属だけ、SMILES は書かない)
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p103_post_overtake.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
P = lambda *a: os.path.join(MAIN, *a)  # noqa: E731
EV = os.path.join(ROOT, 'experiments/evidence/p103-post-overtake')
MAIN2 = ['GTNWJJTZQLWLEN', 'VNEAIGHVYDWTTQ']
AUX = ['USOWXEQIAXTOKE', 'XDOFQFKRPWOURC']
STAGES = [('delta4', 'δ4 revF (提出版の再生)'), ('base_ag', 'base_ag (δ4 + engine 2 の合意の表を作り直し)'),
          ('p1', 'P1 (pool だけ pool_v1)'), ('p2s11', 'P2 s11 (表・D・ranker を学び直し)'),
          ('p2s12', 'P2 s12'), ('sub103', 'sub103 (δ′4 提出版の再生)')]
WIN = {'v2_base': 'processed/p102/rows_fn/jh_own3d_fix/eval/mb116', 'p1': 'processed/p103/s2/p1/rows_fn/jh_own3d_fix/eval/mb116',
       'p2s11': 'processed/p103/s2/p2/rows_fn_s11/jh_own3d_fix/eval/mb116', 'p2s12': 'processed/p103/s2/p2/rows_fn_s12/jh_own3d_fix/eval/mb116'}
E1L = {'v2_base': 'processed/p102/lists/own3d_fix/mb116.json', 'p1': 'processed/p103/s2/p1/lists/mb116.json',
       'p2s11': 'processed/p103/s2/p2/lists_p2s11/mb116.json', 'p2s12': 'processed/p103/s2/p2/lists_p2s12/mb116.json',
       'sub103': 'processed/p103/s3/lists_sub103/mb116.json'}


def main():
    import p085_score as S85
    import p102_fix as F
    from casmi.metric import metric_key, rdkit_version_ok
    assert rdkit_version_ok()
    T = S85.truth_tables()

    d6 = pd.read_parquet(P('processed/p103/s3/i6_per_molecule.parquet'))
    d2 = pd.read_parquet(P('processed/p103/s2/p2_per_molecule.parquet'))
    d6, d2 = d6[d6.panel == 'mb116'].set_index('molecule_id'), d2[d2.panel == 'mb116'].set_index('molecule_id')
    mids = {ik: [m for m in d6.index if str(m).endswith(ik)] for ik in MAIN2 + AUX}
    assert all(len(v) == 1 for v in mids.values()), mids
    mids = {k: v[0] for k, v in mids.items()}

    def klist(m, st):
        src = d2 if st in ('p1', 'p2s11', 'p2s12') else d6
        v = src.loc[m, f'k_{st}']
        assert v is not None and len(v) > 0, (m, st, '最終 list が読めない / 0 件')
        out = []
        for k in v:
            if str(k).startswith('~'):                 # Ranker が key を付けなかった文字列 → metric key を計算し直す
                k2 = metric_key(str(k)[1:])
                assert k2, (m, st, 'metric_key が None', k)
                out.append(k2)
            else:
                out.append(str(k))
        return out

    for m in mids.values():
        assert tuple(d6.loc[m, 'k_base_ag']) == tuple(d2.loc[m, 'k_base_ag']), (m, 'identity: base_ag の list が 2 表で違う')

    v2 = set(pd.read_parquet(P('external/pub420/ds/casmi26-v2-pool/pool_meta.parquet'), columns=['key']).key.astype(str))
    v1 = set(pd.read_parquet(P('processed/candidate_db/pool_v1/pool.parquet'), columns=['key']).key.astype(str))
    n_c, n_v1o, n_v2o = len(v1 & v2), len(v1 - v2), len(v2 - v1)
    assert (n_c, n_v1o, n_v2o) == (707008, 5908, 3693), ('重なりが p103-draft-overlap と違う', n_c, n_v1o, n_v2o)

    # engine 1 が読む pool の行の順 (pid)。_rank_norm (stable argsort) の同点は行の順で割れる (codebase-map PROP-103 の落とし穴)
    pid = {}
    for w in ('v2', 'v1'):
        t = pd.read_parquet(P(f'processed/p103/s2/tables_{w}/pool/pool_meta.parquet'), columns=['key', 'pid'])
        assert (t.pid.values == range(len(t))).all() and t.key.is_unique, w
        pid[w] = dict(zip(t.key.astype(str), t.pid.astype(int)))
    src2 = pd.read_parquet(P('external/pub420/ds/casmi26-v2-pool/pool_meta.parquet'), columns=['key', 'src'])
    src2 = dict(zip(src2.key.astype(str), src2.src.astype(int)))

    def member(k):
        return 'pool_v1_only' if (k in v1 and k not in v2) else 'common' if (k in v1 and k in v2) else \
            'v2_only' if k in v2 else 'neither'

    wins = {}
    for w, p in WIN.items():
        rec, _ = F._eval(P(p))
        assert rec, (w, '窓 0 件')
        wins[w] = {str(m): set(map(str, r['key'])) for m, r in rec.items()}
    e1 = {w: json.load(open(P(p))) for w, p in E1L.items()}
    # P1 の動きの類 (p103_s2_p1cls.py の分子ごと、set / repr / scoretie / same / ranktie、載っていなければ unmoved)
    p1cls = {x['m']: x for x in json.load(open(P('processed/p103/s2/p1/p1cls_per.json')))['mb116']}

    def e1rank(w, m, k):
        L = e1[w].get(m) or e1[w].get(str(m))
        assert L is not None and L['keys'], (w, m, 'engine 1 の list が読めない')
        ks = list(map(str, L['keys']))
        return ks.index(k) + 1 if k in ks else None

    rows = []
    for ik, m in mids.items():
        tk = T[str(m)][0]
        assert tk == ik, (m, tk, '正解の key が分子 id と違う')
        r = dict(ik=ik, molecule_id=m, role='main' if ik in MAIN2 else 'aux', truth_member=member(tk),
                 truth_in_window={w: tk in wins[w].get(str(m), set()) for w in wins},
                 truth_e1_rank={w: e1rank(w, m, tk) for w in e1},
                 window={w: dict(n=len(wins[w][str(m)]), n_pool_v1_only=sum(member(k) == 'pool_v1_only' for k in wins[w][str(m)]),
                                 same_set_as_v2_base=wins[w][str(m)] == wins['v2_base'][str(m)]) for w in wins},
                 p1cls=p1cls.get(str(m), {'cls': 'unmoved'}).get('cls'), stages={})
        for w in wins:
            assert wins[w].get(str(m)), (w, m, '窓に分子が無い / 0 件')
        L4 = klist(m, 'delta4')
        for st, lab in STAGES:
            L = klist(m, st)
            tr = L.index(tk) + 1 if tk in L else None
            above = L[:(tr - 1) if tr else len(L)][:5 if tr is None else None]
            r['stages'][st] = dict(label=lab, truth_rank=tr, top1=L[0], top1_member=member(L[0]),
                                   above=[dict(key=k, member=member(k), rank_in_delta4=(L4.index(k) + 1 if k in L4 else None),
                                               in_v2_window=k in wins['v2_base'][str(m)],
                                               in_p1_window=k in wins['p1'][str(m)],
                                               e1_rank={w: e1rank(w, m, k) for w in e1}) for k in above])
        # 分子の読み: 1 位 → 2 位に落ちた段で、正解を抜いた候補の所属
        drops = [st for st, _ in STAGES if r['stages'][st]['truth_rank'] != 1]
        ov = sorted({a['key'] for st in drops for a in r['stages'][st]['above']})
        r['overtakers'] = {k: member(k) for k in ov}
        # 正解と抜いた候補の pool の行の順 (pid) と v2 の src (2 = COCONUT bank)。truth_first = 正解の行が先
        r['row_order'] = {k: dict(v2_pid=pid['v2'].get(k), v1_pid=pid['v1'].get(k), v2_src=src2.get(k), truth_first_v2=(pid['v2'][tk] < pid['v2'][k]) if k in pid['v2'] else None,
                                  truth_first_v1=(pid['v1'][tk] < pid['v1'][k]) if k in pid['v1'] else None) for k in ov}
        r['truth_row'] = dict(v2_pid=pid['v2'].get(tk), v1_pid=pid['v1'].get(tk), v2_src=src2.get(tk))
        if r['role'] == 'main':
            mem = set(r['overtakers'].values())
            r['reading'] = ('pool の中身 (新しい競合)' if mem == {'pool_v1_only'} else
                            '並べ替え・学び直し側' if mem == {'common'} else f'混在 / その他 {sorted(mem)}')
        rows.append(r)
        print('[p103 post]', ik, 'truth', r['truth_member'], {st: (v['truth_rank'], v['top1'], v['top1_member']) for st, v in r['stages'].items()},
              r.get('reading'), flush=True)
    out = dict(rule='p103-post-overtake-rule', pool_overlap=dict(common=n_c, pool_v1_only=n_v1o, v2_only=n_v2o),
               note='記述。最終 list = 再生の 25 本 (key 重複除去後)。engine 1 の窓 = ranker に入る rows の key 集合', molecules=rows)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'overtake.json'), 'w'), indent=1, ensure_ascii=False, default=str)


if __name__ == '__main__':
    main()
