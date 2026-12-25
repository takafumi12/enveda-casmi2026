"""PROP-147 段 3 (scripts/p133/v_hprime_hx.py の写し、lane rm): R_m の模擬の群の lane rm に A の頭 (H′、T 組 = 全 H で学んだ 4 seed) の点を付け、a_out を作る (.venv・CPU)。

rm は H′ の学習の問いでないので、A_a は EV1 と同じく T 組の点 (predT) の 4 seed 平均 (H の OOF ではない)。n_B は H・EV1 と同じ pc_keys + 29。
器は scripts/p134/hprime.py をそのまま import して使う (T 組の学び方・a_out の列・summ)。lane の dir だけ足す:
  rm  = data/processed/p147/rm/feat117 (p117_feat --up1 --lanes rm の出力)、ctx_lay は panel rm の test から (p117_score.lay_from_test)
identity: 同じ T 組で EV1 の a_out を作り直し、p134/a_out/ev1.parquet と A_a・A_a_inB・n_B がビット一致することを assert (T 組の n_a も
  p134-feat/hprime.json と一致)。崩れたら rm を書かない。
出力: data/processed/p147/rm/a_out/rm.parquet (p118/a_out と同じ列)、experiments/evidence/p147-s3/hprime_rm.json
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/v_hprime_rm.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(HERE); ROOT = os.path.dirname(SC)
sys.path.insert(0, os.path.join(SC, 'p134')); sys.path.insert(0, SC); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import hprime as HP  # noqa: E402

M, S, PR, P134 = HP.M, HP.S, HP.PR, HP.P134
RM = os.path.join(PR, os.environ.get('P147_RM_ROOT', 'p147/rm'))          # smoke の根 p147/rm/smoke (scripts/p147/rm_chain.sh)
assert RM.startswith(os.path.join(PR, 'p147/rm')), RM
EVD = os.path.join(ROOT, os.environ.get('P134T_EV', 'experiments/evidence/p147-s3'))
T0 = time.time()
SMOKE = os.environ.get('RM_SMOKE') == '1'      # p117_feat の smoke (rm_smoke.*、60 問い) で配線だけ確かめる。出力は *_smoke
SUF = '_smoke' if SMOKE else ''


def log(*a):
    print(f'[p147 hprime_rm {time.time() - T0:.0f}s]', *a, flush=True)


def main():
    HP.set_dirs({'h': os.path.join(P134, 'feat117'), 'h_c1': os.path.join(P134, 'feat117_hc1raw'),
                 'ev1': os.path.join(P134, 'feat117'), 'rm': (os.path.join(RM, 'feat117'), 'rm' + SUF)})
    HP.prefill_lay()
    te = pd.read_parquet(os.path.join(RM, 'panel/test.parquet'), columns=['molecule_id', 'adduct', 'ionization_mode'])
    S._LAY['rm'] = S.lay_from_test(te)
    S.H3_UP1 = True
    Q, rep = S.h_queries()
    assert set(Q.lane) == {'h', 'h_c1'}
    tr_h = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet'))
    tk = dict(zip(tr_h.molecule_id.astype(str), tr_h.key))
    from casmi.roles import assert_sealed_queries
    assert_sealed_queries([tk[m] for m in Q[Q.use].molecule_id], 'H′ の学習の問い', smiles=dict(zip(tr_h.key, tr_h.smiles)))
    X, info = M.train_table(Q)
    log('T 組の学習の表', info)
    NA, BST = {}, {}
    for sd in M.SEEDS4:
        bb, ib = M.fit_binary(X, sd, 0)
        NA[sd] = int(ib['n_a']); BST[sd] = bb
        log('T fit', sd, ib['n_a'])
    del X
    ref = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-feat/hprime.json')))
    na_ref = {int(k): int(v) for k, v in ref['n_a'].items()}
    assert NA == na_ref, ('T 組の n_a が p134-feat/hprime.json と違う', NA, na_ref)

    def predT(T):
        return np.mean([M.pred_binary(BST[sd], T[M.FEATS], [NA[sd]])[NA[sd]].astype(np.float32) for sd in M.SEEDS4], 0)
    res = dict(prop='PROP-147', stage='段 3 の A の頭 (lane rm の a_out)', n_a=NA, train_T=info, lanes={})
    # identity: EV1
    T, Mm = HP.load('ev1')
    df = HP.a_out_df('ev1', T, Mm, predT(T))
    ao = pd.read_parquet(os.path.join(P134, 'a_out/ev1.parquet'))
    assert list(ao.columns) == list(df.columns) and (ao.key.values == df.key.values).all() and (ao.molecule_id.values == df.molecule_id.values).all()
    idn = dict(max_abs=float(np.max(np.abs(ao.A_a.values - df.A_a.values))), inB_ne=int((ao.A_a_inB.values != df.A_a_inB.values).sum()),
               nB_ne=int((ao.n_B.values != df.n_B.values).sum()),
               cols_ne=[c for c in HP.FEAT_COLS + HP.FLAG_COLS + ['y'] if not np.array_equal(ao[c].values, df[c].values, equal_nan=True)])
    res['identity_ev1'] = idn
    log('identity ev1', idn)
    assert idn['max_abs'] == 0.0 and idn['inB_ne'] == 0 and idn['nB_ne'] == 0 and not idn['cols_ne'], ('identity ev1 の不一致', idn)
    del T, df, ao
    # rm
    T, Mm = HP.load('rm')
    df = HP.a_out_df('rm', T, Mm, predT(T))
    od = os.path.join(RM, 'a_out'); os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f'rm{SUF}.parquet')
    assert not os.path.exists(out), f'{out} が既にある'
    df.to_parquet(out, index=False)
    res['lanes']['rm'] = HP.summ(df)
    # kind ごとの被覆 (正解が候補に居る / A の集合に入る)
    meta = pd.read_parquet(os.path.join(RM, 'panel/meta.parquet'), columns=['molecule_id', 'kind'])
    kd = dict(zip(meta.molecule_id, meta.kind))
    g = df.assign(yin=df.y.astype(bool) & df.A_a_inB).groupby('molecule_id').agg(pos=('y', 'any'), inB=('yin', 'any'))
    g['kind'] = g.index.map(kd)
    res['by_kind'] = {k: dict(mols=int(len(d)), pos=int(d.pos.sum()), inB=int(d.inB.sum()), frac_pos=float(d.pos.mean()), frac_inB=float(d.inB.mean()))
                      for k, d in g.groupby('kind')}
    res['by_kind']['_panel_mols_missing_in_table'] = int(len(set(meta.molecule_id) - set(g.index)))

    # 司令の判断 (3) の照らし: EV1 と H の層ごとの同じ割合 (正解が候補に居る / A の集合に入る)。a_out は候補の全行 (p117_feat の表の行)
    def cover(ao, lay):
        ao = ao.assign(yin=ao.y.astype(bool) & ao.A_a_inB, molecule_id=ao.molecule_id.astype(str))
        gg = ao.groupby('molecule_id').agg(pos=('y', 'any'), inB=('yin', 'any'))
        gg['layer'] = gg.index.map(lay)
        return {k: dict(mols=int(len(d)), frac_pos=float(d.pos.mean()), frac_inB=float(d.inB.mean())) for k, d in gg.groupby('layer')}
    em = pd.read_parquet(os.path.join(P134, 'panels/ev1/meta.parquet')); em['molecule_id'] = em.molecule_id.astype(str)
    res['ref_ev1_by_layer'] = cover(pd.read_parquet(os.path.join(P134, 'a_out/ev1.parquet')), dict(zip(em.molecule_id, em.layer)))
    qh = Q[Q.lane == 'h']
    res['ref_h_by_layer'] = cover(pd.read_parquet(os.path.join(P134, 'a_out/h.parquet')), dict(zip(qh.molecule_id.astype(str), qh.layer)))
    log('ref ev1', res['ref_ev1_by_layer']); log('ref h', res['ref_h_by_layer'])
    log('rm', res['lanes']['rm'])
    log('by_kind', json.dumps(res['by_kind'], ensure_ascii=False))
    res['secs'] = round(time.time() - T0, 1)
    os.makedirs(EVD, exist_ok=True)
    json.dump(res, open(os.path.join(EVD, f'hprime_rm{SUF}.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    log('done')


if __name__ == '__main__':
    main()
