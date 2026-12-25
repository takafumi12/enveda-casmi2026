"""PROP-130 段 0 K1〜K5 (.venv、CPU、~15 分)。panel の点 (順位・RR) は見ない。
  K1 問いの表: H = p123_fit.h_table (p128/feat、qid 1,143 と分子の一意を assert)、J = p130_k0.j_queries (除外 = 集合に正解・層あり・
     9 lane の重なり・MSG の内・H と Tc ≥ 0.85・a_out の正解に依存する経路) + H8 の字面 (司令判断 11-05: J-c1x の参照に cos ≥ 0.99 かつ
     precursor 一致の在る分子を主から除く。読み替えの版 = 除かない は記述の腕 desc_h8)。gen51 は J に当てない (J の e1 の生成込みの res が
     無い、§2.1 の既定の代わり)、noe1 は段 1 の注入の出力 (rec の無い問い) で当てる。J-np(c2) は学習外の副 (学習に入れない)
  K2 割り: J の中の兄弟の塊 (p110_panel.clusters、J-alt ∪ J-e180 ∪ J-np の分子) の crc32 % 5。J-c1x は J-alt と同じ分子 = 同じ割り。
     H の cid・f は不変 (assert)。H・9 lane の分子ごとに「J の主の問いに Tc ≥ 0.7 の兄弟」の旗
  K3 漏れ: J の主の正解の key が p116_r0.j_keys (Q all_q の --drop-j-keys・fragnet jh の抜く集合) に入るか、H の key と J の key の重なり
  K4 A の水準: H と J の A の集合 (A_a_inB) の大きさ n_B・正解の A_a の順位・集合に入る率
  K5 器: J-np(c2)・tims300 の A の表と共通 23 列の有無
出力: data/processed/p130/q/{questions,split}.parquet (git 外)・experiments/evidence/p130-k/k15.json (集計だけ)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p130_q.py
"""
import json, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p130_k0 as K  # noqa: E402  (P.FEAT120 = p128/feat に向け済み)
import p130_g0 as G  # noqa: E402

PR = K.PR
EV = os.path.join(ROOT, 'experiments/evidence/p130-k')
OUTD = os.path.join(PR, 'p130/q')
LANES9 = sum(K.LANE_GRP.values(), [])


def log(*a):
    print('[p130 q]', *a, flush=True)


def h8_mols(keep_c1x):
    import p130_k3c as K3
    _, DX = K3.part_i(keep_c1x)
    return set(DX[DX.copy_cos].molecule_id.astype(str))


def main():
    os.makedirs(EV, exist_ok=True); os.makedirs(OUTD, exist_ok=True)
    pj = os.path.join(EV, 'k15.json')
    assert not os.path.exists(pj), f'{pj} は書き済み'
    res = dict(prop='PROP-130', stage='p130-k K1〜K5 (段 0 の後半、点は見ない)')
    # ---------------- K1: H
    X, base, cnt = K.P.h_table()
    hq = X[base].groupby('qid').agg(layer=('layer', 'first'), cid=('cid', 'first'), f=('f', 'first'), molecule_id=('molecule_id', 'first'),
                                    lane=('lane', 'first'))
    assert len(hq) == 1143 and cnt == {'C1': 250, 'C2a': 654, 'C2b': 239}, (len(hq), cnt)
    assert hq.groupby('molecule_id').f.nunique().max() == 1
    hm = X.drop_duplicates('qid')
    res['k1_h'] = dict(n_q=len(hq), by_layer=cnt, n_mol=int(hq.molecule_id.nunique()),
                       note='H の分子の一意: qid は lane:molecule_id、同じ構造の c1・c2 は同じ f (assert)')
    # ---------------- K1: J
    Q, A, jc = K.j_queries()
    keep_x = set(Q['j_c1x'].index[Q['j_c1x'].keep])
    h8 = h8_mols(keep_x)
    h8_main = h8 & keep_x
    assert len(h8_main) == 38, ('H8 の主の J-c1x は 38 のはず (p130-k k3c)', len(h8_main))
    rows = []
    for s, cls in (('j_alt', 2), ('j_e180', 2), ('j_c1x', 1)):
        g = Q[s]
        for m, r in g.iterrows():
            rows.append(dict(set=s, molecule_id=str(m), cls=cls, layer=r.layer, inset=bool(r.inset), keep=bool(r.keep),
                             lane_ov=bool(r.lane_ov), msg_in=bool(r.msg_in), h085=bool(r.h085), pc_truth=bool(r.pc_truth),
                             h8=(s == 'j_c1x' and str(m) in h8)))
    # J-np(c2): 学習外の副 (集合に正解の分子)
    an = pd.read_parquet(os.path.join(PR, 'p118/a_out/j_np.parquet'), columns=['molecule_id', 'A_a_inB', 'y']); an['molecule_id'] = an.molecule_id.astype(str)
    tf = {}
    for line in open(os.path.join(PR, 'p117/feat/j_np.jsonl')):
        r = json.loads(line); tf[str(r['molecule_id'])] = r.get('truth_flags')
    gn = an[an.A_a_inB].groupby('molecule_id').y.any()
    for m, v in gn.items():
        lay = 'none' if tf.get(m) is None else ('C2a' if tf[m].get('f_pool') else 'C2b')
        rows.append(dict(set='j_np', molecule_id=m, cls=2, layer=lay, inset=bool(v), keep=False, lane_ov=False, msg_in=False, h085=False,
                         pc_truth=False, h8=False))
    J = pd.DataFrame(rows)
    J['main'] = J.keep & ~J.h8
    J['desc_h8'] = J.keep                       # 読み替えの版 (H8 で除かない)、記述の腕
    J['qid'] = J.set + ':' + J.molecule_id
    assert J.qid.is_unique
    mc = J[J.main].groupby('layer').qid.nunique().to_dict()
    assert mc.get('C1') == 99 and mc.get('C2a') == 354 and mc.get('C2b') == 1439, mc
    res['k1_j'] = dict(counts_k0=jc, main_by_layer=mc, main_by_set=J[J.main].set.value_counts().to_dict(),
                       desc_h8_by_layer=J[J.desc_h8].groupby('layer').qid.nunique().to_dict(), h8_all=len(h8), h8_main=len(h8_main),
                       j_np_inset=int(J[(J.set == 'j_np')].inset.sum()),
                       gen51='J に当てない (J-alt の e1 の生成込みの行が無く、J-e180 の行は e1 の ranker の学習内で窓が楽観になる)。H は C2b 300 → 239 の差に gen51 を含む → H と J の違いとして記す',
                       noe1='段 1 の注入の出力で rec の無い問い (e1 の群が無い) を学習から外す (H の noe1 と同じ意味)')
    # ---------------- K2: 割り
    tr = {l: pd.read_parquet(os.path.join(PR, f'p096/panels/{l}/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
          for l in ('j_alt', 'j_e180', 'j_np')}
    smi = {}
    for l, t in tr.items():
        for m, s in zip(t.molecule_id, t.smiles.astype(str)):
            assert smi.get(m, s) == s, (m, '同じ molecule_id に別の構造')
            smi[m] = s
    from p110_panel import clusters
    mids = sorted(smi)
    root, _ = clusters(mids, [smi[m] for m in mids], mids)
    comp = {}
    for m, r in zip(mids, root):
        comp.setdefault(r, []).append(m)
    jcid = {m: 'J' + min(comp[r]) for m, r in zip(mids, root)}
    J['cid'] = J.molecule_id.map(jcid)
    assert J.cid.notna().all()
    J['f'] = J.cid.map(lambda c: zlib.crc32(c.encode()) % 5)
    assert J.groupby('molecule_id').f.nunique().max() == 1, 'J-c1x と J-alt の同じ構造が別の割り'
    hs = hq.reset_index()[['qid', 'layer', 'cid', 'f', 'molecule_id']].assign(set=lambda d: d.qid.str.split(':').str[0], main=True, desc_h8=True)
    # H の cid・f が h_table のまま (p128 の割り) であることを再計算で確かめる
    assert (hs.f == hs.cid.map(lambda c: zlib.crc32(str(c).encode()) % 5)).all()
    # 兄弟の旗 (Tc ≥ 0.7 で J の主の問いの構造に)
    jm = J[J.main].molecule_id.unique()
    FJ = [f for f in G.fps([smi[m] for m in jm]) if f is not None]
    trh = pd.read_parquet(os.path.join(PR, 'p096/panels/h/truth.parquet')).assign(molecule_id=lambda d: d.molecule_id.astype(str))
    hsmi = dict(zip(trh.molecule_id, trh.smiles.astype(str)))
    hs['jsib07'] = np.nan_to_num(G.maxsim(G.fps([hsmi[m] for m in hs.molecule_id]), FJ)) >= 0.7
    mem = pd.read_parquet(os.path.join(PR, 'p114/member.parquet'))
    mem = mem[mem.lane.isin(LANES9)].copy(); mem['molecule_id'] = mem.molecule_id.astype(str)
    mem['jsib07'] = np.nan_to_num(G.maxsim(G.fps(mem.smiles.astype(str).tolist()), FJ)) >= 0.7
    sp = pd.concat([hs, J[['qid', 'layer', 'cid', 'f', 'molecule_id', 'set', 'main', 'desc_h8']].assign(jsib07=False)], ignore_index=True)
    # J の主の分子の H への兄弟 (Tc ≥ 0.7、0.85 以上は除外済み) も旗に
    FH = [f for f in G.fps(list(hsmi.values())) if f is not None]
    jsel = sp.set.isin(['j_alt', 'j_e180', 'j_c1x', 'j_np'])
    sp.loc[jsel, 'hsib07'] = np.nan_to_num(G.maxsim(G.fps([smi[m] for m in sp.molecule_id[jsel]]), FH)) >= 0.7
    sp['hsib07'] = sp.hsib07.fillna(False).astype(bool)
    sp.to_parquet(os.path.join(OUTD, 'split.parquet'), index=False)
    mem[['lane', 'molecule_id', 'jsib07']].to_parquet(os.path.join(OUTD, 'lane_jsib.parquet'), index=False)
    J.to_parquet(os.path.join(OUTD, 'questions.parquet'), index=False)
    res['k2'] = dict(j_clusters=len(comp), j_fold_sizes_main=J[J.main].f.value_counts().sort_index().tolist(),
                     h_fold_sizes=hs.f.value_counts().sort_index().tolist(), h_jsib07=int(hs.jsib07.sum()),
                     j_main_hsib07=int(sp[jsel & sp.main].hsib07.sum()),
                     lane_jsib07={l: int(g.jsib07.sum()) for l, g in mem.groupby('lane')}, lane_n={l: int(len(g)) for l, g in mem.groupby('lane')},
                     note='H の割り (cid の crc32 % 5) と J の割り (J の塊) は独立 → H と J の兄弟 (Tc 0.7〜0.85) は OOF で別の割りになりうる → 旗で層別に読む')
    # ---------------- K3: 漏れ
    import p116_r0 as R0
    jk = R0.j_keys()
    from casmi import metric
    jmain = J[J.main]
    keys = {m: metric.metric_key(smi[m]) for m in jmain.molecule_id.unique()}
    hk = set(k for k in (metric.metric_key(hsmi[m]) for m in hs.molecule_id.unique()) if k)
    res['k3'] = dict(j_main_keys_in_j_keys=float(np.mean([keys[m] in jk for m in keys if keys[m]])),
                     j_main_keys_missing=int(sum(1 for m in keys if not keys[m])),
                     j_main_key_in_h=int(sum(1 for m in keys if keys[m] in hk)),
                     a_out_pc_excluded={s: int((J[J.set == s].inset & J[J.set == s].pc_truth).sum()) for s in ('j_alt', 'j_e180', 'j_c1x')},
                     hj_parts='段 1 の p128_h が J の set で hj_parts (Q all_q・own D s11) を当て hj_check で sha を assert (lane は qfull のまま)',
                     deferred='class 2 の J の正解の行の lib_* = 0・analog_leak 0・isJ は段 1 の表 (p130_table) で assert')
    assert res['k3']['j_main_keys_in_j_keys'] > 0.99 and res['k3']['j_main_key_in_h'] == 0, res['k3']
    # ---------------- K4: A の水準
    def alev(a, mids):
        a = a[a.molecule_id.isin(mids)]
        inb = a[a.A_a_inB]
        nB = inb.groupby('molecule_id').size()
        tr_ = inb[inb.y]
        rk = tr_.groupby('molecule_id').A_a.max()
        mx = inb.groupby('molecule_id').A_a.apply(lambda s: s.values)
        r = np.array([1 + int((mx[m] > v).sum()) for m, v in rk.items()])
        return dict(n_mol=int(len(set(mids))), n_B_median=float(nB.median()), n_B_q90=float(nB.quantile(.9)),
                    inset_rate=float(len(rk) / max(1, len(set(mids)))), truth_rank_med=float(np.median(r)), truth_top1=float(np.mean(r == 1)),
                    truth_rank_le5=float(np.mean(r <= 5)))
    k4 = {}
    ah = pd.read_parquet(os.path.join(PR, 'p118/a_out/h.parquet'), columns=['molecule_id', 'A_a', 'A_a_inB', 'y']); ah['molecule_id'] = ah.molecule_id.astype(str)
    k4['H_c2_base'] = alev(ah, set(hs[hs.set == 'h'].molecule_id))
    for s in ('j_alt', 'j_e180'):
        a = pd.read_parquet(os.path.join(PR, f'p118/a_out/{s}.parquet'), columns=['molecule_id', 'A_a', 'A_a_inB', 'y']); a['molecule_id'] = a.molecule_id.astype(str)
        k4[f'{s}_main'] = alev(a, set(J[(J.set == s) & J.main].molecule_id))
        k4[f'{s}_all'] = alev(a, set(a.molecule_id))
    an2 = pd.read_parquet(os.path.join(PR, 'p118/a_out/j_np.parquet'), columns=['molecule_id', 'A_a', 'A_a_inB', 'y']); an2['molecule_id'] = an2.molecule_id.astype(str)
    k4['j_np_all'] = alev(an2, set(an2.molecule_id))
    res['k4'] = k4
    # ---------------- K5: 器
    res['k5'] = dict(j_np_a_out=os.path.exists(os.path.join(PR, 'p118/a_out/j_np.parquet')),
                     j_np_feat120=os.path.exists(os.path.join(PR, 'p120/feat/j_np.parquet')),
                     j_alt_feat120=os.path.exists(os.path.join(PR, 'p120/feat/j_alt.parquet')),
                     j_e180_feat120=os.path.exists(os.path.join(PR, 'p120/feat/j_e180.parquet')),
                     tims300_panel=os.path.exists(os.path.join(PR, 'p110/panels/mm2a_tims300')),
                     tims300_a_out=os.path.exists(os.path.join(PR, 'p118/a_out/mm2a_tims300.parquet')),
                     note='J (c2) 3 set は A の表 (p118/a_out) が在り共通 23 列 (p120/feat) が無い → 段 1 で p120_smi → p122_glice → p120_frag → p120_feat を足す。'
                          'tims300 は A の表も無い → p121_a の器で A を作る段が要る (費用は段 1 の計画で)')
    json.dump(res, open(pj, 'w'), ensure_ascii=False, indent=1, default=float)
    log('DONE', json.dumps({k: res[k] for k in ('k1_j', 'k2', 'k3')}, ensure_ascii=False, default=float)[:1500])


if __name__ == '__main__':
    main()
