"""PROP-133 段 ④ の前半 (.venv、CPU): LB の腕 2 本 (D_r3+守り・A′+守り) の重み・θ・特徴の版が手元の判定の腕と同じことを EV1 で確かめ、
NB に載せる text の重みと features.json を用意する (p130_c0 の型。学び直さない: fit_arms.py の stage_arm が保存した text をそのまま使う)。

  (a) 読み直し: data/processed/p133/fit/arms/<腕>/models/s<seed>.txt を lgb.Booster で読み、7 lane (EV1・守り 6) の特徴の表に掛けた確率・raw が
      pred.pkl (stage_arm の学習直後の予測) と全行で差 0。木の数 = pred.pkl の n_trees、特徴の名前と順 = casmi26-p130-c の features.json (δ の 150 列)
  (b) seed ごとの守り: NB の作り (c127.ranked_table の既定 = SMILES の無い行を除く → guard θ) と判定の作り (p134 guard.guard_pos_ids、
      SMILES の無い行を残す) の EV1 の正解の位置の不一致の数 (記述)。判定の作りで D_r3+g − A′+g の D_EV1・層の点が guard.json と 1e-12 で一致 (配線)
  (c) まとめた C (NB の作り): 8 本の確率の平均 s̄ で並べ raw の平均 r̄ で守り (θ = guard.json の arms.<腕>.theta_value) → EV1 の分子ごとの RR。
      腕ごとの D_EV1・層と、対 D_r3+g − A′+g (LB の対、帯の中心の材料) を塊の bootstrap で (τ はまとめた C には無いので 0、seed の τ は (b) の対の値を併記)
出力: experiments/evidence/p133-c0/c0.json (集計だけ)、data/processed/p133/lb/c0/{<腕>/models/<腕>_s<seed>.txt, <腕>/features.json, ev1_agg.parquet} (git 外)
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p133/lb_c0.py
"""
import hashlib, json, os, pickle, shutil, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import judge_arms as JA  # noqa: E402  (fit_arms・p134 の器を import 済み)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FA, F4, FT = JA.FA, JA.F4, JA.FT
PR = JA.PR
ARMS = ('D_r3', 'A_prime')
EV = os.path.join(ROOT, 'experiments/evidence/p133-c0')
OUT = os.path.join(PR, 'p133/lb/c0')
FJ130 = os.path.join(PR, 'kaggle_assets/casmi26-p130-c/casmi26-p130-c/features.json')
T0 = time.time()


def log(*a):
    print(f'[p133 lb_c0 {time.time() - T0:.0f}s]', *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tpos(Xg, mids):
    t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def main():
    import lightgbm as lgb
    import guard as GD   # scripts/p134/guard.py
    from c127.guard import ranked_table, guard
    pj = os.path.join(EV, 'c0.json')
    assert not os.path.exists(pj), f'{pj} は書き済み (上書きしない)'
    os.makedirs(EV, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    feats, _mv = FA.feats_mono()
    F130 = json.load(open(FJ130))
    assert list(feats) == list(F130['feats']) and len(feats) == 150, '腕の特徴が δ の NB の 150 列と違う'
    Gd = json.load(open(os.path.join(JA.EV, 'guard.json')))
    LY, E, _G = JA.load_inputs()
    ke = list(E.molecule_id)
    lay = E.layer.values
    FL = FA.lane_frames(feats)
    Fe = pd.read_parquet(os.path.join(F4.FEAT, 'ev1.parquet'))
    Fe['molecule_id'] = Fe.molecule_id.astype(str)
    Fe = GD.attach_e1(Fe, 'ev1'); Fe['y'] = LY['ev1']
    assert Fe.y.any()
    res = dict(prop='PROP-133', stage='段 ④ の前半 (LB の腕の重み・θ・特徴の版の確かめ、まとめた C の EV1)', arms={},
               feats_eq_p130=True, n_feats=len(feats), lightgbm=lgb.__version__)
    PERj, PERn, AGG = {}, {}, {}
    for a in ARMS:
        th = float(Gd['arms'][a]['theta_value'])
        assert Gd['arms'][a]['theta_sel'] == 'q50', (a, Gd['arms'][a]['theta_sel'])
        AD = os.path.join(FA.OUT, 'arms', a)
        pr = pickle.load(open(os.path.join(AD, 'pred.pkl'), 'rb'))
        assert pr['seeds'] == FA.SEEDS8, pr['seeds']
        NT = int(pr['n_trees'])
        MD = os.path.join(OUT, a, 'models'); os.makedirs(MD, exist_ok=True)
        reload, msha, P8 = {}, {}, dict(prob=[], raw=[])
        pj_n, pj_j, nmis = [], [], 0
        for sd in FA.SEEDS8:
            src = os.path.join(AD, 'models', f's{sd}.txt')
            dst = os.path.join(MD, f'{a}_s{sd}.txt')
            shutil.copyfile(src, dst)
            assert sha256(src) == sha256(dst)
            msha[sd] = sha256(dst)
            b = lgb.Booster(model_file=dst)
            assert b.current_iteration() == NT and b.feature_name() == list(feats), (a, sd, b.current_iteration())
            for l, F in FL.items():
                p2, r2 = b.predict(F[feats]), b.predict(F[feats], raw_score=True)
                p1, r1 = pr['pred'][l][sd]
                reload[f'{l}|{sd}'] = float(max(np.abs(p1 - p2).max(), np.abs(r1 - r2).max()))
                if l == 'ev1':
                    P8['prob'].append(p2); P8['raw'].append(r2)
            p_, r_ = P8['prob'][-1], P8['raw'][-1]
            # (b) 判定の作り (guard_pos_ids、SMILES の無い行を残す)
            mids, pos, _fire = GD.guard_pos_ids(Fe.molecule_id.values, Fe, p_, r_, [0.0, th])
            dj = dict(zip(mids, pos[1]))
            pj_j.append(FT.rr([dj.get(m, 0) for m in ke]))
            # NB の作り (ranked_table の既定)
            Dd = pd.DataFrame(dict(m=Fe.molecule_id.values, s=p_, r=r_, a=Fe.A_a_rank.values, k=Fe.mkey.fillna('#' + Fe.key).values,
                                   e1top=(Fe.e1_rank == 1).values, y=Fe.y.values, smiles=Fe.smiles.values))
            Xg, _ = guard(ranked_table(Dd), th)
            pn = tpos(Xg, mids)
            nmis += int((pn != pos[1]).sum())
            dn = dict(zip(mids, pn))
            pj_n.append(FT.rr([dn.get(m, 0) for m in ke]))
            log(a, 'seed', sd, 'reload max', max(v for k, v in reload.items() if k.endswith(f'|{sd}')))
        PERj[f'{a}+g'] = np.array(pj_j); PERn[f'{a}+g'] = np.array(pj_n)
        # (c) まとめた C (NB の作り)
        s_bar, r_bar = np.vstack(P8['prob']).mean(0), np.vstack(P8['raw']).mean(0)
        Dd = pd.DataFrame(dict(m=Fe.molecule_id.values, s=s_bar, r=r_bar, a=Fe.A_a_rank.values, k=Fe.mkey.fillna('#' + Fe.key).values,
                               e1top=(Fe.e1_rank == 1).values, y=Fe.y.values, smiles=Fe.smiles.values))
        Rt = ranked_table(Dd)
        mids = sorted(set(Fe.molecule_id))
        Xon, info = guard(Rt, th); Xoff, _ = guard(Rt, 0.0)
        pon, poff = dict(zip(mids, tpos(Xon, mids))), dict(zip(mids, tpos(Xoff, mids)))
        AGG[f'{a}+g'] = np.array([FT.rr([pon.get(m, 0) for m in ke])])
        AGG[a] = np.array([FT.rr([poff.get(m, 0) for m in ke])])
        fj = dict(F130, prop='PROP-133', arm=a, n_trees=NT, theta=th, theta_label='q50',
                  models={f'{a}_s{sd}.txt': msha[sd] for sd in FA.SEEDS8},
                  source=f'data/processed/p133/fit/arms/{a}/models (scripts/p133/fit_arms.py --stage arm --arm {a})')
        json.dump(fj, open(os.path.join(OUT, a, 'features.json'), 'w'), indent=1)
        fire = info.fire.reindex(mids).fillna(False).values.astype(bool)
        res['arms'][a] = dict(theta=th, n_trees=NT, reload=dict(max_abs=float(max(reload.values())), pass_=bool(max(reload.values()) == 0.0)),
                              guard_nb_vs_judge_pos_mismatch=nmis,
                              agg=dict(D_EV1_on=float(JA.d_ev1_vec(AGG[f'{a}+g'], lay)[0]), D_EV1_off=float(JA.d_ev1_vec(AGG[a], lay)[0]),
                                       layer_on={c: float(AGG[f'{a}+g'][0][lay == c].mean()) for c in JA.LAY},
                                       fire_rate=float(fire.mean())),
                              models={f'{a}_s{sd}.txt': msha[sd] for sd in FA.SEEDS8},
                              features_json_sha256=sha256(os.path.join(OUT, a, 'features.json')))
        log(a, res['arms'][a]['agg'], 'reload', res['arms'][a]['reload'])
    # (b) の配線: 判定の作りの D_r3+g − A′+g = guard.json
    gp = JA.pair(E, PERj, 'D_r3+g', 'A_prime+g')
    ref = Gd['pairs']['D_r3+g-A_prime+g']
    wire = {c: abs(gp[c]['pt'] - ref[c]['pt']) for c in ('D_EV1',) + JA.LAY}
    gn = JA.pair(E, PERn, 'D_r3+g', 'A_prime+g')
    # (c) まとめた C の対 (τ 0、2 行に写して pair の器で塊の bootstrap)
    A2 = {k: np.vstack([v, v]) for k, v in AGG.items()}
    ga = JA.pair(E, A2, 'D_r3+g', 'A_prime+g')
    npx = (lay == 'C1') & (E.source == 'np_examples').values
    gnp = JA.pair(E, A2, 'D_r3+g', 'A_prime+g', mask=npx, cells=('C1',)).get('C1')
    pd.DataFrame(dict(molecule_id=ke, layer=lay, source=E.source.values, **{k: v[0] for k, v in AGG.items()})).to_parquet(
        os.path.join(OUT, 'ev1_agg.parquet'), index=False)
    res['pair_seed_judge'] = dict(D_EV1=gp['D_EV1'], **{c: gp[c] for c in JA.LAY}, wire_absdiff_vs_guard_json=wire,
                                  wire_pass=bool(max(wire.values()) < 1e-12))
    res['pair_seed_nbstyle'] = dict(D_EV1=gn['D_EV1'], **{c: gn[c] for c in JA.LAY})
    res['pair_agg'] = dict(D_EV1=ga['D_EV1'], **{c: ga[c] for c in JA.LAY}, np_examples_C1=gnp,
                           note='まとめた C (NB の作り) の D_r3+g − A′+g。τ は 0 で、seed の τ は pair_seed_judge の D_EV1.tau')
    res['pass_'] = dict(reload=all(res['arms'][a]['reload']['pass_'] for a in ARMS), wire=res['pair_seed_judge']['wire_pass'])
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(pj, 'w'), indent=1, ensure_ascii=False, default=FA._j)
    log('c0.json', res['pass_'], 'agg D_EV1', ga['D_EV1']['pt'], 'seed', gp['D_EV1']['pt'])
    assert all(res['pass_'].values()), res['pass_']


if __name__ == '__main__':
    main()
