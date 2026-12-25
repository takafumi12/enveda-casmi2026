"""PROP-135 段 ③ (考察レビュー S1、記述): 守り 3 つを正典の拒否の層の形 (E180 兄弟なし) で、LB の腕と同じまとめた C で出し直す。

  (a) seed ごと (guard_per.pkl の PG3、judge の作り) と seed 平均: E180 全体・兄弟なし・兄弟あり・e180_400・rest 1,172・MM2-A・MB32 の
      C_a+g − A′+g・D_r3+g − A′+g (守りなしも)。seed ごとの差 8 本と、その sd/√8 (seed の組の SE)
  (b) まとめた C (NB の作り = scripts/p133/lb_c0.py の (c)): 8 本の確率の平均で並べ raw の平均で守り (θ = p135-s1/guard.json の theta_value)。
      pred.pkl の予測を使う (lb_c0 の読み直しで重みの text と全 lane 差 0)。identity: EV1 で data/processed/p135/lb/c0/ev1_agg.parquet と差 0、
      seed ごとの守り 3 つの RR が guard_per.pkl の PG3 と差 0 (判定の作りの guard_pos_ids で)
  兄弟の印は scripts/p084_replay.py と同じ (p048/tasks_meta の E180 × p048/sib.parquet、tc_max ≥ 0.7 が兄弟あり = PROP-070 の層)。
  「触った」はここでは正解の順位が変わった分子 (25 本の list の変化は見ていないので、正典の「触った」の下限)。
  CI は分子の bootstrap 2,000 回 (seed 0)。判定には使わない (正典: 守りは記録だけ、第 2 段の定性の材料)。
出力: experiments/evidence/p135-s1/e180_sib.json
usage: CASMI_MAX_WORKERS=8 P133F_OUT=<abs>/data/processed/p135/fit P133F_EV=<abs>/experiments/evidence/p135-s1 \
       scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p135/e180_sib.py
"""
import json, os, pickle, sys, time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for k in ('P133F_OUT', 'P133F_EV'):
    assert os.environ.get(k) and 'p135' in os.environ[k], (k, '135 の dir を指していない')
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import judge_arms as JA  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FA, F4, FT = JA.FA, JA.F4, JA.FT
PRD = os.path.join(ROOT, 'data/processed')
ARMS = ('C_a', 'A_prime', 'D_r3')
T0 = time.time()


def log(*a):
    print(f'[p135 e180_sib {time.time() - T0:.0f}s]', *a, flush=True)


def tpos(Xg, mids):
    t = Xg[Xg.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
    return np.where((t >= 1) & (t <= 25), t, 0)


def ci(dd, rng):
    n = len(dd)
    bs = dd[rng.integers(0, n, (2000, n))].mean(1)
    return [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def main():
    import guard as GD   # scripts/p134/guard.py
    from c127.guard import ranked_table, guard
    po = os.path.join(ROOT, 'experiments/evidence/p135-s1/e180_sib.json')
    assert not os.path.exists(po), f'{po} は書き済み (上書きしない)'
    d = pickle.load(open(os.path.join(PRD, 'p135/fit/guard_per.pkl'), 'rb'))
    Gd = json.load(open(os.path.join(os.environ['P133F_EV'], 'guard.json')))
    LY, E, G = JA.load_inputs()
    gkeys = list(zip(G.new_lane, G.molecule_id))
    assert gkeys == [tuple(x) for x in d['gkeys']], 'guard_frame の並びが guard_per.pkl と違う'
    gl = np.array(d['gl'])
    # 兄弟の印 (p084_replay.py と同じ)
    tm = pd.read_parquet(os.path.join(PRD, 'p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(PRD, 'p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    assert len(tm) == 1572 and tm.molecule_id.nunique() == 1572
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    mid = np.array([m for _, m in gkeys])
    e180 = np.char.startswith(gl, 'e180') | np.char.startswith(gl, 'rest')
    assert e180.sum() == 1572 and all(m in is_sib for m in mid[e180])
    sibm = np.array([bool(is_sib.get(m, False)) for m in mid]) & e180
    groups = {'E180': e180, 'E180_nosib': e180 & ~sibm, 'E180_sib': sibm, 'e180_400': gl == 'e180_400',
              'e180_rest1172': np.char.startswith(gl, 'rest'), 'MM2-A': np.char.startswith(gl, 'mm2a'), 'MB32': gl == 'mb32'}
    log('n', {k: int(v.sum()) for k, v in groups.items()})
    # (b) まとめた C
    feats, _ = FA.feats_mono()
    lanes = sorted(set(G.new_lane)) + ['ev1']
    FL = {}
    for l in lanes:
        F = pd.read_parquet(os.path.join(F4.FEAT, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        F = GD.attach_e1(F, l); F['y'] = LY[l]
        assert F.y.any(), (l, '正解の行が 0')
        FL[l] = F
    AGG, IDN = {}, {}
    ke = list(E.molecule_id)
    for a in ARMS:
        th = float(Gd['arms'][a]['theta_value'])
        pr = pickle.load(open(os.path.join(os.environ['P133F_OUT'], 'arms', a, 'pred.pkl'), 'rb'))
        assert pr['seeds'] == FA.SEEDS8
        pon, poff, idmax = {}, {}, 0
        for l, F in FL.items():
            s_bar = np.vstack([pr['pred'][l][sd][0] for sd in FA.SEEDS8]).mean(0)
            r_bar = np.vstack([pr['pred'][l][sd][1] for sd in FA.SEEDS8]).mean(0)
            Dd = pd.DataFrame(dict(m=F.molecule_id.values, s=s_bar, r=r_bar, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                                   e1top=(F.e1_rank == 1).values, y=F.y.values, smiles=F.smiles.values))
            Rt = ranked_table(Dd)
            mids = sorted(set(F.molecule_id))
            Xon, _ = guard(Rt, th); Xoff, _ = guard(Rt, 0.0)
            pon[l], poff[l] = dict(zip(mids, tpos(Xon, mids))), dict(zip(mids, tpos(Xoff, mids)))
            if l != 'ev1' and a == 'C_a':   # identity: seed ごとの判定の作りが PG3 と同じ (1 seed で十分、全 lane)
                sd = FA.SEEDS8[0]
                p_, r_ = pr['pred'][l][sd]
                mm, pos, _f = GD.guard_pos_ids(F.molecule_id.values, F, p_, r_, [0.0, th])
                dj = dict(zip(mm, pos[1]))
                ix = [i for i, (ll, _) in enumerate(gkeys) if ll == l]
                x = FT.rr([dj.get(gkeys[i][1], 0) for i in ix])
                idmax = max(idmax, float(np.abs(x - d['PG3'][a][1][0][ix]).max()))
        AGG[f'{a}+g'] = FT.rr([pon[l].get(m, 0) for l, m in gkeys]); AGG[a] = FT.rr([poff[l].get(m, 0) for l, m in gkeys])
        ev = FT.rr([pon['ev1'].get(m, 0) for m in ke]); ev0 = FT.rr([poff['ev1'].get(m, 0) for m in ke])
        IDN[a] = dict(theta=th, pg3_seed0_maxabs=idmax if a == 'C_a' else None, ev1_on=ev, ev1_off=ev0)
    ref = pd.read_parquet(os.path.join(PRD, 'p135/lb/c0/ev1_agg.parquet')).set_index('molecule_id').reindex(ke)
    idev = {}
    for a in ARMS:
        idev[f'{a}+g'] = float(np.abs(IDN[a]['ev1_on'] - ref[f'{a}+g'].values).max())
        idev[a] = float(np.abs(IDN[a]['ev1_off'] - ref[a].values).max())
    log('identity EV1 vs ev1_agg', idev, 'PG3 seed0', IDN['C_a']['pg3_seed0_maxabs'])
    assert max(idev.values()) < 1e-12 and IDN['C_a']['pg3_seed0_maxabs'] < 1e-12, 'まとめた C / 守りの再現が既存と違う'
    # 差
    rng = np.random.default_rng(0)
    res = dict(prop='PROP-135', stage='段 ③ 考察レビュー S1 (E180 兄弟なしの層・まとめた C・seed の揺れ、記述)',
               sib_rule='p048/tasks_meta の E180 × p048/sib.parquet、tc_max ≥ 0.7 = 兄弟あり (scripts/p084_replay.py・PROP-070 と同じ)',
               touched_note='正解の順位が変わった分子 (25 本の list の変化は見ていない、正典の「触った」の下限)',
               reject_line='触った ≥ 10 かつ paired 95% CI の上端 < 0 (正典 §4.2、第 2 段の定性の材料)',
               n={k: int(v.sum()) for k, v in groups.items()}, B=2000,
               identity=dict(ev1_agg_maxabs=idev, pg3_seed0_maxabs=IDN['C_a']['pg3_seed0_maxabs']), pairs={})
    for a in ('C_a', 'D_r3'):
        for gs in ('+g', ''):
            key = f'{a}{gs}-A_prime{gs}'
            gi = 1 if gs else 0
            Xs, Ys = d['PG3'][a][gi], d['PG3']['A_prime'][gi]          # (8, 2784)
            xa, ya = AGG[f'{a}{gs}'], AGG[f'A_prime{gs}']
            out = {}
            for gname, mk in groups.items():
                ds = (Xs - Ys)[:, mk]                                  # seed ごと
                dm = ds.mean(0)
                da = (xa - ya)[mk]
                per_seed = [float(v) for v in ds.mean(1)]
                o = dict(n=int(mk.sum()),
                         seed_mean=dict(pt=float(dm.mean()), ci=ci(dm, rng), moved=int((np.abs(dm) > 1e-12).sum())),
                         per_seed=per_seed, seed_set_se=float(np.std(per_seed, ddof=1) / np.sqrt(8)),
                         agg=dict(pt=float(da.mean()), ci=ci(da, rng), moved=int((np.abs(da) > 1e-12).sum()), mol_equiv=float(da.sum())))
                o['agg']['reject_line'] = bool(o['agg']['moved'] >= 10 and o['agg']['ci'][1] < 0)
                o['seed_mean']['reject_line'] = bool(o['seed_mean']['moved'] >= 10 and o['seed_mean']['ci'][1] < 0)
                out[gname] = o
            res['pairs'][key] = out
    # C_a と D_r3 の E180 の動いた分子の突き合わせ (S5 の材料、まとめた C・守りつき)
    m = groups['E180']
    dc = (AGG['C_a+g'] - AGG['A_prime+g'])[m]; dd_ = (AGG['D_r3+g'] - AGG['A_prime+g'])[m]
    mc, md = np.abs(dc) > 1e-12, np.abs(dd_) > 1e-12
    res['e180_overlap_agg_g'] = dict(moved_C_a=int(mc.sum()), moved_D_r3=int(md.sum()), both=int((mc & md).sum()),
                                    sum_C_a_only=float(dc[mc & ~md].sum()), sum_D_r3_only=float(dd_[md & ~mc].sum()),
                                    sum_both_C_a=float(dc[mc & md].sum()), sum_both_D_r3=float(dd_[mc & md].sum()),
                                    same_sign_both=int((np.sign(dc) == np.sign(dd_))[mc & md].sum()))
    res['secs'] = round(time.time() - T0, 1)
    json.dump(res, open(po, 'w'), ensure_ascii=False, indent=1)
    for k, v in res['pairs'].items():
        print(k)
        for g, o in v.items():
            print(f"  {g:14s} n={o['n']:5d} seed平均 {o['seed_mean']['pt']:+.4f} [{o['seed_mean']['ci'][0]:+.4f},{o['seed_mean']['ci'][1]:+.4f}] mv {o['seed_mean']['moved']:4d}"
                  f" | まとめ {o['agg']['pt']:+.4f} [{o['agg']['ci'][0]:+.4f},{o['agg']['ci'][1]:+.4f}] mv {o['agg']['moved']:4d} rej {o['agg']['reject_line']}"
                  f" | seed {min(o['per_seed']):+.4f}〜{max(o['per_seed']):+.4f} se {o['seed_set_se']:.4f}")
    print('overlap', res['e180_overlap_agg_g'])


if __name__ == '__main__':
    main()
