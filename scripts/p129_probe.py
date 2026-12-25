"""PROP-129 c1105-PROBE (.venv、CPU、info): RELX の 10 列の得は「同じ本数の雑音の列を足した揺れ」より大きいか。

段 2 (p129-s1) で学んだ腕の予測 (data/processed/p129/pred/<arm>_s<seed>.pkl、同じ A の集合・同じ H の 1,143 問い・
同じ割り・同じ 8 seed・木の数は rules.json の腕ごと) をそのまま使い、新しく学ばない。雑音の腕は 4 本
(構造 ID 型 = metric key の blake2b、行ごと型 = 表の名前の crc32 の rng、各 10 列 × binary / lambdarank、p129_fit.noise_*)。

出すもの (experiments/evidence/p129-probe/probe.json):
  base_pairs : 各腕 − 同じ目的の土台 (binary は δ、lambdarank は δL) の D3・C1・C2a・C2b・jnp_c1・J-c1np・J-c1x・D3_tt
  relx_vs_noise : RELX の腕 − 雑音の腕 (δR − δN_id / δR − δN_row / 束 − δLN_id / 束 − δLN_row) の paired 差と CI
  identity : base_pairs の点が s1.json の contrasts・two_by_two と一致するか (差 < 1e-12、器の再生)
  gain : 足した 10 列の gain の割合 (s1.json の M3_M7 を写す)
CI の作りは p129_fit.stage_score の pair / jpair / d3tt と同じ (9 lane は層ごとの塊の paired bootstrap + τ、J は分子の bootstrap + τ)。

  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p129_probe.py
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import p129_fit as FT  # noqa: E402

EVP = os.path.join(ROOT, 'experiments', 'evidence', 'p129-probe')
ARMS = ['delta', 'deltaR', 'deltaN_id', 'deltaN_row', 'deltaL', 'deltaLR', 'deltaLN_id', 'deltaLN_row']
BASE = {'deltaR': 'delta', 'deltaN_id': 'delta', 'deltaN_row': 'delta',
        'deltaLR': 'deltaL', 'deltaLN_id': 'deltaL', 'deltaLN_row': 'deltaL'}
RVN = [('deltaR', 'deltaN_id'), ('deltaR', 'deltaN_row'), ('deltaLR', 'deltaLN_id'), ('deltaLR', 'deltaLN_row')]


def main():
    import p119_score as PS
    _, A = FT.arms_def()
    A = {a: A[a] for a in ARMS}
    FL = {t: FT.load_feat(t) for t in FT.EVAL}
    for t, F in FL.items():
        F['k'] = F.mkey.fillna('#' + F.key)
    S1 = pd.read_parquet(os.path.join(FT.PR, 'p119/s1_per_mol_final.parquet'), columns=['lane', 'molecule_id', 'panel', 'layer', 'cl', 'base', 'r_post_base'])
    S1['molecule_id'] = S1.molecule_id.astype(str)
    key9 = list(zip(S1.lane, S1.molecule_id))
    JM = {t: sorted(FL[t].molecule_id.unique()) for t in ('j_c1np', 'j_c1x')}
    RAW = {}
    for a in A:
        L_ = [pickle.load(open(os.path.join(FT.PRED, f'{a}_s{sd}.pkl'), 'rb')) for sd in FT.SEEDS8]
        RAW[a] = {t: np.stack([x['P'][t] for x in L_]) for t in FT.EVAL}
    POS = {}
    for a, c in A.items():
        for i in range(8):
            d = {}
            for t, F in FL.items():
                s, _ = FT.seed_scores(c['obj'], F.molecule_id.values, RAW[a][t][i])
                d.update({(t, m): int(v) for m, v in FT.ranks_pos(F.molecule_id.values, s, F.A_a_rank.values, F.k.values, F.y.values.astype(bool)).items()})
            POS[(a, i)] = d
    PER = {a: np.array([FT.rr([POS[(a, i)].get(k_, 0) for k_ in key9]) for i in range(8)]) for a in A}
    PERJ = {a: {t: np.array([FT.rr([POS[(a, i)].get((t, m), 0) for m in JM[t]]) for i in range(8)]) for t in JM} for a in A}
    for a in A:
        assert PER[a].sum() > 0 and all(PERJ[a][t].sum() > 0 for t in JM), (a, 'RR が全部 0')
    W = PS.W

    def cellpt(v, c):
        return float(np.asarray(v)[PS.cell_mask(S1, c).values].mean())

    def d3v(v):
        return sum(W[c] * cellpt(v, c) for c in W)

    # ---- 以下 3 関数は p129_fit.stage_score の pair / jpair / d3tt と同じ式 (写し)
    def pair(pa, pb):
        S1['_a'] = pa.mean(0); S1['_b'] = pb.mean(0)
        c = PS.contrast(S1, '_a', '_b')
        dseed = pa - pb
        ps = np.array([d3v(dseed[i]) for i in range(8)]); tau = float(ps.std(ddof=1) / np.sqrt(8))
        s = float(np.sqrt(c['D3']['s'] ** 2 + tau ** 2))
        out = dict(D3=dict(d=c['D3']['d'], se=c['D3']['s'], tau=tau, s=s, lo=c['D3']['d'] - 1.96 * s, hi=c['D3']['d'] + 1.96 * s),
                   mb32_loo=c['mb32_loo'], D3_x2a=float(W['C1'] * c['C1']['d'] + W['C2b'] * c['C2b']['d']), cells={})
        for cc in ('C1', 'C2a', 'C2b', 'jnp_c1'):
            pc = np.array([cellpt(dseed[i], cc) for i in range(8)]); t_ = float(pc.std(ddof=1) / np.sqrt(8))
            s_ = float(np.sqrt(c[cc]['se'] ** 2 + t_ ** 2))
            out['cells'][cc] = dict(n=c[cc]['n'], d=c[cc]['d'], se=c[cc]['se'], tau=t_, s=s_, lo=c[cc]['d'] - 1.96 * s_, hi=c[cc]['d'] + 1.96 * s_)
        return out, c

    def jpair(ja, jb):
        out, reps = {}, {}
        for t in JM:
            pa, pb = ja[t], jb[t]
            d = pa.mean(0) - pb.mean(0)
            b = FT.boot_mol(d, seed=20261103 + (0 if t == 'j_c1np' else 1))
            tau = float((pa - pb).mean(1).std(ddof=1) / np.sqrt(len(pa)))
            se = float(b.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
            out[t] = dict(n=int(len(d)), d=float(d.mean()), s=s, lo=float(d.mean() - 1.96 * s), hi=float(d.mean() + 1.96 * s))
            reps[t] = b
        return out, reps

    def d3tt(pa, pb, ja, jb, c, jreps):
        S1['_d'] = pa.mean(0) - pb.mean(0)
        bc = {cc: PS.boot_cell(S1, cc, '_d')[0] for cc in ('C2a', 'C2b')}
        jd = {t: float((ja[t].mean(0) - jb[t].mean(0)).mean()) for t in JM}
        pt = 0.2 * (jd['j_c1np'] + jd['j_c1x']) / 2 + 0.3 * c['C2a']['d'] + 0.3 * c['C2b']['d']
        bt = 0.2 * (jreps['j_c1np'] + jreps['j_c1x']) / 2 + 0.3 * bc['C2a'] + 0.3 * bc['C2b']
        dseed = pa - pb
        ps = np.array([0.2 * ((ja['j_c1np'][i] - jb['j_c1np'][i]).mean() + (ja['j_c1x'][i] - jb['j_c1x'][i]).mean()) / 2
                       + 0.3 * cellpt(dseed[i], 'C2a') + 0.3 * cellpt(dseed[i], 'C2b') for i in range(8)])
        tau = float(ps.std(ddof=1) / np.sqrt(8)); se = float(bt.std()); s = float(np.sqrt(se ** 2 + tau ** 2))
        return dict(d=float(pt), s=s, lo=float(pt - 1.96 * s), hi=float(pt + 1.96 * s))

    def full(a, b):
        o, c = pair(PER[a], PER[b])
        jo, jr = jpair(PERJ[a], PERJ[b])
        o['J'] = jo
        o['D3_tt'] = d3tt(PER[a], PER[b], PERJ[a], PERJ[b], c, jr)
        return o

    res = dict(prop='PROP-129', ledger='info-p129-probe', note='段 2 の予測をそのまま使う事後の記述 (事前登録の線・判定・帯は変えない)',
               arms={a: dict(obj=A[a]['obj'], n_feat=len(A[a]['feats'])) for a in A}, base_pairs={}, relx_vs_noise={}, identity={})
    for a, b in BASE.items():
        res['base_pairs'][f'{a}-{b}'] = full(a, b)
    for a, b in RVN:
        res['relx_vs_noise'][f'{a}-{b}'] = full(a, b)
    # ---- identity: s1.json の値と一致するか
    S = json.load(open(os.path.join(FT.EVS, 's1.json')))
    ref = dict(S['contrasts']); ref.update(S['two_by_two'])
    idn = {}
    for nm, o in res['base_pairs'].items():
        r = ref.get(nm)
        if r is None:  # 例: deltaLR-deltaL は two_by_two、deltaN_id-delta は contrasts
            idn[nm] = 'no_ref'
            continue
        diffs = [abs(o['D3']['d'] - r['D3']['d']), abs(o['D3']['s'] - r['D3']['s'])] + \
                [abs(o['cells'][cc]['d'] - r['cells'][cc]['d']) for cc in o['cells']] + \
                [abs(o['J'][t]['d'] - r['J'][t]['d']) for t in JM] + [abs(o['D3_tt']['d'] - r['D3_tt']['d'])]
        idn[nm] = float(max(diffs))
    res['identity'] = idn
    bad = {k: v for k, v in idn.items() if not isinstance(v, float) or v > 1e-12}
    assert not bad, ('s1.json と一致しない', bad)
    res['gain'] = {a: S['M3_M7_gain_share']['by_arm'][a] for a in A}
    os.makedirs(EVP, exist_ok=True)
    FT.jdump(os.path.join(EVP, 'probe.json'), res)
    # 表 (人が読む用)
    rows = []
    for grp, D in (('base', res['base_pairs']), ('relx-noise', res['relx_vs_noise'])):
        for nm, o in D.items():
            rows.append(dict(grp=grp, pair=nm, D3=o['D3']['d'], D3_lo=o['D3']['lo'], D3_hi=o['D3']['hi'],
                             **{f'{cc}': o['cells'][cc]['d'] for cc in o['cells']},
                             **{f'{cc}_lo': o['cells'][cc]['lo'] for cc in o['cells']}, **{f'{cc}_hi': o['cells'][cc]['hi'] for cc in o['cells']},
                             j_c1np=o['J']['j_c1np']['d'], j_c1x=o['J']['j_c1x']['d'], D3_tt=o['D3_tt']['d'], D3_tt_lo=o['D3_tt']['lo'], D3_tt_hi=o['D3_tt']['hi']))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(EVP, 'probe_table.csv'), index=False, float_format='%.4f')
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(T[['grp', 'pair', 'D3', 'D3_lo', 'D3_hi', 'C1', 'C2a', 'C2b', 'jnp_c1', 'j_c1np', 'j_c1x', 'D3_tt']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
