"""PROP-103 段 3: δ′4 の提出版 (casmi26-p103s-src) の smoke の照合と I6 の採点 (`p103-s3-i6-rule`) (.venv、rdkit 2026.3.3、casmi.metric の key)。

腕 (rule.json):
  sub103        e180_400・mb116 = 提出 NB の cell 17 の capture → 再生 (s3/replay_sub、engine 2 は base_ag の構成)、jnp_c1 = 提出 NB の全セル (s3/psmoke/jnp_c1)
  p2nodv_s11    e180_400・mb116 = 同じ再生の run の腕 p2nodv_s11、jnp_c1 = 提出 NB に p2nodv_s11 の capture を inject (s3/psmoke/c1_g1) = g1
線 (点推定): I6 = Pc(sub103 − p2nodv_s11_g1) ≥ −0.005 → 通過。Pc = 0.10·Δ_c1 + 0.515·Δ_MB116(非ペプチド 32) + 0.385·Δ_E180_400
記述: Pc(sub103 − δ4 revF) (再生 p102/replay_s4i の s4i_revF_q・jnp_c1 p102/psmoke_s4r/jnp_c1、engine 2 の構成が違う)・
  jnp_c1 の Δ(g1 − p2nodv_s11 の c1 = s3/c1/p2nodv_s11)・再生の p2nodv_s11 と s3/replay_nodv の分子ごとの一致・時間
smoke: visible が通り健全性の行が出る・LOADED_OK・I4 (自前の 4 Dataset の外 0・禁止 0)・fault が注入した 2 件ちょうどで止まる
出力: experiments/evidence/p103-s3/i6_score.json、分子ごとの表 data/processed/p103/s3/i6_per_molecule.parquet (git 外)
usage: CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_i6_score.py
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p103_s2_p2_score as P  # noqa: E402

O, S85, MAIN = P.O, P.S85, P.MAIN
EV = os.environ.get('P103_I6_EV') or os.path.join(ROOT, 'experiments/evidence/p103-s3')   # [v2] 採点の配線の試走 (dry) は別の dir に
S3 = os.path.join(MAIN, 'processed/p103/s3')
SM = os.path.join(S3, 'psmoke')
LINE = -0.005
OKS = ['[p102p] E1_OK', '[p102p] LOADED_OK', '[p096] HEALTH_OK', '[casmi] HEALTH_OK', '[p084] PCL_OK', '[p097] HEALTH_OK', '[p071] HEALTH_OK']


def smoke():
    o = {}
    v = json.load(open(os.path.join(SM, 'visible/run.json')))
    log = open(os.path.join(SM, 'visible/run.log')).read()
    o['visible'] = dict(ok=v['ok'], secs=round(v.get('secs', 0)), oks={k: (k in log) for k in OKS})
    ld = json.load(open(os.path.join(SM, 'visible/kroot/kaggle/working/p102p_loaded.json')))
    o['visible']['loaded_bad'] = ld['bad']
    o['visible']['i4'] = ld.get('p103_i4')
    o['visible']['weights'] = ld['weights']
    f = json.load(open(os.path.join(SM, 'fault/run.json')))
    fb = json.load(open(os.path.join(SM, 'fault/kroot/kaggle/working/p102p_loaded.json')))['bad']
    o['fault'] = dict(ok=f['ok'], bad=fb, fired=(f['ok'] is False and len(fb) == 2 and fb[0].startswith('main が Ahmed の重みを読んだ')
                                                   and fb[0].endswith('ranker_v4b.pkl') and fb[1].startswith('置き換えた第三者の file か δ4 の D・ranker を読んだ')))
    j = json.load(open(os.path.join(SM, 'jnp_c1/run.json')))
    d4 = json.load(open(os.path.join(MAIN, 'processed/p102/psmoke_s4r/jnp_c1/run.json')))
    d4v = json.load(open(os.path.join(MAIN, 'processed/p102/psmoke_s4r/visible/run.json')))
    o['time'] = dict(jnp_c1_secs=round(j.get('secs', 0)), delta4_jnp_c1_secs=round(d4.get('secs', 0)), visible_secs=o['visible']['secs'],
                     delta4_visible_secs=round(d4v.get('secs', 0)), jnp_c1_ratio=round(j.get('secs', 0) / d4['secs'], 3),
                     soft_fail=[(x['error'][:200], x.get('matched_expected')) for x in j.get('soft_fail') or []])
    o['pass'] = bool(v['ok'] and all(o['visible']['oks'].values()) and not ld['bad'] and o['fault']['fired'] and j['ok']
                     and ld.get('p103_i4') and not ld['p103_i4']['outside'] and not ld['p103_i4']['forbidden'])
    return o


def main():
    from casmi.metric import rdkit_version_ok
    assert rdkit_version_ok()
    sm = smoke()
    print('[p103 s3 i6] smoke', json.dumps(sm, ensure_ascii=False, default=str)[:1500], flush=True)
    P.RP = os.path.join(S3, 'replay_sub/replay')
    P.ARMS, P.RARMS = ('p2nodv_s11', 'sub103'), ('base_ag', 'p2nodv_s11', 'sub103')
    P.S2 = os.path.join(S3, '_cands_sub')
    os.makedirs(P.S2, exist_ok=True)
    lk = os.path.join(P.S2, 'replay_p2')
    if not os.path.islink(lk):
        os.symlink(os.path.realpath(os.path.join(S3, 'replay_sub')), lk)
    R, meta = P.replay_rows()
    # δ4 revF の再生 (記述)
    T = S85.truth_tables()
    D4 = {}
    for panel in ('e180_400', 'mb116'):
        V = pd.read_parquet(os.path.join(MAIN, 'processed/p102/replay_s4i/replay', panel, 'p102_variants.parquet'))
        V = V[(V.arm == 's4i_revF_q') & (V.variant == 'post')]
        Sd = dict(zip(V.molecule_id.astype(str), V.smiles.astype(str)))
        mk = R.panel == panel
        assert set(Sd) == set(R[mk].molecule_id.astype(str)), panel
        Rk = S85.Ranker([(m, S85.toks(Sd[m])) for m in Sd], T)
        for m in Sd:
            rk, kk = Rk.rank(m, S85.toks(Sd[m]))
            D4[(panel, m)] = (S85.rr(rk), tuple(kk))
    Rk = list(zip(R.panel, R.molecule_id.astype(str)))
    R['rr_delta4'] = [D4[x][0] for x in Rk]
    R['k_delta4'] = [D4[x][1] for x in Rk]
    # identity: base_ag は p2_per_molecule と一致 (s3/replay_nodv の採点と同じ基準)
    N = pd.read_parquet(os.path.join(S3, 'nodv_per_molecule.parquet'))
    N = N[N.panel != 'jnp_c1']
    kk = list(zip(N.panel, N.molecule_id.astype(str)))
    rb, rn = dict(zip(kk, N.rr_base_ag)), dict(zip(kk, N.rr_p2nodv_s11))
    assert all(abs(rb[x] - v) < 1e-12 for x, v in zip(Rk, R.rr_base_ag)), 'identity: base_ag の rr が s3/replay_nodv と違う'
    same_nodv = {p: int(sum(abs(rn[x] - v) < 1e-12 for x, v, pp in zip(Rk, R.rr_p2nodv_s11, R.panel) if pp == p)) for p in ('e180_400', 'mb116')}
    O.C1 = {'own3d_fix_q': 'processed/p102/c1/own3d_fix_q', 'p2nodv_s11': os.environ.get('P103_I6_G1', 'processed/p103/s3/psmoke/c1_g1'), 'sub103': 'processed/p103/s3/psmoke/jnp_c1',
            'p2nodv_s11_c1orig': 'processed/p103/s3/c1/p2nodv_s11', 'delta4': 'processed/p102/psmoke_s4r/jnp_c1'}
    C = O.c1_rows()
    F1, F_OUT = O.F1, O.F_OUT
    e, mb = R.panel == 'e180_400', R.panel == 'mb116'
    layers = {'E180_400': e, 'E180_MH': e & (R.has_mh == True), 'E180_sibless': e & (R.sib == False),  # noqa: E712
              'MB116': mb, 'MB116_nonpep': mb & (R.pep == False), 'MB116_pep': mb & (R.pep == True)}  # noqa: E712
    out = dict(rule='p103-s3-i6-rule: Pc(sub103 − p2nodv_s11_g1) >= -0.005 (点推定)', smoke=sm, meta=meta,
               replay_p2nodv_same_as_replay_nodv=same_nodv, cmp={})

    def pc(arm, ref, c1arm, c1ref):
        o = dict(arm=arm, ref=ref, c1=[c1arm, c1ref], layers={})
        bs = {}
        for ln, mk in layers.items():
            o['layers'][ln], _, bs[ln] = O.stat(R[mk], arm, ref)
        Cx = C.copy()
        Cx['rr__a'], Cx['rr__b'] = Cx[f'rr_{c1arm}'], Cx[f'rr_{c1ref}']
        Cx['k__a'], Cx['k__b'] = Cx[f'k_{c1arm}'], Cx[f'k_{c1ref}']
        o['layers']['jnp_c1'], _, bs['jnp_c1'] = O.stat(Cx, '_a', '_b')
        dc1, dmb, de = (o['layers'][k]['d'] for k in ('jnp_c1', 'MB116_nonpep', 'E180_400'))
        o['Pc'] = round(F1 * dc1 + (1 - F1 - F_OUT) * dmb + F_OUT * de, 5)
        o['Pc_ci'] = O.ci(F1 * bs['jnp_c1'] + (1 - F1 - F_OUT) * bs['MB116_nonpep'] + F_OUT * bs['E180_400'])
        print(arm, '−', ref, json.dumps({k: v for k, v in o.items() if k != 'layers'}, ensure_ascii=False),
              {ln: (v['n'], v['d'], v['ci'], v.get('touched')) for ln, v in o['layers'].items()}, flush=True)
        return o
    out['cmp']['i6'] = pc('sub103', 'p2nodv_s11', 'sub103', 'p2nodv_s11')
    out['cmp']['sub103_vs_delta4'] = pc('sub103', 'delta4', 'sub103', 'delta4')
    out['cmp']['c1_g1_vs_c1orig'] = O.stat(C, 'p2nodv_s11', 'p2nodv_s11_c1orig')[0]
    out['cmp']['c1_mrr'] = {a: round(float(C[f'rr_{a}'].mean()), 5) for a in O.C1}
    d = out['cmp']['i6']['Pc']
    out['verdict'] = dict(I6=d, I6_ci=out['cmp']['i6']['Pc_ci'], line=LINE, pass_i6=bool(d >= LINE), smoke_pass=sm['pass'],
                          reading=('通過 (Dataset の upload・src の push へ)' if d >= LINE and sm['pass'] else
                                   'I6 を割った (Web GPU に進まず切り分けて司令へ)' if d < LINE else 'smoke が通らない (直す)'))
    print('[p103 s3 i6] verdict', json.dumps(out['verdict'], ensure_ascii=False), flush=True)
    os.makedirs(EV, exist_ok=True)
    json.dump(out, open(os.path.join(EV, 'i6_score.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    pd.concat([R, C], ignore_index=True).to_parquet(os.path.join(EV if os.environ.get('P103_I6_EV') else S3, 'i6_per_molecule.parquet'), index=False)


if __name__ == '__main__':
    main()
