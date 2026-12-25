"""PROP-143 段 0a (記述の腕、11-13 ユーザー承認): C はそのままで、守りの相手 e だけを R_m の 1 位から O (測る版 p134/e1_up1) の 1 位に替える。
C = R-fz (主の腕) と C = R (NPX@R、今の本番 δ_R の測る版) のそれぞれで、
  rule  = 相手 O・θ を腕の規則 (H の OOF の gap の格子) で選び直す
  fixed = 相手 O・θ を相手 R_m のときの値に据え置く
を同じ C の相手 R_m の腕と D_EV1^x の paired 差で比べる (層・上書きと救いの数・相手の 1 位の正解数を併記)。学習はしない (既存の pred.pkl・oof.pkl を読む)。
器は scripts/p136/fit_xr.py (P136XR_VAR=R-fz で import、run_arms・guards3) と s3_guard_rm.py (pair_read・guard_rec)。
identity: 相手 R_m の R-fz・R の腕が p136-s3-4-fam (fz.json) の vs_base / R_minus_v と一致、137 の NPX+守り (相手 O) が s1/res.pkl と全分子一致。
出力: experiments/evidence/p143-s0a/partner_O.json (分子ごとの表は書かない)
usage: P136XR_VAR=R-fz PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=<wt>/src scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p143/s0a_partner.py
"""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
assert os.environ.get('P136XR_VAR') == 'R-fz' and os.environ.get('PYTHONHASHSEED') == '0'
sys.path.insert(0, os.path.join(ROOT, 'scripts/p136'))
import numpy as np  # noqa: E402
import fit_xr as XR  # noqa: E402
FX, S2 = XR.FX, XR.S2
MAIN = XR.MAIN
PJ = os.path.join(ROOT, 'experiments/evidence/p143-s0a/partner_O.json')
assert not os.path.exists(PJ), PJ
C7 = ('np', 'unused', 'C1', 'C2a', 'C2b', 'D_EV1x', 'D_EV1_mout')
AD = {'R-fz': os.path.join(MAIN, 'processed/p136/fit_xr/R-fz/arms'), 'R': os.path.join(MAIN, 'processed/p136/fit_xr/R/arms')}


def pts(d):
    return {c: (d[c]['pt'], d[c]['lo'], d[c]['hi']) for c in C7}


def main():
    E, ke, mk = FX.frame(); lay = E.layer.values
    cells = FX.s1_cells(E, mk)
    X137 = pickle.load(open(os.path.join(XR.P137, 's1', 'res.pkl'), 'rb'))
    KG = json.load(open(os.path.join(XR.EV137, 'kagg.json')))
    TAU = {c: KG['tau']['on'][FX.TAU_OF.get(c, c)] for c in C7}
    FZ = json.load(open(os.path.join(ROOT, 'experiments/evidence/p136-s3/s3_4_fam/fz.json')))
    rep = dict(prop='PROP-143', id='p143-s0a', stage='段 0a 記述の腕: 守りの相手だけ O (C は学び直さない)',
               partner=dict(R_m=os.path.relpath(XR.E1W_R, MAIN), O=os.path.relpath(XR.E1W_O, MAIN)),
               note='rule = 相手 O・θ を規則で選び直す / fixed = 相手 O・θ は相手 R_m の値のまま。差 = 同じ C の (相手 O) − (相手 R_m)。'
                    '値の前の線: 手元で相手 O が良くても採る理由にしない (C なしの土台どうしの LB で R_s が O より +0.014、§2.4)')
    # ---- 基準: 137 の NPX+守り (O の C・相手 O) の identity
    S2.set_partner(XR.E1W_O)
    TH_B, XR_B, XB_B, REC_B = XR.run_arms(E, ke, os.path.join(XR.P137, 'arms'))
    assert all(np.abs(XB_B[v] - X137['XB'][v]).max() < 1e-12 for v in XR.VARS), 'identity (137 の NPX+守り) が崩れた'
    e1ok_O = S2.partner_top1_correct(ke)
    S2.set_partner(XR.E1W_R)
    e1ok_R = S2.partner_top1_correct(ke)
    rep['partner_top1_ok'] = dict(O={c: int((e1ok_O & (lay == c)).sum()) for c in XR.LAY}, R_m={c: int((e1ok_R & (lay == c)).sum()) for c in XR.LAY},
                                  n={c: int((lay == c).sum()) for c in XR.LAY})
    res = {}
    for cn, ad in AD.items():
        S2.set_partner(XR.E1W_R)
        TH_m, XR_m, XB_m, REC_m = XR.run_arms(E, ke, ad)
        # identity: 相手 R_m の腕が p136-s3-4-fam と一致
        if cn == 'R-fz':
            a = S2.pair_read(E, XB_m['on'], XB_B['on'], cells, lay, XR_m['on'], XR_B['on'], TAU)
            assert abs(a['D_EV1x']['pt'] - FZ['vs_base_on']['D_EV1x']['pt']) < 1e-4, ('R-fz の vs_base が fz.json と違う', a['D_EV1x'])
        S2.set_partner(XR.E1W_O)
        TH_r, XR_r, XB_r, REC_r = XR.run_arms(E, ke, ad)                    # θ を規則で選び直す (H の OOF の相手も O)
        TH_f, XR_f, XB_f, REC_f = XR.run_arms(E, ke, ad, TH_fixed=TH_m)     # θ は相手 R_m の値のまま
        assert np.abs(XB_f['off'] - XB_m['off']).max() < 1e-12, '守りなしは相手に依らないはず'
        o = dict(theta={nm: dict(R_m=TH_m[nm]['theta_sel'], O_rule=TH_r[nm]['theta_sel'], O_rule_fb=TH_r[nm]['theta_fallback'])
                        for nm in TH_m})
        for k, (xb, xr) in dict(rule=(XB_r, XR_r), fixed=(XB_f, XR_f)).items():
            d = S2.pair_read(E, xb['on'], XB_m['on'], cells, lay, xr['on'], XR_m['on'], TAU)
            o[f'{k}_minus_Rm'] = {c: d[c] for c in C7}
            b = S2.pair_read(E, xb['on'], XB_B['on'], cells, lay, xr['on'], XR_B['on'], TAU)
            o[f'{k}_vs_base'] = {c: b[c] for c in C7}
            FX.log(cn, k, '− 相手 R_m', pts(d), '| vs 137 NPX+守り', pts(b)['D_EV1x'])
        b = S2.pair_read(E, XB_m['on'], XB_B['on'], cells, lay, XR_m['on'], XR_B['on'], TAU)
        o['Rm_vs_base'] = {c: b[c] for c in C7}
        o['guard_counts'] = dict(Rm=S2.guard_rec(REC_m, lay, e1ok_R), O_rule=S2.guard_rec(REC_r, lay, e1ok_O),
                                 O_fixed=S2.guard_rec(REC_f, lay, e1ok_O))
        o['levels'] = dict(Rm=FX.lvx(XB_m['on'], {c: lay == c for c in XR.LAY}), O_rule=FX.lvx(XB_r['on'], {c: lay == c for c in XR.LAY}),
                           O_fixed=FX.lvx(XB_f['on'], {c: lay == c for c in XR.LAY}), off=FX.lvx(XB_m['off'], {c: lay == c for c in XR.LAY}))
        res[cn] = o
    rep['C'] = res
    rep['guard_counts_base'] = S2.guard_rec(REC_B, lay, e1ok_O)
    rep['identity'] = '137 の NPX+守り (相手 O) が s1/res.pkl と全分子一致、R-fz の相手 R_m が fz.json の vs_base と 1e-4 で一致'
    rep['note_counts'] = 'overwrite = C の 1 位が正解 ∧ 発火、rescue = C の 1 位が誤り ∧ 発火 ∧ 相手の 1 位が正解 (C 10 本の平均)'
    json.dump(rep, open(PJ, 'w'), indent=1, ensure_ascii=False, default=FX.FA._j)
    FX.log('書いた', PJ)


if __name__ == '__main__':
    main()
