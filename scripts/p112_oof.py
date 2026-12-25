"""PROP-112 段 1b (R2・H2): 9c′ の設定 (w0.15_k1_c1no + B 行の mass_ppm を今の行の分布へ揃える) の OOF の Δc23 を、
fad5cbb0 の同じ設定 (p111-rule-amend2 の tune_values_c1no、Δc23 −0.0053) と同じ作りで出す。.venv (CPU)。
fold・格子の学習・採点は p111_tune.py (入れ子でない 5 fold、seed 111 の割り、δ′ の params・seed 0-3) をそのまま import して使い、
違いは B の draw 0 の行の mass_ppm を p112_train9c.py と同じ写し方 (全 B・全今の行の正解の ppm の分位点) で揃えることだけ。
Δc23 = 今の行の c2・c3 の group の rr_group (窓の中の点の順の最初の正例の逆数、60 位まで) の、w = 0 (p111 の OOF w0_c1no) との差。
fad5cbb0 側も p111 の OOF (w0.15_k1_c1no) から同じ関数で計算し直す (−0.0053 の再現 = 配線の確認)。
ΔB は揃えた B の行で点をつけた記述 (test では B 型の問いの ppm は揃わないので参考)。
出力: experiments/evidence/p112-s1-harm/oof.json、OOF は data/processed/p112/oof/ (git 外)
usage: CASMI_MAX_WORKERS=30 scripts/run_limited.sh --cores 30 .venv/bin/python scripts/p112_oof.py
"""
import json, multiprocessing as mp, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_tune as TU  # noqa: E402
import p111_ppm as PP  # noqa: E402

P111OOF = os.path.join(SC.P111, 'tune/oof')
OUT = os.path.join(SC.MAIN, 'processed/p112/oof')
EV = os.path.join(ROOT, 'experiments/evidence/p112-s1-harm')
CFG = dict(name='w0.15_k1_c1no', w=0.15, k=1, drop=False)
FAD_REG = -0.0053; MARGIN = 0.003


def main():
    G = TU.load()
    feats = G['feats']; jp, jr = feats.index('mass_ppm'), feats.index('mass_ppm_rank')
    X, y, st = G['X'], G['y'], G['st']
    cur = np.array([float(X[st[i] + np.flatnonzero(y[st[i]:st[i + 1]] > 0)[0], jp]) if y[st[i]:st[i + 1]].any() else np.nan
                    for i in range(len(st) - 1)])
    B0 = G['B'][0]
    bppm = PP.true_ppm_rows([it[1] for it in B0], [it[2] for it in B0], jp)
    bmap = PP.qmap(bppm, bppm, cur)
    G['B'][0] = [(m, PP.shift_window(M, jp, jr, np.float32(bmap[i] - bppm[i])), yy, f, b) for i, (m, M, yy, f, b) in enumerate(B0)]
    print(f'[p112 oof] B draw0 {len(B0)} 問いの ppm を揃えた (|中央値| {np.nanmedian(np.abs(bppm)):.3f} → {np.nanmedian(np.abs(bmap)):.3f})', flush=True)
    TU.OOF = OUT; os.makedirs(OUT, exist_ok=True)
    nj = 5; nth = max(1, int(os.environ.get('CASMI_MAX_WORKERS', '30')) // nj)
    with mp.get_context('fork').Pool(nj) as P:
        outs = list(P.imap_unordered(TU.job, [(CFG, f, nth) for f in range(TU.NFOLD)]))
    import pickle
    gcls, keys = G['gcls'], G['keys']
    mids = np.array([k[0] for k in keys])

    def cur_rr(path_fmt):
        r = np.full(len(keys), np.nan)
        for f in range(TU.NFOLD):
            o = pickle.load(open(path_fmt.format(f=f), 'rb'))
            for gi, s in o['cur'].items():
                r[gi] = TU.rr_group(s, y[st[gi]:st[gi + 1]])
        assert np.isfinite(r).all()
        return r
    base = cur_rr(os.path.join(P111OOF, 'w0_c1no_f{f}.pkl'))
    fad = cur_rr(os.path.join(P111OOF, CFG['name'] + '_f{f}.pkl'))
    c9 = cur_rr(os.path.join(OUT, CFG['name'] + '_f{f}.pkl'))
    c23 = np.isin(gcls, ['c2', 'c3'])
    res = dict(cfg=CFG, n_c23=int(c23.sum()), oof_dir=OUT, note='入れ子でない 5 fold の OOF (p111-rule-amend2 の tune_values と同じ作り)')
    for k, v in dict(fad=fad, c9=c9).items():
        for cls, msk in dict(c23=c23, c1=gcls == 'c1').items():
            d = (v - base)[msk]
            res[f'd{cls}_{k}'] = dict(mean=round(float(d.mean()), 4), ci=TU.ci(TU.boot_samples(d, mids[msk])))
    d = (c9 - fad)[c23]
    res['dc23_c9_minus_fad'] = dict(mean=round(float(d.mean()), 4), ci=TU.ci(TU.boot_samples(d, mids[c23])))
    res['fad_reproduces_registered'] = bool(abs(res['dc23_fad']['mean'] - FAD_REG) < 0.0006)
    line = FAD_REG - MARGIN
    res['H2'] = dict(line=round(line, 4), value=res['dc23_c9']['mean'], pass_=bool(res['dc23_c9']['mean'] >= line))
    # 記述: 揃えた B の draw 0 の ΔB (B の OOF 点は揃えた行の上)
    try:
        import pandas as pd
        mk = SC.mk_factory(); pop = SC.pop_v1(); d0 = SC.feats111('mm2b_k0')
        truth = pd.read_parquet(os.path.join(SC.P111, 'panels/mm2b_k0/truth.parquet')); tk = dict(zip(truth.molecule_id.astype(str), truth.key))
        rb = {}
        for nm, fmt in dict(base=os.path.join(P111OOF, 'w0_c1no_f{f}.pkl'), fad=os.path.join(P111OOF, CFG['name'] + '_f{f}.pkl'),
                            c9=os.path.join(OUT, CFG['name'] + '_f{f}.pkl')).items():
            rb[nm] = {}
            for f in range(TU.NFOLD):
                for m, s in pickle.load(open(fmt.format(f=f), 'rb'))['B'].items():
                    r = d0['mol'][m]; idx, _, _ = SC.order_list(s, r, pop)
                    rb[nm][m] = SC.rr([r['smiles'][i] for i in idx], tk[m], mk, 60)
        ms = sorted(rb['base'])
        res['dB_desc'] = {k: round(float(np.mean([rb[k][m] - rb['base'][m] for m in ms])), 4) for k in ('fad', 'c9')}
    except Exception as e:  # noqa: BLE001 — 記述
        res['dB_desc'] = dict(error=repr(e)[:300])
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, 'oof.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p112 oof]', json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
