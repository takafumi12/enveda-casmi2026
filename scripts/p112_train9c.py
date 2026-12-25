"""PROP-112 段 0 (R5): 9c0840a8 (PROP-111 p111-ppm (i-b) の ppm を揃えた ranker) を「学習だけの経路」で作り直す。.venv (CPU)。
入力は今の行 (δ′ の ranker p2nodv_s11 の学習行 = P2 s11 の行、6,694 group) と B 行 (MM2-B の draw 0、data/processed/p111/rows/mm2b_k0.pkl) だけ。
A・tims300・jnp_c1 は読まない (p111_ppm.py --stage ppm は学習の前に分布の記述のためにそれらを読む、ここではその部分を外した)。
  1. 今の行の各 group の正解の候補の mass_ppm (符号つき) の分布 cur と、B 行の正解の mass_ppm の分布 bppm を取る
  2. B 行の各問いで、正解の ppm を分位点で cur の分布へ写し、その差 δ を窓の全候補の mass_ppm に足す (mass_ppm_rank は |ppm'| の順で割り直し)
  3. 今の行 (重み 1) + 揃えた B 行 (重み c = 0.15 × 6,694 / n_B) で、δ′ の params・500 round・seed 0-3 の LambdaRank を学ぶ
出力: --out (既定 data/processed/p112/train9c_ranker.pkl、features・boosters だけ)。--check で 9c0840a8 と booster の文字列・A の capture の点を照合
usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p112_train9c.py [--check]
"""
import argparse, hashlib, json, os, pickle, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'src'))
import p111_score as SC  # noqa: E402
import p111_train as TR  # noqa: E402
import p111_ppm as PP  # noqa: E402  (qmap・shift_window・true_ppm_rows の関数だけ使う)

W, SEEDS = 0.15, (0, 1, 2, 3)
NTH = int(os.environ.get('CASMI_MAX_WORKERS', '16'))
REF9C = os.path.join(SC.P111, 'judge/ppm_aligned_ranker.pkl')
EV = os.path.join(ROOT, 'experiments/evidence/p112-rule')


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build():
    feats, params, rounds = TR.rk_meta()
    params = dict(params, num_threads=NTH)
    jp, jr = feats.index('mass_ppm'), feats.index('mass_ppm_rank')
    X, y, g, keys = TR.cur_rows(feats)
    gs = TR.gsizes(g); st = np.r_[0, np.cumsum(gs)]
    cur = np.array([float(X[st[i] + np.flatnonzero(y[st[i]:st[i + 1]] > 0)[0], jp]) if y[st[i]:st[i + 1]].any() else np.nan
                    for i in range(len(gs))])
    rec = pickle.load(open(os.path.join(TR.ROWS, 'mm2b_k0.pkl'), 'rb'))
    assert rec['feats'] == feats
    Bi = [(m, r) for m, r in sorted(rec['rec'].items()) if r['M'] is not None]
    nB, nC = len(Bi), len(gs)
    assert nB >= 1000 and nC == 6694, (nB, nC)
    bppm = PP.true_ppm_rows([r['M'] for _, r in Bi], [r['y'] for _, r in Bi], jp)
    bmap = PP.qmap(bppm, bppm, cur)
    MB = [PP.shift_window(r['M'], jp, jr, np.float32(bmap[i] - bppm[i])) for i, (_, r) in enumerate(Bi)]
    c = W * nC / nB
    Xt = np.ascontiguousarray(np.concatenate([X] + MB), dtype=np.float32)
    yt = np.concatenate([y.astype(np.float32)] + [r['y'].astype(np.float32) for _, r in Bi])
    gt = np.concatenate([gs, np.array([len(r['y']) for _, r in Bi])])
    wt = np.concatenate([np.ones(len(y), np.float32), np.full(len(yt) - len(y), c, np.float32)])
    print(f'[p112 train9c] 今の行 {nC} group・{len(y)} 行 + 揃えた B {nB} 問い・{len(yt) - len(y)} 行、c {c:.4f}、num_threads {NTH}', flush=True)
    t0 = time.time()
    _, bs = TR.fit(Xt, yt, gt, feats, params, rounds, SEEDS, w=wt)
    meta = dict(n_cur=nC, n_cur_rows=int(len(y)), n_B=nB, n_B_rows=int(len(yt) - len(y)), c=round(c, 6), rounds=rounds, seeds=list(SEEDS),
                num_threads=NTH, secs=round(time.time() - t0), true_ppm_abs_median_cur=round(float(np.nanmedian(np.abs(cur))), 3),
                true_ppm_abs_median_B=round(float(np.nanmedian(np.abs(bppm))), 3), true_ppm_abs_median_B_aligned=round(float(np.nanmedian(np.abs(bmap))), 3))
    return feats, bs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(SC.MAIN, 'processed/p112/train9c_ranker.pkl'))
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    feats, bs, meta = build()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump(dict(features=feats, boosters=[b.model_to_string() for b in bs]), open(a.out, 'wb'), protocol=4)
    meta['out'] = a.out; meta['out_sha'] = fsha(a.out)
    if a.check:
        ref = pickle.load(open(REF9C, 'rb'))
        meta['ref'] = REF9C; meta['ref_sha'] = fsha(REF9C)
        meta['booster_str_equal'] = [s == b.model_to_string() for s, b in zip(ref['boosters'], bs)]
        d = SC.feats111('mm2a')
        rk_ref = SC.ranker(REF9C); rk_new = (feats, bs)
        mx = max(float(np.max(np.abs(SC.predict(r['M'], d['cols'], rk_ref) - SC.predict(r['M'], d['cols'], rk_new)))) for r in d['mol'].values())
        meta['A_capture_max_abs_diff'] = mx
        meta['A_capture_n_mol'] = len(d['mol'])
        meta['reproduced'] = bool(mx == 0.0)
        os.makedirs(EV, exist_ok=True)
        json.dump(meta, open(os.path.join(EV, 'train9c.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p112 train9c]', json.dumps(meta, ensure_ascii=False), flush=True)
    if a.check:
        assert meta['reproduced'], '学習だけの経路で 9c0840a8 の点を再現しない'


if __name__ == '__main__':
    main()
