"""PROP-133 段 0: GPU の短い試し (scripts/p133/k6_chain.sh) の照らしと秒 (.venv_fwd、CPU)。

  (a) GL/ICE の代わりの照らし: lane k6ev (EV1 の 6 分子を hx と同じ経路で) の点 と p134/glice/ev1/c01 の点を (分子, SMILES) で突き合わせる
      線 = p119_add.control と同じ (|差| の中央 < 1e-4 かつ |差| > 1e-3 の割合 ≤ 5%) と、点の付いた (分子, SMILES) の集合が同じ
  (b) K1 の hinj の分: hinj --set h --chunk 0/6 --limit 5 --tag k1 の rec と p134/hfeat/h_up1/c0of6.pkl の同じ問いの rec (M・ok・key・pid)
      線 = ビット一致 (NaN の位置も)。崩れたら最大の差と列を出す
  (c) K6: GL/ICE の秒 (k6ev 424 候補・k6hx 1,521 候補の 2 点で 固定 + 率 × 候補) と hinj の秒 (問いごとの secs、setup)
      → hx の全部 (GL/ICE 744,713 候補・25 chunk、hinj 9,701 問い) の GPU 時間の見込み
→ experiments/evidence/p133-s0/k6/check.json
"""
import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
P = os.path.join(PR, 'p133')
EV = os.path.join(ROOT, 'experiments/evidence/p133-s0/k6')
N_CAND_HX, N_CH_GL, N_Q_HX = 744713, 25, 9701


def _j(p):
    return json.load(open(p))


def glice_cmp():
    out = {}
    a, b = os.path.join(P, 'glice/k6ev/c00'), os.path.join(PR, 'p134/glice/ev1/c01')
    for nm in ('gl', 'ice'):
        A, B = _j(os.path.join(a, f'{nm}_out.json')), _j(os.path.join(b, f'{nm}_out.json'))
        ka = {(m, s) for m, d in A.items() for s in d}
        kb = {(m, s) for m in A for s in B.get(m, {})}
        com = sorted(ka & kb)
        d = np.array([abs(A[m][s] - B[m][s]) for m, s in com], float)
        out[nm] = dict(n_new=len(ka), n_ref=len(kb), n_common=len(com), only_new=len(ka - kb), only_ref=len(kb - ka),
                       exact=int((d == 0).sum()), median_abs=float(np.median(d)) if len(d) else None, frac_off=float((d > 1e-3).mean()) if len(d) else None,
                       max_abs=float(d.max()) if len(d) else None)
        out[nm]['ok'] = bool(len(com) and ka == kb and out[nm]['median_abs'] < 1e-4 and out[nm]['frac_off'] <= 0.05)
    return out


def _eq(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return False, None
    if x.dtype.kind == 'f':
        nx, ny = np.isnan(x), np.isnan(y)
        if not (nx == ny).all():
            return False, None
        dd = np.abs(np.where(nx, 0, x) - np.where(ny, 0, y))
        return bool((dd == 0).all()), float(dd.max()) if dd.size else 0.0
    return bool((x == y).all()), None


def hinj_cmp():
    new = pickle.load(open(os.path.join(P, 'k6/hfeat/h_up1_k1/c0of6.pkl'), 'rb'))
    ref = pickle.load(open(os.path.join(PR, 'p134/hfeat/h_up1/c0of6.pkl'), 'rb'))
    assert new['meta']['cols'] == ref['meta']['cols'], '列が違う'
    cols = new['meta']['cols']
    rows = {}
    for q, r in new['rec'].items():
        s = ref['rec'][q]
        e = {}
        for f in ('M', 'ok', 'pid', 'train_sid'):
            e[f] = _eq(r[f], s[f])
        e['key'] = (list(r['key']) == list(s['key']), None)
        rec = dict(eq={k: v[0] for k, v in e.items()}, M_max_abs=e['M'][1])
        if not e['M'][0] and np.asarray(r['M']).shape == np.asarray(s['M']).shape:
            dd = np.nan_to_num(np.abs(np.asarray(r['M'], float) - np.asarray(s['M'], float)), nan=np.inf)
            bad = np.where(dd.max(0) > 0)[0]
            rec['cols_off'] = [cols[i] for i in bad[:10]]
            rec['n_cols_off'] = int(len(bad))
        rows[q] = rec
    allok = all(all(v['eq'].values()) for v in rows.values())
    return dict(n=len(rows), bit_equal=allok, rows=rows, new_cnt=new['meta']['cnt'], ref_cnt_note='ref は c0of6 の全問い', new_setup_s=new['meta']['setup_s'],
                new_run_s=new['meta']['run_s'])


def timing():
    g = {}
    for s in ('k6ev', 'k6hx'):
        c = _j(os.path.join(P, f'glice/{s}/c00/control.json'))
        g[s] = dict(cand=int((c['need_gl'] + c['need_ice']) / 2), mols=c['mols'], run_s=c['run_s'], scored_gl=c['scored_gl'], scored_ice=c['scored_ice'])
    (x1, y1), (x2, y2) = [(g[s]['cand'], g[s]['run_s']) for s in ('k6ev', 'k6hx')]
    rate = (y2 - y1) / (x2 - x1); fixed = y1 - rate * x1
    gl_h = (rate * N_CAND_HX + fixed * N_CH_GL) / 3600
    hx = pickle.load(open(os.path.join(P, 'k6/hfeat/hx_up1_k6/c0of1.pkl'), 'rb'))
    M = pd.read_parquet(os.path.join(P, 'hx/panel/meta.parquet')); M['molecule_id'] = M.molecule_id.astype(str)
    kind = dict(zip(M.molecule_id, M.kind))
    sec = pd.DataFrame([(q, kind[q], r['secs'], len(r['key'])) for q, r in hx['rec'].items()], columns=['q', 'kind', 'secs', 'n'])
    per_q = float(sec.secs.mean())
    run_per_q = hx['meta']['run_s'] / max(1, hx['meta']['n_jobs'])
    # 全体の kind の構成で重み付けした問いあたりの秒
    w = M.kind.value_counts(normalize=True)
    per_q_w = float(sum(w[k] * sec[sec.kind == k].secs.mean() for k in w.index if (sec.kind == k).any()))
    n_ch_hinj = 24
    hj_h = (max(run_per_q, per_q_w) * N_Q_HX + hx['meta']['setup_s'] * n_ch_hinj) / 3600
    return dict(glice=dict(by_lane=g, rate_s_per_cand=rate, fixed_s=fixed, est_h=gl_h, plan_est_h=25.86, plan_rate=0.125),
                hinj=dict(n_jobs=hx['meta']['n_jobs'], setup_s=hx['meta']['setup_s'], run_s=hx['meta']['run_s'], per_q_secs_mean=per_q, run_per_q=run_per_q,
                          per_q_by_kind=sec.groupby('kind').secs.mean().round(2).to_dict(), per_q_weighted=per_q_w, cnt=hx['meta']['cnt'],
                          n_chunks_assumed=n_ch_hinj, est_h=hj_h),
                total_h=gl_h + hj_h, cap_h=40)


def main():
    os.makedirs(EV, exist_ok=True)
    rep = dict(prop='PROP-133', stage='段 0 GPU の短い試し (GL/ICE の代わりの照らし・K1 の hinj・K6)')
    rep['glice_ev1'] = glice_cmp(); print('[k6] glice_ev1', json.dumps(rep['glice_ev1']), flush=True)
    rep['hinj_h'] = hinj_cmp(); print('[k6] hinj_h bit_equal', rep['hinj_h']['bit_equal'], json.dumps({q: v['eq'] for q, v in rep['hinj_h']['rows'].items()}), flush=True)
    rep['k6'] = timing(); print('[k6] timing', json.dumps(rep['k6'], default=float), flush=True)
    json.dump(rep, open(os.path.join(EV, 'check.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    return 0


if __name__ == '__main__':
    sys.exit(main())
