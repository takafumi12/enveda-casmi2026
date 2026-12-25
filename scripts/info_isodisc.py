"""info-isodisc: 異性体 (正解と同じ組成・key 違い) に 1 位を取られた分子で、既存の点 (GL・ICE・GL2・fragnet・fraggap) が正解と異性体を
見分けているかを数える (記述、線にしない。c1030-A = cross-encoder c1029-XS の gate 0)。事前の登録は docs/analysis/isomer-discrimination.md §0。

case (腕 × panel、保存物だけ、engine は回さない):
  Dp_mm2a  : δ′ base (v4 の提出版の再走 = PROP-111 judge の runs/base/mm2a_{0,1,2})。e1 = p111 の capture の BASE (60 本)、post = submission.csv、
             GL/ICE/GL2 = 各 run の gl_work・ice_work・gl_work2、fragnet = capture の行列 M の fragnet__fn_score
  New_mm2a : δ′ + v5 の ranker (PROP-111 の新、runs/new/mm2a_*)。post だけ (e1 は capture に無い)
  Dp_mb32  : δ′ の MB116 非ペプチド 32 (info_dprime_gap.load_Dp の再生の段)、GL/ICE = p104/t0/mb116 の run
  P_mb32   : 本線 p097 の同じ 32 (load_P の再生の段)、GL/ICE = p097/inputs/mb116.pkl
  P_mm2a   : 本線の MM2-A の e1 だけ (p110 の capture)。GL/ICE は Dp_mm2a の run の点 (点は腕によらない、付いた候補だけ)
fraggap = 公開 MetFrag-lite (frag_rescore.score_molecule、NB と同じ既定 cfg、spectrum ≤16 本) をこの script で計算 (NB では GL・ICE の無い分子だけに使う)。
反実仮想 cf_X: post の 25 本で正解と同じ組成の群を、点 X が付いた ≥2 個の中で X の降順に同じ位置へ並べ直す (付かない候補は動かさない)。
出力: experiments/evidence/info-isodisc/isodisc.json (集計だけ) / data/processed/info_isodisc/per_event.parquet (git 外)
usage: CASMI_MAX_WORKERS=16 CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv/bin/python scripts/info_isodisc.py
"""
import json, math, os, pickle, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import p085_score as S85  # noqa: E402
import info_dprime_gap as G  # noqa: E402

PR = G.PR
RUNS = os.path.join(PR, 'p111/judge/runs')
OUT_EV = os.path.join(ROOT, 'experiments/evidence/info-isodisc')
OUT_PM = os.path.join(PR, 'info_isodisc')
SRC = ('GL', 'ICE', 'GL2', 'FN', 'FG')
sys.path.insert(0, os.path.join(RUNS, 'base/mm2a_0/kroot/kaggle/working'))
import frag_rescore  # noqa: E402


def wk(arm, lane):
    return os.path.join(RUNS, arm, lane, 'kroot/kaggle/working')


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def scores_from_runs(arm, lanes):
    o = {x: {} for x in ('GL', 'ICE', 'GL2')}
    for ln in lanes:
        w = wk(arm, ln)
        for x, f in (('GL', 'gl_work/gl_out.json'), ('ICE', 'ice_work/ice_out.json'), ('GL2', 'gl_work2/gl_out.json')):
            o[x].update({str(m): v for m, v in jl(os.path.join(w, f)).items()})
    assert o['GL'] and o['ICE'], (arm, lanes)
    return o


def post_from_runs(arm, lanes):
    o = {}
    for ln in lanes:
        s = pd.read_csv(os.path.join(wk(arm, ln), 'submission.csv'))
        o.update({str(m): S85.toks(x) for m, x in zip(s.molecule_id, s.smiles)})
    assert o, arm
    return o


def feats(path):
    d = pickle.load(open(path, 'rb'))
    e1 = {str(m): list(v['smis'])[:60] for m, v in d['BASE'].items()}
    fn = {}
    if 'fragnet__fn_score' in d.get('cols', []):
        j = d['cols'].index('fragnet__fn_score')
        for m, r in d['mol'].items():
            keep = set(e1.get(str(m), []))
            fn[str(m)] = {s: float(r['M'][i, j]) for i, s in enumerate(r['smiles']) if s in keep and np.isfinite(r['M'][i, j])}
    assert e1, path
    return e1, fn


def spectra_from(te):
    o = defaultdict(list)
    for r in te.itertuples():
        o[str(r.molecule_id)].append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                          adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1))
    return {m: v[:16] for m, v in o.items()}


def mb32_ids():
    I6 = pd.read_parquet(os.path.join(PR, 'p103/s3/i6_per_molecule.parquet'))
    k = sorted(set(I6[(I6.panel == 'mb116') & ~I6.pep.astype(bool)].molecule_id.astype(str)))
    assert len(k) == 32
    return k


def load_cases():
    T = S85.truth_tables()
    t = pd.read_parquet(os.path.join(PR, 'p110/panels/mm2a/truth.parquet'))
    T.update({str(m): (k, s) for m, k, s in zip(t.molecule_id, t.key, t.smiles)})
    lanes = ['mm2a_0', 'mm2a_1', 'mm2a_2']
    spec_mm = spectra_from(pd.read_parquet(os.path.join(PR, 'p110/panels/mm2a/test.parquet')))
    e1D, fnD = feats(os.path.join(PR, 'p111/e1/dprime/mm2a/kroot/kaggle/working/p111_feats.pkl'))
    e1P, _ = feats(os.path.join(PR, 'p110/e1/P/mm2a/kroot/kaggle/working/p110_feats.pkl'))
    scD = scores_from_runs('base', lanes)
    C = {}
    C['Dp_mm2a'] = dict(panel='mm2a', st={'e1': e1D, 'post': post_from_runs('base', lanes)}, sc=dict(scD, FN=fnD), spec=spec_mm)
    C['New_mm2a'] = dict(panel='mm2a', st={'post': post_from_runs('new', lanes)}, sc=dict(scores_from_runs('new', lanes), FN=fnD), spec=spec_mm)
    C['P_mm2a'] = dict(panel='mm2a', st={'e1': e1P}, sc=dict(scD), spec=spec_mm)
    ids = set(mb32_ids())
    I = pickle.load(open(os.path.join(PR, 'p097/inputs/mb116.pkl'), 'rb'))
    spec_mb = spectra_from(I['te'])
    stP, _, _ = G.load_P('mb116')
    stD, _, _ = G.load_Dp('mb116')
    kw = os.path.join(PR, 'p104/t0/mb116/kroot/kaggle/working')
    scDm = {x: {str(m): v for m, v in jl(os.path.join(kw, f)).items()}
            for x, f in (('GL', 'gl_work/gl_out.json'), ('ICE', 'ice_work/ice_out.json'), ('GL2', 'gl_work2/gl_out.json'))}
    assert scDm['GL'] and scDm['ICE']
    sub = lambda st: {s: {m: v for m, v in d.items() if m in ids} for s, d in st.items()}
    C['Dp_mb32'] = dict(panel='mb32', st=sub(stD), sc=scDm, spec=spec_mb)
    C['P_mb32'] = dict(panel='mb32', st=sub(stP), sc={x: {str(m): v for m, v in I[x].items()} for x in ('GL', 'ICE', 'GL2')}, spec=spec_mb)
    for n, c in C.items():
        last = list(c['st'])[-1]
        c['mids'] = sorted(m for m in c['st'][last] if m in T)
        assert c['mids'], n
    return C, T


def keymap(Rk, d):
    """{smiles: score} → {key: score} (key の付いた文字列だけ、同じ key は最初の有限値)"""
    o = {}
    for s, v in (d or {}).items():
        k = Rk.K.get(s)
        if k is None or v is None or not (isinstance(v, (int, float)) and math.isfinite(v)):
            continue
        o.setdefault(k, float(v))
    return o


def wilson(k, n):
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


FGC = {}


def fraggap(mid, smis, spec):
    need = [s for s in smis if (mid, s) not in FGC]
    if need and spec:
        try:
            v = frag_rescore.score_molecule(spec, need, cache=FGC.setdefault('_cache', {}))
        except Exception as ex:   # 落ちた分子は欠けとして数える (黙って 0 にしない)
            print('fraggap failed', mid, repr(ex)); v = [None] * len(need)
        for s, x in zip(need, v):
            FGC[(mid, s)] = x
    return {s: FGC.get((mid, s)) for s in smis}


def run_case(name, c, T):
    st, mids = c['st'], c['mids']
    lists = []
    for s, d in st.items():
        lists += [(m, d.get(m, [])) for m in mids]
    # 点の付いた文字列も同じ Ranker で key を付ける (組成が正解と同じか、union の中で重なるもの)
    for m in mids:
        u = list(st[list(st)[-1]].get(m, []))
        for x in SRC:
            u += list((c['sc'].get(x, {}).get(m) or {}).keys())
        lists.append((m, list(dict.fromkeys(u))))
    Rk = S85.Ranker(lists, T)
    rows, cf = [], {x: [] for x in SRC}
    for m in mids:
        tk, ts = T[m]; tc = Rk.C.get(ts)
        ksc = {x: keymap(Rk, c['sc'].get(x, {}).get(m)) for x in SRC if x != 'FG'}
        smi_of = {}
        for s, d in st.items():
            for q in d.get(m, []):
                k = Rk.K.get(q)
                if k is not None:
                    smi_of.setdefault(k, q)
        smi_of.setdefault(tk, ts)
        rk = {s: Rk.rank(m, st[s].get(m, []), n=60 if s == 'e1' else 25) for s in st}
        # 正解と同じ組成の群 (post の 25 本、なければ最後の段)
        last = 'post' if 'post' in st else list(st)[-1]
        r_last, keys_last = rk[last]
        grp = [k for k in keys_last if not k.startswith('~') and Rk.C.get(smi_of.get(k, '')) == tc]
        fgs = fraggap(m, [smi_of[k] for k in grp if k in smi_of] + [ts], c['spec'].get(m)) if grp else {}
        ksc['FG'] = {k: fgs.get(smi_of.get(k)) for k in grp if fgs.get(smi_of.get(k)) is not None}
        # 反実仮想 (群の中で点 X だけで並べ直す)
        for x in SRC:
            new = r_last
            if r_last is not None and tk in grp:
                pos = [i for i, k in enumerate(keys_last) if k in grp and k in ksc[x]]
                if len(pos) >= 2 and tk in [keys_last[i] for i in pos]:
                    mem = sorted([keys_last[i] for i in pos], key=lambda k: -ksc[x][k])   # sorted は安定 (同点は今の順)
                    new = pos[mem.index(tk)] + 1
            cf[x].append((S85.rr(r_last), S85.rr(new)))
        for s in st:
            r, keys = rk[s]
            top = next((k for k in keys if k is not None), None)
            if r == 1 or top is None or top.startswith('~') or Rk.C.get(smi_of.get(top, '')) != tc or top == tk:
                continue
            row = dict(case=name, panel=c['panel'], molecule_id=m, stage=s, r_truth=r if r else 0, iso_key=top, iso_smiles=smi_of.get(top))
            if 'FG' not in ksc or top not in ksc['FG'] or tk not in ksc['FG']:
                f2 = fraggap(m, [ts, smi_of.get(top, '')], c['spec'].get(m))
                ksc['FG'] = dict(ksc.get('FG', {}))
                for k, q in ((tk, ts), (top, smi_of.get(top, ''))):
                    if f2.get(q) is not None:
                        ksc['FG'].setdefault(k, f2[q])
            for x in SRC:
                a, b = ksc[x].get(tk), ksc[x].get(top)
                row[f'{x}_t'], row[f'{x}_i'] = a, b
                row[f'{x}_cmp'] = 'miss_t' if a is None and b is not None else 'miss_i' if b is None and a is not None else 'miss_both' if a is None else \
                    'gt' if a > b + 1e-12 else 'lt' if a < b - 1e-12 else 'tie'
            # どの段で異性体が正解の上に来たか (段の順に、最後に上に来た段)
            dec = None
            for s2 in st:
                r2, k2 = rk[s2]
                above = top in k2 and (r2 is None or k2.index(top) < r2 - 1)
                if above and (dec is None or not prev_above):
                    dec = s2
                prev_above = above
                if s2 == s:
                    break
            row['decided'] = dec if (dec != 'e1' or rk['e1'][0] is not None) else 'e1_pool'
            row['grp_n_post'] = len(grp)
            row['post_r'] = rk[last][0] or 0
            rows.append(row)
    return rows, cf, len(mids)


def summarize(name, rows, cf, n_mol, has_stages):
    out = dict(n_mol=n_mol)
    R = pd.DataFrame(rows)
    for s in has_stages:
        x = R[R.stage == s] if len(R) else R
        o = dict(n_event=int(len(x)), rr_lost=round(float((1 - 1 / x.r_truth.where(x.r_truth > 0)).fillna(1).sum()), 2) if len(x) else 0.0)
        for src in SRC:
            cnt = Counter(x[f'{src}_cmp']) if len(x) else Counter()
            nb = cnt['gt'] + cnt['lt'] + cnt['tie']
            o[src] = dict(both=nb, gt=cnt['gt'], lt=cnt['lt'], tie=cnt['tie'], miss_t=cnt['miss_t'], miss_i=cnt['miss_i'], miss_both=cnt['miss_both'],
                          frac_gt=round(cnt['gt'] / nb, 3) if nb else None, ci=wilson(cnt['gt'], nb))
        if len(x):
            any_gt = x[[f'{q}_cmp' for q in SRC]].eq('gt').any(axis=1)
            gl_gt = x['GL_cmp'].eq('gt')
            gain = (1 - 1 / x.r_truth.where(x.r_truth > 0)).fillna(1)
            o['decided'] = dict(Counter(x.decided))
            o['some_src_gt'] = dict(n=int(any_gt.sum()), rr_upper=round(float(gain[any_gt].sum()), 2), per_mol=round(float(gain[any_gt].sum()) / n_mol, 4))
            o['no_src_gt'] = dict(n=int((~any_gt).sum()), rr_upper=round(float(gain[~any_gt].sum()), 2), per_mol=round(float(gain[~any_gt].sum()) / n_mol, 4),
                                  all_cover_lt=int(x[[f'{q}_cmp' for q in ('GL', 'ICE', 'FG')]].isin(['lt', 'tie']).all(axis=1).sum()))
            o['gl_gt'] = dict(n=int(gl_gt.sum()), grp2=int((gl_gt & (x.grp_n_post == 2)).sum()), rr_upper=round(float(gain[gl_gt].sum()), 2))
            if s != 'post' and 'post' in has_stages:
                o['fixed_at_post'] = int((x.post_r == 1).sum())
        out[s] = o
    rng = np.random.default_rng(0)
    out['cf'] = {}
    for src, v in cf.items():
        a = np.array(v, float); d = a[:, 1] - a[:, 0]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out['cf'][src] = dict(d_mrr=round(float(d.mean()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                              n_gain=int((d > 1e-12).sum()), n_loss=int((d < -1e-12).sum()), base_mrr=round(float(a[:, 0].mean()), 4))
    return out


def main():
    os.makedirs(OUT_EV, exist_ok=True); os.makedirs(OUT_PM, exist_ok=True)
    C, T = load_cases()
    res, allrows = {}, []
    for name, c in C.items():
        rows, cf, n = run_case(name, c, T)
        res[name] = summarize(name, rows, cf, n, list(c['st']))
        allrows += rows
        print(name, json.dumps({s: dict(n=res[name][s]['n_event'], GL=res[name][s]['GL']) for s in c['st']}, ensure_ascii=False), flush=True)
    P = pd.DataFrame(allrows)
    P.to_parquet(os.path.join(OUT_PM, 'per_event.parquet'), index=False)
    res['_meta'] = dict(cases=list(C), src=list(SRC), note='post の事象は c19 の GL の並べ替えの後 (主の量は下向きに偏る)。cf は post の群の中だけ')
    json.dump(res, open(os.path.join(OUT_EV, 'isodisc.json'), 'w'), ensure_ascii=False, indent=1)
    print('info-isodisc DONE')


if __name__ == '__main__':
    main()
