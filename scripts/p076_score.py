"""PROP-076 stage score (.venv = 公式 rdkit 2026.3.3、casmi.metric の key)。scripts/p076_funnel.py --stage score から呼ぶ。

段ごとの正解の順位 (list を metric key で重複除去して順を保った位置。最終だけ公式と同じ dedupe_candidates(…, 25)):
  engine 1: 窓 (v2 pool の ±10 ppm、空なら 30 ppm = Engine.candidates と同じ。重原子の組成で絞ってから metric key) / base60 (知名度の後の 60 本。
            知名度の前の順は保存物に無い) / base25 (cell 15 で 25 本に切った後)
  engine 2: 窓 (pool = COCONUT ∪ 新 BIO ∪ train に metric key で在る (p071 の db_truth) かつ 正解の質量が target ±10 ppm) / 40 本
  PubChem (E180 だけ。MB116 の正解は全部 pool の中で、PubChem の list から構造上除かれる): 窓・段 1 (5,000 本 ∪ 知名度 200 本)・段 2 の位置は
            p076_pcdiag (GPU の logits、list 25 本は保存物と全分子一致)、25 本 / cell 15 の並べ替えの後は保存物、26-100 位は p044 の t_pc100 (保存物と同じ GPU の list)
  cell 17: 分岐 (untouched = lib_max ≥ 0.9 / gentle / aggressive / no_pc)・昇格・v4 の 25 本
  cell 19: 融合の 80 本 (f80) / 群の中の並べ替えの後 (reord80) / 25 本 (c19)、XF / rank2 / stereo 除去 (post = 最終)
割り当て: 最終 25 本に正解が無い分子 = 正解が最初に消えた段に 1.0 (候補を失った損)。最終 2-25 位の分子 = 1 − 1/r を道筋の段の差に分ける
  (順位の損: 源の list の順位 → merge の位置 → 融合 → 並べ替え → XF → rank2 → stereo 除去。各項 = 前の段の 1/r − 次の段の 1/r、負は得)。
"""
import json, os, re, sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, HERE)
OUT = os.path.join(ROOT, 'data/processed/p076/replay')
EV = os.path.join(ROOT, 'experiments/evidence/p076-funnel')
POOL = os.path.join(ROOT, 'data/processed/kaggle_assets/casmi26-p026-b420-assets/casmi26-v2-pool/pool_meta.parquet')
PCDIAG = os.path.join(ROOT, 'data/processed/p076/pcdiag_v3')
N_PANEL = {'mb116': 116, 'e180_400': 400, 'e180_rest1172': 1172}

CAND_STAGES = ['no_candidate', 'pc_pass1_5000', 'e2_top40', 'e1_top60', 'pc_top25', 'e1_cut60to25', 'pc_gate_lib', 'pc_slot5',
               'merge_base_pushed', 'fusion_top80', 'reorder_top25', 'xf_push', 'rank2_push', 'post_dedupe']
RANK_TERMS = ['e1_rank', 'pc_rank', 'c15_reorder', 'merge_pos', 'e2_rank', 'fusion', 'reorder', 'xf', 'rank2', 'post']
LABEL = {'no_candidate': 'どの窓にも無い (class 3 / 窓の外)', 'pc_pass1_5000': 'PubChem 段 1 (5,000 本 + 知名度 200 本)',
         'e2_top40': 'engine 2 の 40 本', 'e1_top60': 'engine 1 の 60 本', 'pc_top25': 'PubChem の 25 本 (段 2)',
         'e1_cut60to25': 'engine 1 の 60 → 25 本 (cell 15)', 'pc_gate_lib': 'cell 17 の門 (lib_max ≥ 0.9)', 'pc_slot5': 'cell 17 の 5 本の枠',
         'merge_base_pushed': 'cell 17 で base が枠に押し出される', 'fusion_top80': '融合の 80 本', 'reorder_top25': '群の並べ替えの後の 25 本',
         'xf_push': 'XF で 26 位へ', 'rank2_push': 'rank2 で 26 位へ', 'post_dedupe': 'stereo 除去の重複',
         'e1_rank': 'engine 1 の順位 (ranker + 知名度)', 'pc_rank': 'PubChem の順位 (段 2)', 'c15_reorder': 'cell 15 の ICE+GL の並べ替え',
         'merge_pos': 'cell 17 の位置 (枠・昇格・押し下げ)', 'e2_rank': 'engine 2 の順位', 'fusion': '融合 (RRF)', 'reorder': '群の中の GL/ICE/fraggap',
         'xf': 'XF', 'rank2': 'rank2', 'post': 'stereo 除去'}


def _heavy(formula):
    """分子式の文字列から H を除いた元素の組成 (電荷の記号は捨てる)"""
    if not isinstance(formula, str):
        return None
    d = {}
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
        if el != 'H':
            d[el] = d.get(el, 0) + (int(n) if n else 1)
    return tuple(sorted(d.items()))


def _heavy_smiles(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    d = {}
    for a in m.GetAtoms():
        if a.GetSymbol() != 'H':
            d[a.GetSymbol()] = d.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(d.items()))


def e1_window(per, truth, ex):
    """engine 1 の pool の窓に正解がいるか (metric key)。窓 = target ±10 ppm、空なら ±30 ppm (Engine.candidates)。
    in_pool_near = 窓の外でも ±0.5 Da の中に正解がいるか (質量のずれで落ちたのか、pool に無いのかを分ける)"""
    from casmi.metric import metric_key
    pm = pd.read_parquet(POOL, columns=['smiles', 'formula', 'mass'])
    mass = pm.mass.values.astype(np.float64)
    assert np.all(np.diff(mass) >= 0)
    hv = {}
    out = {}
    jobs = []
    for m, t in zip(per.molecule_id, per.target):
        th = _heavy_smiles(truth[m][1])
        if t is None or not np.isfinite(t) or th is None:
            out[m] = dict(e1_win=False, e1_near=False, e1_win_ppm=None); continue
        a = np.searchsorted(mass, t - 0.5, 'left'); b = np.searchsorted(mass, t + 0.5, 'right')
        idx = np.arange(a, b)
        sel = []
        for i in idx:
            f = pm.formula.values[i]
            if f not in hv:
                hv[f] = _heavy(f)
            if hv[f] == th:
                sel.append(i)
        jobs.append((m, t, sel))
    uniq = sorted({pm.smiles.values[i] for _, _, sel in jobs for i in sel})
    K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=64)))
    for m, t, sel in jobs:
        hit = [i for i in sel if K.get(pm.smiles.values[i]) == truth[m][0]]
        tol10, tol30 = t * 10e-6, t * 30e-6
        n10 = np.searchsorted(mass, t + tol10, 'right') - np.searchsorted(mass, t - tol10, 'left')
        tol = tol10 if n10 > 0 else tol30
        win = [i for i in hit if abs(mass[i] - t) <= tol]
        out[m] = dict(e1_win=bool(win), e1_near=bool(hit), e1_win_ppm=(float(min(abs(mass[i] - t) / t * 1e6 for i in hit)) if hit else None))
    return out


def pc_window(panel, truth, ex):
    """PubChem の窓・段 1・段 2 (p076_pcdiag、GPU の logits)。骨格の一致した行のうち metric key が正解と同じ行"""
    from casmi.metric import metric_key
    p = os.path.join(PCDIAG, f'{panel}.json')
    D = json.load(open(p))
    uniq = sorted({r['smiles'] for v in D['mol'].values() for r in v['skel']})
    K = dict(zip(uniq, ex.map(metric_key, uniq, chunksize=32)))
    out = {}
    for m, v in D['mol'].items():
        hit = [r for r in v['skel'] if K.get(r['smiles']) == truth[m][0]]
        pas = [r for r in hit if r.get('in_pass1') or r.get('in_pop200')]
        sc = [r['sc_rank'] for r in hit if r.get('sc_rank')]
        lp = [r['list_pos'] for r in hit if r.get('list_pos')]
        out[m] = dict(pc_diag=True, pc_n_window=v['diag']['n_window'], pc_win=bool(hit), pc_pass=bool(pas),
                      pc_pass1=any(r.get('in_pass1') for r in hit), pc_pop200=any(r.get('in_pop200') for r in hit),
                      pc_sc1_rank=min([r['sc1_rank'] for r in hit if r.get('sc1_rank')], default=None),
                      pc_sc_rank=min(sc, default=None), pc_listpos=min(lp, default=None),
                      pc_sc_rank_cf=min([r['sc_rank_cf'] for r in hit if r.get('sc_rank_cf')], default=None),
                      pc_in_pool=any(r.get('sk_in_pool') for r in hit), pc_n_skel=len(v['skel']), pc_n_hit=len(hit),
                      pc_cpu_list_eq=None)
    return out, D['meta']


def stage_score(panels):
    from concurrent.futures import ProcessPoolExecutor
    from casmi.metric import dedupe_candidates, metric_key, rdkit_version_ok
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from p047_analyze import is_peptide
    assert rdkit_version_ok()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    os.makedirs(EV, exist_ok=True)
    tm = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/tasks_meta.parquet'))
    sib = pd.read_parquet(os.path.join(ROOT, 'data/processed/p048/sib.parquet'))
    tm = tm[tm.panel == 'E180'].merge(sib, on='k')
    is_sib = dict(zip(tm.molecule_id.astype(str), tm.tc_max >= 0.7))
    DBT = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p071-gate0/db_truth_per_molecule.parquet'))
    in_e2pool = dict(zip(DBT.molecule_id.astype(str), DBT.in_pool_new))
    P44 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p044-g0/per_molecule.parquet'))
    t100 = dict(zip(P44.molecule_id.astype(str), P44.t_pc100))
    rows, metas = [], {}
    with ProcessPoolExecutor(workers) as ex:
        for panel in panels:
            od = os.path.join(OUT, panel)
            meta = json.load(open(os.path.join(od, 'p076_meta.json')))
            assert not any(v['n_mismatch'] for v in meta['identity_control'].values()), meta['identity_control']
            metas[panel] = meta
            V = pd.read_parquet(os.path.join(od, 'p076_variants.parquet'))
            per = pd.read_parquet(os.path.join(od, 'p076_per.parquet'))
            S = {v: dict(zip(g.molecule_id, g.smiles)) for v, g in V.groupby('variant')}
            tdir = 'mb116' if panel == 'mb116' else 'e180_all1572'
            T = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', tdir, 'truth.parquet'))
            truth = {str(m): (k, s) for m, k, s in zip(T.molecule_id, T.key, T.smiles)}
            te = pd.read_parquet(os.path.join(ROOT, 'data/processed/p033/panels', panel, 'test.parquet'))
            te['molecule_id'] = te.molecule_id.astype(str)
            has_h = set(te[(te.adduct == '[M+H]+') & (te.ionization_mode == 'positive')].molecule_id)
            mids = list(per.molecule_id)
            assert len(mids) == N_PANEL[panel] and set(mids) <= set(truth)
            # 正解の key は metric key そのもの (truth の SMILES から作り直して一致を確かめる)
            tk_chk = dict(zip(mids, ex.map(metric_key, [truth[m][1] for m in mids], chunksize=16)))
            n_tk_bad = sum(tk_chk[m] != truth[m][0] for m in mids)
            assert n_tk_bad == 0, f'{panel}: truth.key と metric_key(truth.smiles) が {n_tk_bad} 分子で違う'
            # metric key は重い (MB116 のペプチドは tautomer の正規化で 1 本数秒)。key が正解と一致しうるのは重原子の組成が同じ文字列だけ、
            # list の中で重複になりうるのは組成が同じ文字列どうしだけなので、key はその文字列にだけ付ける (順位は全部に付けたときと同じ)
            toks = {(st, m): [x for x in str(S[st].get(m, '')).split(';') if x and x != 'CCO'] for st in S for m in mids if m in S[st]}
            uniq = sorted({x for v in toks.values() for x in v})
            HV = dict(zip(uniq, ex.map(_heavy_smiles, uniq, chunksize=256)))
            th = {m: _heavy_smiles(truth[m][1]) for m in mids}
            from collections import Counter
            need = set()
            for (st, m), L in toks.items():
                c = Counter(HV[x] for x in L)
                need.update(x for x in L if HV[x] is not None and (HV[x] == th[m] or c[HV[x]] >= 2))
            for m in mids:          # merge の pcs (base の key を除く): base と PubChem の間で組成が同じ文字列
                b, q = toks.get(('base25', m), []), toks.get(('pc_c15', m), [])
                hb, hq = {HV[x] for x in b}, {HV[x] for x in q}
                need.update(x for x in q if HV[x] in hb and HV[x] is not None)
                need.update(x for x in b if HV[x] in hq and HV[x] is not None)
            need = sorted(need)
            K = dict(zip(need, ex.map(metric_key, need, chunksize=16)))
            # 最終 (post) は公式と同じ dedupe_candidates の順位にするため、正解より上の文字列には全部 key を付ける
            more = set()
            for m in mids:
                L = toks[('post', m)]
                i = next((j for j, x in enumerate(L) if K.get(x) == truth[m][0]), len(L))
                more.update(x for x in L[:i] if x not in K)
            more = sorted(more)
            K.update(dict(zip(more, ex.map(metric_key, more, chunksize=16))))
            print(f'[p076 score] {panel} tokens {len(uniq)} keyed {len(K)}', flush=True)
            E1W = e1_window(per, truth, ex)
            PCW, pcmeta = (pc_window(panel, truth, ex) if panel != 'mb116' else ({}, None))
            if pcmeta:
                metas[panel]['pcdiag'] = pcmeta
            P = per.set_index('molecule_id')

            def kk(x):
                if HV.get(x) is None:
                    return None                     # parse 不能 = metric key も None
                return K[x] if x in K else ('u', x)   # 組成が list の中で 1 本だけ = 他と重複しない

            def rk(st, m):
                if (st, m) not in toks:
                    return None
                seen, pos = set(), 0
                for x in toks[(st, m)]:
                    k = kk(x)
                    if k is None or k in seen:
                        continue
                    seen.add(k); pos += 1
                    if k == truth[m][0]:
                        return pos
                return None
            for m in mids:
                tkey, tsmi = truth[m]
                d = dict(panel=panel, molecule_id=m, has_mh=m in has_h, gate=P.at[m, 'gate'], promoted=bool(P.at[m, 'promoted']),
                         fuse_branch=P.at[m, 'fuse_branch'], lib_max=P.at[m, 'lib_max'], rel=P.at[m, 'rel'],
                         xf_moved=bool(P.at[m, 'xf_moved']), r2_changed=bool(P.at[m, 'r2_changed']))
                for st in ('base60', 'base25', 'eng', 'pc_raw', 'pc_c15', 'v4', 'f80', 'reord80', 'c19', 'xf', 'r2'):
                    d[f'r_{st}'] = rk(st, m)
                # 最終 = 公式の dedupe_candidates と同じ数え方 (stereo 除去 → key、None と重複を飛ばす)。正解より上は全部 key 済み
                Lp, seen, pos, rp = toks[('post', m)], set(), 0, None
                for x in Lp:
                    k = K.get(x) if x in K else ('u', x)
                    if k is None or k in seen:
                        continue
                    seen.add(k); pos += 1
                    if k == tkey:
                        rp = pos; break
                    if pos >= 25:
                        break
                d['r_post'] = rp
                d.update(E1W[m])
                tw = ExactMolWt(Chem.MolFromSmiles(tsmi)) if Chem.MolFromSmiles(tsmi) else None
                t = P.at[m, 'target']
                d['e2_pool'] = bool(in_e2pool.get(m, False))
                d['e2_win'] = bool(d['e2_pool'] and tw is not None and t is not None and abs(tw - t) / t * 1e6 <= 10.0)
                d['truth_ppm'] = float((tw - t) / t * 1e6) if (tw is not None and t is not None) else None
                if panel != 'mb116':
                    d.update(PCW.get(m, dict(pc_diag=False)))
                    d['t_pc100'] = t100.get(m)
                    d['sib'] = bool(is_sib.get(m, False))
                    d['pep'] = None
                else:
                    d['pep'] = bool(is_peptide(Chem.MolFromSmiles(tsmi)))
                    d['sib'] = None
                # PubChem の list で base の key を除いた順位 (merge の pcs と同じ数え方。key は metric key)
                bk = {kk(x) for x in toks.get(('base25', m), [])}
                pcs = [kk(x) for x in toks.get(('pc_c15', m), []) if kk(x) not in bk]
                d['r_pc_eff'] = pcs.index(tkey) + 1 if tkey in pcs else None
                rows.append(d)
    R = pd.DataFrame(rows)
    R = assign(R)
    R.to_parquet(os.path.join(EV, 'per_molecule.parquet'), index=False)
    res = summarize(R, metas)
    json.dump(res, open(os.path.join(EV, 'funnel.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    for p in panels:
        shutil_copy(os.path.join(OUT, p, 'p076_meta.json'), os.path.join(EV, f'replay_meta_{p}.json'))
    print_tables(res)


def shutil_copy(a, b):
    import shutil
    shutil.copyfile(a, b)


def _has(x):
    return x is not None and x == x


def assign(R):
    inv = lambda r: (1.0 / r) if (_has(r) and r > 0) else 0.0
    cand, terms = [], []
    for d in R.to_dict('records'):
        h = {k: _has(v) for k, v in d.items() if k.startswith('r_')}
        has_eng = d['fuse_branch'] != 'no_eng'
        f80 = d['r_f80'] if has_eng else d['r_v4']
        ro_has = h['r_reord80'] if has_eng else h['r_v4']
        pcw = d.get('pc_win') is True
        pcp = d.get('pc_pass') is True or _has(d.get('t_pc100')) or h['r_pc_raw']
        if h['r_post']:
            lost = None
        elif h['r_r2']:
            lost = 'post_dedupe'
        elif h['r_xf']:
            lost = 'rank2_push'
        elif h['r_c19']:
            lost = 'xf_push'
        elif ro_has:
            lost = 'reorder_top25'
        elif h['r_v4'] or (has_eng and h['r_eng']):
            lost = 'fusion_top80'
        else:
            c = []
            if h['r_base25']:
                c.append('merge_base_pushed')
            if h['r_pc_c15']:
                c.append('pc_gate_lib' if d['gate'] == 'untouched' else 'pc_slot5')
            if h['r_base60'] and not h['r_base25']:
                c.append('e1_cut60to25')
            if not h['r_pc_c15'] and pcp:
                c.append('pc_top25')
            if d['e1_win'] and not h['r_base60']:
                c.append('e1_top60')
            if d['e2_win'] and not h['r_eng']:
                c.append('e2_top40')
            if pcw and not pcp:
                c.append('pc_pass1_5000')
            order = ['merge_base_pushed', 'pc_slot5', 'pc_gate_lib', 'e1_cut60to25', 'pc_top25', 'e1_top60', 'e2_top40', 'pc_pass1_5000']
            lost = next((x for x in order if x in c), 'no_candidate')
        cand.append(lost)
        t = {k: 0.0 for k in RANK_TERMS}
        if lost is None:
            rin_v4, rin_e2 = inv(d['r_v4']), (inv(d['r_eng']) if has_eng else 0.0)
            if rin_v4 >= rin_e2:
                assert h['r_v4'], ('v4 なしで最終にいる', d['molecule_id'])
                inb = h['r_base25'] and (not h['r_pc_c15'] or inv(d['r_base25']) >= inv(d['r_pc_c15']))
                if inb:
                    t['e1_rank'] = 1 - inv(d['r_base60']); t['merge_pos'] = inv(d['r_base60']) - rin_v4
                else:
                    t['pc_rank'] = 1 - inv(d['r_pc_raw']); t['c15_reorder'] = inv(d['r_pc_raw']) - inv(d['r_pc_c15'])
                    t['merge_pos'] = inv(d['r_pc_c15']) - rin_v4
                rin = rin_v4
            else:
                t['e2_rank'] = 1 - rin_e2; rin = rin_e2
            t['fusion'] = rin - inv(f80)
            t['reorder'] = inv(f80) - inv(d['r_c19'])
            t['xf'] = inv(d['r_c19']) - inv(d['r_xf'])
            t['rank2'] = inv(d['r_xf']) - inv(d['r_r2'])
            t['post'] = inv(d['r_r2']) - inv(d['r_post'])
            assert abs(sum(t.values()) - (1 - inv(d['r_post']))) < 1e-9, d['molecule_id']
        terms.append(t)
    R = R.copy()
    R['lost_stage'] = cand
    for k in RANK_TERMS:
        R[f'rl_{k}'] = [t[k] for t in terms]
    R['rr'] = [inv(r) for r in R.r_post]
    R['loss'] = 1 - R.rr
    return R


def groups_of(R):
    E = R[R.panel != 'mb116']; M = R[R.panel == 'mb116']
    g = {'E180_1572': E, 'E180_MH': E[E.has_mh], 'E180_noMH': E[~E.has_mh], 'E180_nosib': E[E.sib == False],  # noqa: E712
         'MB116': M, 'MB116_MH': M[M.has_mh], 'MB116_noMH': M[~M.has_mh], 'MB116_nonpep': M[M.pep == False]}  # noqa: E712
    return {k: v for k, v in g.items() if len(v)}


def summarize(R, metas):
    res = dict(rule='記述 (判定に使わない)。info 型 PROP-076', identity={p: m['identity_control'] for p, m in metas.items()},
               replay={p: {k: m[k] for k in ('merge', 'xf', 'r2', 'smiles_source', 'n_base_aligned', 'n_added_scores', 'gl2_missing_cand', 'secs')}
                       for p, m in metas.items()},
               pcdiag={p: m.get('pcdiag') for p, m in metas.items() if m.get('pcdiag')}, groups={})
    for g, D in groups_of(R).items():
        n = len(D)
        x = dict(n_mol=n, mrr=float(D.rr.mean()), recall25=float(D.r_post.notna().mean()),
                 top1=int((D.r_post == 1).sum()), loss_total=float(D.loss.mean()))
        x['cand_loss'] = {s: dict(n=int((D.lost_stage == s).sum()), loss=float((D.lost_stage == s).sum() / n)) for s in CAND_STAGES}
        x['cand_loss_total'] = float(D.lost_stage.notna().sum() / n)
        x['rank_loss'] = {k: float(D[f'rl_{k}'].sum() / n) for k in RANK_TERMS}
        x['rank_loss_total'] = float(sum(x['rank_loss'].values()))
        x['rank_hist'] = {'1': int((D.r_post == 1).sum()), '2-5': int(D.r_post.between(2, 5).sum()), '6-25': int(D.r_post.between(6, 25).sum()),
                          'none': int(D.r_post.isna().sum())}
        # 段ごとの「正解がいる」分子の数
        x['present'] = {st: int(D[f'r_{st}'].notna().sum()) for st in ('base60', 'base25', 'eng', 'pc_raw', 'v4', 'f80', 'c19', 'xf', 'r2', 'post')}
        x['present']['e1_win'] = int(D.e1_win.sum()); x['present']['e2_win'] = int(D.e2_win.sum())
        if 'pc_win' in D:
            x['present']['pc_win'] = int((D.pc_win == True).sum()); x['present']['pc_pass'] = int((D.pc_pass == True).sum())  # noqa: E712
            x['present']['pc_diag'] = int((D.pc_diag == True).sum())  # noqa: E712
        x['frames'] = frames(D, n)
        res['groups'][g] = x
    return res


def frames(D, n):
    inv = lambda r: (1.0 / r) if (_has(r) and r > 0) else 0.0
    out = {}
    s = D[D.lost_stage == 'pc_slot5']
    out['merge_slot5'] = dict(n=len(s), gain_rank_kept=float(sum(inv(r) for r in s.r_pc_eff) / n), gain_abs=len(s) / n,
                              pc_eff_rank_hist={str(k): int(v) for k, v in s.r_pc_eff.value_counts().sort_index().items()},
                              note='順位 = PubChem の list (cell 15 の並べ替えの後、base の key を除く) の順位のまま最終に入ると置く')
    s = D[D.lost_stage == 'merge_base_pushed']
    out['merge_base_pushed'] = dict(n=len(s), gain_rank_kept=float(sum(inv(r) for r in s.r_base25) / n), gain_abs=len(s) / n)
    s = D[D.lost_stage == 'pc_gate_lib']
    out['pc_gate_lib'] = dict(n=len(s), gain_rank_kept=float(sum(inv(r) for r in s.r_pc_eff) / n), gain_abs=len(s) / n)
    s = D[D.lost_stage == 'fusion_top80']
    out['fusion_top80'] = dict(n=len(s), gain_rank_kept=float(sum(max(inv(a), inv(b)) for a, b in zip(s.r_v4, s.r_eng)) / n), gain_abs=len(s) / n,
                               note='順位 = 融合に入る前の list (v4 25 本 / engine 2 の 40 本) の良い方のまま')
    s = D[D.lost_stage == 'reorder_top25']
    out['reorder_top25'] = dict(n=len(s), gain_rank_kept=float(sum(inv(r) if _has(r) and r <= 25 else 0.0 for r in s.r_f80) / n), gain_abs=len(s) / n,
                                note='順位 = 融合の 80 本の並べ替え前の順位 (25 位以内のときだけ)')
    s = D[D.lost_stage == 'pc_top25']
    hist = {}
    if 't_pc100' in s:
        hist = {'26-100 (p044)': int(s.t_pc100.notna().sum()), '>100 (list の位置 ≤300 の sc 順位)': int((s.t_pc100.isna() & s.pc_listpos.notna()).sum()),
                '>100 (それより深い)': int((s.t_pc100.isna() & s.pc_listpos.isna()).sum())}
    out['pc_top25'] = dict(n=len(s), gain_rank_kept=0.0, gain_abs=len(s) / n, band=hist,
                           note='順位のまま = 26 位以下で MRR@25 は 0。p044 の天井 (群の 1 位なら) 0.033 は reach set の 26-100 位')
    s = D[D.lost_stage == 'pc_pass1_5000']
    out['pc_pass1_5000'] = dict(n=len(s), gain_rank_kept=0.0, gain_abs=len(s) / n,
                                sc1_rank_hist={str(k): int(v) for k, v in (pd.cut(s.pc_sc1_rank, [5000, 10000, 20000, 50000, 1e9]).value_counts().sort_index().items() if len(s) else [])},
                                sc_rank_cf_hist={str(k): int(v) for k, v in (pd.cut(s.pc_sc_rank_cf, [0, 25, 100, 1000, 5000, 1e9]).value_counts().sort_index().items() if len(s) else [])},
                                note='順位のまま = 5,000 位より下で 0。sc_rank_cf = 段 1 を通っていたら段 2 の集合の何位か (反実仮想)')
    s = D[D.lost_stage == 'e1_cut60to25']
    out['e1_cut60to25'] = dict(n=len(s), gain_rank_kept=0.0, gain_abs=len(s) / n)
    s = D[D.lost_stage == 'e1_top60']
    out['e1_top60'] = dict(n=len(s), gain_rank_kept=0.0, gain_abs=len(s) / n)
    s = D[D.lost_stage == 'e2_top40']
    out['e2_top40'] = dict(n=len(s), gain_rank_kept=0.0, gain_abs=len(s) / n)
    return out


def print_tables(res):
    for g, x in res['groups'].items():
        print(f"== {g} n={x['n_mol']} MRR={x['mrr']:.4f} recall25={x['recall25']:.3f} 損 {x['loss_total']:.4f} = 候補 {x['cand_loss_total']:.4f} + 順位 {x['rank_loss_total']:.4f}")
        print('   候補:', {k: (v['n'], round(v['loss'], 4)) for k, v in x['cand_loss'].items() if v['n']})
        print('   順位:', {k: round(v, 4) for k, v in x['rank_loss'].items() if abs(v) > 1e-9})
        print('   枠:', {k: (v['n'], round(v['gain_rank_kept'], 4), round(v['gain_abs'], 4)) for k, v in x['frames'].items() if v['n']})
