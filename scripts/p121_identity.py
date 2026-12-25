"""PROP-121 段 3 の判定 (.venv、CPU): p121_smoke_chain (nbrun) と p121_n2_chain (N2′ の再生) の出力を rules.json の N1〜N4・T・予算・M で読み、
帯の登録し直しの材料 (lb_band.reregister) を計算する。判定の規則は rules.json (値を見る前に固定) — この script は読むだけ。

  N1 : nbrun の c12 の入口の list (working/p121/lists_c12.pkl = 変数) と書き直したファイル (pc_lists.json・eng_lists.json) と c15 で読まれた
       _AG86 (capture) = α_d′ の同じ list (data/processed/p121/replay/<lane>/final/n1_ref.pkl の alpha_d)。主は key の列の一致 (casmi.metric の key)、
       文字列の一致も記録。_AG86 の期待値 = α_d′ の AGX (無い分子は NB の p086_agree_v5.json = v5 の値)
  N2′: NB の GL/ICE/GL2 の点を入れた再生 (replay/<lane>/n2、腕 alpha_d) の最終 25 本 = NB の submission (全分子で文字列一致)
  N3 : visible_off・mb32_off の submission = v5 の submission (p112/smoke/visible・p112/runs/9c/mb32)
  N4 : fault の run が A のセルの MANIFEST の assert で止まる + visible の LOADED に casmi26-p121-a
  T・予算・M: e180_400 の nbrun (p121_health.json・run.json)。k_cpu は Web の時間の pass (R4) まで未知 → 2・3 の両方で書く
  帯: 中心 := 0.2·G_C1 (α_d′ の MM2-A) + 0.3·G_C2a (NB の mb32) + 0.3·G_C2b (NB の e180_400 + rest)、SE := 同じ分子ごとの Δrr の
      層の重みの混合の SD ÷ √124 (揺れは NB に含まれるので上乗せしない)、τ 0.010。NB の rr は N2′ の再生の r_post (N2′ が通るときだけ有効)
出力: experiments/evidence/p121-smoke/identity.json (集計だけ)、分子ごと data/processed/p121/smoke_per_mol.parquet (git 外)
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p121_identity.py
"""
import glob, json, os, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'src')); sys.path.insert(0, str(WT / 'scripts'))
from casmi.metric import metric_key  # noqa: E402
import p114_spec as SP  # noqa: E402
import p114_map as MP  # noqa: E402
import p119_score as SC  # noqa: E402

P = (WT / 'data').resolve() / 'processed'
SM = P / 'p121/smoke'
RP = P / 'p121/replay'
EV = WT / 'experiments/evidence/p121-smoke'
RULES = json.load(open(WT / 'experiments/evidence/p121-rule/rules.json'))
LANES = SP.V5   # mb32・e180_400・rest_0〜2・jnp_c1
MM2A = SP.MM2A
V5SUB = {'visible_off': P / 'p112/smoke/visible', 'mb32_off': P / 'p112/runs/9c/mb32'}
T_V5, HID_V5_H = 4401.0, 4.5   # rules.json health.T
BUDGET = dict(ICE=5400.0, GL=4000.0, GL2=1200.0)
T4_RATIO = dict(ICE=78.86 / 25.71, GL=45.13 / 20.87, GL2=21.33 / 10.61)   # [仮] v5 の Web の visible (p112-web の log) ÷ 手元の smoke の visible、R4 で p121 の値に替える
TAU, LB_V5, N_PUB = 0.010, 0.399, 124
_KC = {}


def wk(name):
    return SM / name / 'kroot/kaggle/working'


def sub(d):
    f = Path(d) / 'kroot/kaggle/working/submission.csv'
    assert f.is_file() and f.stat().st_size > 0, f
    s = pd.read_csv(f, dtype=str)
    assert list(s.columns) == ['molecule_id', 'smiles'] and len(s) > 0 and s.molecule_id.is_unique, f
    return dict(zip(s.molecule_id, s.smiles.fillna('')))


def key(s):
    if s not in _KC:
        _KC[s] = metric_key(s) if s else None
    return _KC[s]


def kseq(xs):
    return [key(x) if isinstance(x, str) else x for x in (xs or [])]


def norm(o):
    """json の往復 (tuple → list、key → str) で比べる形"""
    return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, 'item') else str(x)))


def cmp_lists(a, b, fields):
    """a・b = dict(molecule_id → 値)。fields = [(名前, 値から list を取る関数)]。文字列と key の列の一致を数える"""
    out = dict(n_mol_a=len(a), n_mol_b=len(b), only_a=sorted(set(a) - set(b))[:5], only_b=sorted(set(b) - set(a))[:5])
    for nm, f in fields:
        ds, dk = [], []
        for m in sorted(set(a) & set(b)):
            xa, xb = f(a[m]), f(b[m])
            if norm(xa) != norm(xb):
                ds.append(m)
                if kseq(xa) != kseq(xb):
                    dk.append(m)
        out[nm] = dict(n_str_diff=len(ds), n_key_diff=len(dk), ex_key=dk[:5], ex_str=ds[:5])
    out['pass'] = not out['only_a'] and not out['only_b'] and all(out[nm]['n_key_diff'] == 0 for nm, _ in fields)
    return out


def capture_ag(name):
    for f in sorted(glob.glob(str(SM / name / 'capture' / '*.pkl'))):
        d = pickle.load(open(f, 'rb'))
        ns = d.get('names', d) if isinstance(d, dict) else {}
        if '_AG86' in ns:
            return ns['_AG86'], f
    return None, None


def n1(name):
    w = wk(name)
    L = pickle.load(open(w / 'p121/lists_c12.pkl', 'rb'))
    R = pickle.load(open(RP / name / 'final' / 'n1_ref.pkl', 'rb'))['alpha_d']
    s = lambda d: {str(k): v for k, v in d.items()}
    nbB, nbP, nbE = s(L['BASE']), s(L['PC']), s(L['ENG'])
    fP, fE = s(json.load(open(w / 'pc_lists.json'))), s(json.load(open(w / 'eng_lists.json')))
    rB, rP, rE = s(R['BASE']), s(R['PC']), s(R['ENG'])
    r = dict(BASE=cmp_lists(nbB, rB, [('smiles', lambda v: list(v[0])), ('keys', lambda v: list(v[1]))]),
             PC=cmp_lists(nbP, rP, [('pc', lambda v: list((v or {}).get('pc') or []))]),
             ENG=cmp_lists(nbE, rE, [('smiles', lambda v: list((v or {}).get('smiles') or []))]),
             PC_file=cmp_lists(fP, nbP, [('all', lambda v: v)]), ENG_file=cmp_lists(fE, nbE, [('all', lambda v: v)]))
    # PC の S・top_pop など list 以外の値も同じか (記述)
    r['PC_full_str_diff'] = sum(1 for m in set(nbP) & set(rP) if norm(nbP[m]) != norm(rP[m]))
    ag, fcap = capture_ag(name)
    if ag is None:
        r['AG'] = dict(pass_=False, note='capture に _AG86 が無い')
    else:
        v5 = s(json.load(open(w / 'p086_agree_v5.json')))
        ag = s(ag); agx = s(R['AGX'])
        exp = {m: agx.get(m, v5[m]) for m in v5}
        r['AG'] = cmp_lists(ag, exp, [('all', lambda v: v)])
        r['AG'].update(capture=os.path.relpath(fcap, P), n_agx=len(agx), n_changed_vs_v5=sum(1 for m in ag if m in v5 and norm(ag[m]) != norm(v5[m])))
    r['pass'] = all(r[k]['pass'] for k in ('BASE', 'PC', 'ENG', 'PC_file', 'ENG_file', 'AG'))
    return r


def n2(name):
    f = RP / name / 'n2' / 'lists.parquet'
    if not f.is_file():
        return dict(pass_=False, note=f'{f} が無い')
    L = pd.read_parquet(f)
    L = L[L.arm == 'alpha_d']
    rep = dict(zip(L.molecule_id.astype(str), L.post_str.astype(str)))
    nb = sub(SM / name)
    ds = [m for m in rep if rep[m] != nb.get(m)]
    dk = [m for m in ds if kseq(rep[m].split(';')) != kseq(str(nb.get(m, '')).split(';'))]
    return dict(n_mol=len(rep), n_nb=len(nb), only_rep=sorted(set(rep) - set(nb))[:5], only_nb=sorted(set(nb) - set(rep))[:5],
                n_str_diff=len(ds), n_key_diff=len(dk), ex=ds[:5], pass_=not ds and set(rep) == set(nb))


def n3(name):
    a, b = sub(SM / name), sub(V5SUB[name])
    ds = [m for m in b if a.get(m) != b[m]]
    return dict(n_mol=len(b), n_str_diff=len(ds), ex=ds[:5], pass_=not ds and set(a) == set(b))


def n4():
    r = json.load(open(SM / 'fault' / 'run.json'))
    e = r.get('error') or ''
    L = json.load(open(wk('visible') / 'p102p_loaded.json'))
    p121 = [p for p in list(L.get('main', {})) if 'casmi26-p121-a' in p]
    return dict(fired='casmi26-p121-a のファイルが MANIFEST と違う' in e, error=e[:200], loaded_p121=len(p121), loaded_bad=L.get('bad'),
                pass_='casmi26-p121-a のファイルが MANIFEST と違う' in e and len(p121) > 0 and L.get('bad') == [])


def c36(name):
    """R1 (実装レビュー): v5 の段の健全性 (c36) は panel では ICE の比で先に落ちる。止まった assert の文言の集合 (数は伏せる) が v5 の同じ lane の
    run と同じか (= ICE の比など事前に知られた panel だけの失敗以外は増えていない) と、c36 の条件のうち α_d で動きうるものを計算し直す"""
    import re
    norm_ = lambda e: sorted(re.sub(r'\d+', '#', x) for x in re.findall(r"'([^']*)'", e or ''))
    r = json.load(open(SM / name / 'run.json'))
    ref = json.load(open(P / 'p112/runs/9c' / name.replace('_off', '') / 'run.json')) if not name.startswith('visible') else json.load(open(P / 'p112/smoke/visible/run.json'))
    H = json.load(open(wk(name) / 'casmi_health.json'))
    PCd = json.load(open(wk(name) / 'pc_lists.json'))
    n = H['n_mol']; F = 0.9
    pc_ok = sum(1 for v in PCd.values() if v and v.get('pc') and all(v.get(k) is not None for k in ('S', 'top_pop', 'best_pool_fz', 'fz_top')))
    cond = dict(eng_nonempty=H['eng_nonempty'] >= F * n, pc_lists=H['pc_lists'] >= F * n, base_nonempty=H['base_nonempty'] >= F * n,
                gl_scored=(H['gl_n_scored'] or 0) >= F * max(H['gl_input_mols'], 1), ice_input=H['ice_input_mols'] >= F * n, pc_ok=pc_ok >= F * n,
                sub_rows=H['sub_rows'] == ref_rows(name), stereo=H['sub_with_stereo'] == 0)
    return dict(error=(r.get('error') or '')[:300], ref_error=(ref.get('error') or '')[:300], same_msgs=norm_(r.get('error')) == norm_(ref.get('error')),
                values=dict(eng_nonempty=H['eng_nonempty'], base_nonempty=H['base_nonempty'], pc_ok=pc_ok, n_mol=n, gl=(H['gl_n_scored'], H['gl_input_mols']),
                            ice=(H['ice_n_scored'], H['ice_input_mols'])), cond=cond, pass_=norm_(r.get('error')) == norm_(ref.get('error')) and all(cond.values()))


def ref_rows(name):
    return len(pd.read_csv(Path(sub_dir(name)) / 'kroot/kaggle/working/submission.csv'))


def sub_dir(name):
    return SM / name


def health(name):
    f = wk(name) / 'p121_health.json'
    h = json.load(open(f)) if f.is_file() else {}
    r = json.load(open(SM / name / 'run.json'))
    out = dict(ok=r.get('ok'), secs=r.get('secs'), soft_fail=[(x['i'], x.get('matched_expected')) for x in r.get('soft_fail', [])],
               error=(r.get('error') or '')[:200])
    for k in ('mode', 'n_mol', 'n_built', 'n_cannot', 'cannot', 'rows', 'n_B_median', 'secs_A', 'mem_gb', 'pc_empty', 'pc_empty_v5',
              'n_b_changed', 'n_pc_top_changed', 'n_unk', 'ag', 'short_lists', 'sim_secs', 'time_pass', 'child', 'n_exception', 'hidden'):
        out[k] = h.get(k)
    for fn, ks in (('p086_health.json', ('new_promoted_rate', 'found_rate', 'table_cover')), ('p070_health.json', ('band_150_250',)),
                   ('p071_health.json', ('gl_mol_frac', 'gl_cand_frac'))):
        try:
            d = json.load(open(wk(name) / fn)); out.update({k: d.get(k) for k in ks})
        except Exception:
            pass
    return out


def band(per_mol_ok):
    """登録し直し (rules.json lb_band.reregister)。NB の rr = N2′ の再生の r_post (alpha_d)、v5 = α_d′ の final の base (= v5 の submission、H1)"""
    M = MP.load_mol()
    rows = []
    for s in LANES:
        b = pd.read_parquet(RP / s / 'final' / 'rows.parquet')
        b = b[b.arm == 'base'][['molecule_id', 'r_post']].rename(columns={'r_post': 'r_base'})
        n = pd.read_parquet(RP / s / 'n2' / 'rows.parquet')
        n = n[n.arm == 'alpha_d'][['molecule_id', 'r_post']].rename(columns={'r_post': 'r_nb'})
        ad = pd.read_parquet(RP / s / 'final' / 'rows.parquet')
        ad = ad[ad.arm == 'alpha_d'][['molecule_id', 'r_post']].rename(columns={'r_post': 'r_adp'})
        X = b.merge(n, on='molecule_id', how='left').merge(ad, on='molecule_id')
        assert X.r_nb.notna().all(), f'{s}: N2′ の行が欠ける'
        X['lane'] = s; rows.append(X)
    for s in MM2A:   # C1 の主は α_d′ の MM2-A (nbrun に無い、論点 8)
        R = pd.read_parquet(RP / s / 'final' / 'rows.parquet')
        X = R[R.arm == 'base'][['molecule_id', 'r_post']].rename(columns={'r_post': 'r_base'}).merge(
            R[R.arm == 'alpha_d'][['molecule_id', 'r_post']].rename(columns={'r_post': 'r_adp'}), on='molecule_id')
        X['r_nb'] = X.r_adp; X['lane'] = s; rows.append(X)
    X = pd.concat(rows, ignore_index=True).merge(M, on=['lane', 'molecule_id'], how='left')
    assert X.layer.notna().all() and X.cl.notna().all(), 'member に無い分子'
    X['panel'] = X.lane.map(SP.LAYER)
    for c in ('base', 'nb', 'adp'):
        X[c] = SC.rr(X['r_' + c])
    con = SC.contrast(X, 'nb', 'base')
    m1 = m2 = 0.0
    for c, w in SC.W.items():
        d = (X.loc[SC.cell_mask(X, c), 'nb'] - X.loc[SC.cell_mask(X, c), 'base']).values
        m1 += w * d.mean(); m2 += w * (d ** 2).mean()
    sd = float(np.sqrt(m2 - m1 ** 2)); se = sd / np.sqrt(N_PUB)
    hw = float(np.sqrt((1.96 * se) ** 2 + TAU ** 2))
    nb_vs_adp = SC.contrast(X, 'nb', 'adp')
    out = dict(center=round(float(m1), 5), center_check=con['D3']['d'], mix_sd=round(sd, 4), se=round(se, 4), tau=TAU, half_width=round(hw, 4),
               band_delta=[round(m1 - hw, 4), round(m1 + hw, 4)], band_lb=[round(LB_V5 + m1 - hw, 3), round(LB_V5 + m1 + hw, 3)],
               cells={c: {k: con[c][k] for k in ('n', 'd', 'lo', 'hi')} for c in SC.CELLS}, D3=con['D3'],
               nb_minus_adprime={c: {k: nb_vs_adp[c][k] for k in ('n', 'd', 'lo', 'hi')} for c in SC.CELLS}, nb_minus_adprime_D3=nb_vs_adp['D3'],
               valid=per_mol_ok, provisional=dict(center=RULES['lb_band']['center_provisional'], band_lb=RULES['lb_band']['band_lb']))
    X[['lane', 'molecule_id', 'panel', 'layer', 'cl', 'r_base', 'r_nb', 'r_adp', 'base', 'nb', 'adp']].to_parquet(P / 'p121/smoke_per_mol.parquet', index=False)
    return out


def main():
    res = dict(prop='PROP-121', rules='experiments/evidence/p121-rule/rules.json')
    res['N1'] = {s: n1(s) for s in LANES}
    res['N2p'] = {s: n2(s) for s in LANES}
    res['N3'] = {s: n3(s) for s in V5SUB}
    res['N4'] = n4()
    res['c36'] = {s: c36(s) for s in ['visible', 'visible_off', 'e180_400', 'mb32_off', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']}
    res['health'] = {s: health(s) for s in ['visible', 'visible_off'] + [x for x in ['e180_400', 'mb32_off', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']]}
    h = res['health']['e180_400']
    T_nb, T_A = float(h['secs']), float(h['secs_A'])
    tpl = P / 'p121/tp_local/meta.json'   # R7: 手元の時間の pass は単独で測り直した値 (p121_n2_chain の先頭、4 worker・CPU だけ)
    res['tp_local'] = json.load(open(tpl)) if tpl.is_file() else None
    if res['tp_local']:
        res['tp_local'] = {k: res['tp_local'].get(k) for k in ('n_tasks', 'n_built', 'probe_secs', 'core_secs_per_mol', 'secs', 'init', 'workers', 'n_exception')}
    res['T'] = dict(T_nb=T_nb, T_A=T_A, T_v5=T_V5, k_cpu_note='Web の時間の pass (R4) まで未知、2・3 で書く。R4 では T = 4.5 h × (T_nb − T_A) / T_v5 + init_Kaggle + 分子の秒 × k_cpu で組み直す',
                    hidden_h={str(k): round(HID_V5_H * (T_nb - T_A) / T_V5 + T_A * k / 3600, 2) for k in (2, 3)}, line_h=7.5,
                    local_tp=res['health']['visible'].get('time_pass'))
    res['budget'] = {k: dict(local_s=(h['sim_secs'] or {}).get(k), t4_ratio=round(T4_RATIO[k], 2), budget=BUDGET[k],
                             frac_t4=round((h['sim_secs'] or {}).get(k) * T4_RATIO[k] / BUDGET[k], 3) if (h['sim_secs'] or {}).get(k) is not None else None)
                     for k in BUDGET}
    res['budget_pass'] = all(v['frac_t4'] is not None and v['frac_t4'] <= 0.5 for v in res['budget'].values())
    mg = h.get('mem_gb') or {}
    # rules amend_M_instrument (runner 8): 旧の Anonymous の和は fork の COW の共有ページを本数分数える計器の誤り → p121_mem.py の
    # Σ(Pss_Anon + Pss_Shmem) で読む (線は変えない)。旧の値は old に残す
    fm = EV / 'mem_remeasure.json'
    mr = json.load(open(fm)) if fm.is_file() else None
    res['M'] = dict(read='amend_M_instrument: 増え = 子の木の Σ(Pss_Anon+Pss_Shmem) の最大、全体 = 主の前 + 増え + file の上限 (p121_mem.py)',
                    inc=mr and mr['inc_gb'], total=mr and mr['total_gb'], src=str(fm) if mr else None,
                    old=dict(pss_before=mg.get('before'), pss_peak=mg.get('peak'), anon_before=mg.get('anon_before'), anon_peak=mg.get('anon_peak'),
                             inc_anon=round(mg['anon_peak'] - mg['anon_before'], 2) if mg else None),
                    pass_=bool(mr) and mr['inc_gb'] <= 6 and mr['total_gb'] <= 24)
    res['n_exception'] = {s: res['health'][s].get('n_exception') for s in res['health']}
    res['cannot'] = {s: (res['health'][s]['n_cannot'], res['health'][s]['n_mol']) for s in res['health']}
    ok12 = all(v['pass'] for v in res['N1'].values()) and all(v['pass_'] for v in res['N2p'].values())
    res['pass'] = dict(N1=all(v['pass'] for v in res['N1'].values()), N2p=all(v['pass_'] for v in res['N2p'].values()),
                       N3=all(v['pass_'] for v in res['N3'].values()), N4=res['N4']['pass_'],
                       T_k3=res['T']['hidden_h']['3'] <= 7.5, budget=res['budget_pass'], M=res['M']['pass_'],
                       c36=all(v['pass_'] for v in res['c36'].values()), no_exception=all(not v for v in res['n_exception'].values()))
    res['band'] = band(ok12) if all(f.is_file() for f in [RP / s / 'n2' / 'rows.parquet' for s in LANES]) else None
    json.dump(res, open(EV / 'identity.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res['pass'], ensure_ascii=False))
    if res['band']:
        print('band', json.dumps({k: res['band'][k] for k in ('center', 'se', 'half_width', 'band_lb', 'valid')}))


if __name__ == '__main__':
    main()
