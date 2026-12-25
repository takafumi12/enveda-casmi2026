"""PROP-127 段 3 の後段 (.venv、CPU): smoke の nbrun の出力 (data/processed/p127/smoke/<run>/) で G0〜G5・G2′・S の表 (§3.1、実装レビュー 1 巡の B1・R1・R2・m4〜m7)。
線 (LINES) は smoke の出力を見る前にこのファイルで固定して commit する (実装レビュー B1 (b))。

  B1/G1: list は NB の保存した s̄・r̄ から作らない。NB の p125/ctab.parquet の F_ALLOW を手元の重み 8 本 (Dataset の木、sha を照合) で
         predict() / predict(raw_score=True) し、s̄ = 確率の平均・r̄ = raw の平均を手元で作る → c127 の ranked_table → guard(θ) → cut →
         α_d に戻す分子・C の表に居ない分子・fill_short (NB と同じ規則を独立に書いた) → NB の p127/lists.json と全分子の文字列一致。
         NB の ctab の s̄・r̄・seed ごとの p_・raw_ と手元の値の差は LINES['pred'] の線、seed ごとに sigmoid(raw) ≈ prob (尺度の直接の検査)
  G0:    off の list (手元) = NB の off、手元の guard(θ=0) → cut = c125.order(F, s̄)、NB の健全性の g0
  G2:    発火した分子・e が無い分子・e_pos (NB の info.parquet = 手元)。m6: e が無い分子の内訳 (e の行が重複除去で落ちた / smiles の無い行だけ / e1 の 1 位の行が無い)
  G3:    手元で 変わった分子 = 発火した分子・発火した分子の 1 位 = e の行 + NB の健全性の g3
  m5:    最終の submission.csv = (on か off の) list の stereo 除去 (NB の cell 51 と同じ式を .venv_fwd = NB と同じ rdkit で、--sub)
  G2′(R1): 6 lane で NB の {発火・e が無い・e_pos} と判定の表 (data/processed/p127/c0/per_mol.parquet) を突き合わせ、違う分子を原因で数える
         (行の集合・mkey の版の差・smiles の有無・e1 の旗・s̄ の値 (GL/ICE の揺れ) ・その他)。判定の側は p120/feat の表 + 同じ 8 本で作り直し、per_mol と一致を先に確かめる
  G4:    守り on の NB の層ごとの MRR − 手元の再生 (per_mol の tpos_1) (記述、6 lane)、on − off (NB の守りの効き、記述)
  G5:    |gap − 1| ≤ c127.gap_tol の分子 (記述)
  S:     S1/S2 = scripts/p125_identity.py の nb_lane を p127 の run に当てる (PROP-125 の線)。S4 = 上流の cell の文が p125b と同じ (LOADED の 2 置換と 3 cell の挿入だけ)。
         S5 = fault の error。T・予算・M = run.json (記述 + LINES['T'])。m4 = c127/guard.py の sha (Dataset の木 = worktree = p127-c0 の commit)
出力: experiments/evidence/p127-smoke/identity.json (+ sub.json は --sub)
usage: CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p127_identity.py [--runs ...] [--skip-s1]
       (m5 は内部で .venv_fwd/bin/python scripts/p127_identity.py --sub を呼ぶ)
"""
import argparse, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
PR = os.path.realpath(os.path.join(ROOT, 'data/processed'))
SM = os.environ.get('P127_ID_SM') or os.path.join(PR, 'p127/smoke')            # 試験用の置き換え (器の検査だけ)
EV = os.environ.get('P127_ID_EV') or os.path.join(ROOT, 'experiments/evidence/p127-smoke')
RUNS = ['visible', 'visible_off', 'e180_400', 'mb32', 'jnp_c1', 'rest_0', 'rest_1', 'rest_2']
LANES6 = ['mb32', 'jnp_c1', 'e180_400', 'rest_0', 'rest_1', 'rest_2']
THETA_ON = 1.0
NB_P127 = os.path.join(PR, 'kaggle_push/casmi26-p127-src/casmi26-p127.ipynb')
NB_P125B = os.path.join(PR, 'kaggle_push/casmi26-p125b-src/casmi26-p125b.ipynb')
C0_GUARD_COMMIT = '663518d'   # p127-c0 (G-p126 を通した guard)

# ---- 線 (smoke の出力を見る前に固定、2026-11-04 段 2-2) ----
LINES = dict(
    pred=dict(rule='NB の ctab の s̄・r̄・seed ごとの p_・raw_ と手元の predict の差: 全行で |Δ| ≤ 8 × ULP(max(|NB|, |手元|)) (float64)。'
                   '同じ lightgbm 4.7.0・同じ機械なので予測は 0 (max|Δ| = 0)。8 ULP は G5 の gap_tol と同じ許容', ulp_mult=8.0, predicted_max_abs=0.0),
    scale=dict(rule='seed ごとに max|sigmoid(raw) − prob| ≤ 1e-12 (手元・NB の両方。objective=binary sigmoid:1)', tol=1e-12),
    lists=dict(rule='G0・G1: 全分子で文字列一致 (分子の集合も同じ)、不一致 0'),
    sets=dict(rule='G2: 発火した分子 (C を使う分子に限る)・e が無い分子の集合と e_pos (全分子) がビット一致、不一致 0'),
    g3=dict(rule='G3: 手元と NB の健全性の g3 の 4 項目が全部真'),
    sub=dict(rule='m5: 最終の submission.csv = list[sub] を cell 51 の式で stereo 除去した文字列 (全分子、.venv_fwd = NB の rdkit)、不一致 0。sub は visible_off だけ off'),
    judge=dict(rule='G2′ (R1): 判定の表の作り直しが per_mol (e_pos・fire_1・tpos_1) と全分子で一致してから比べる。違う分子の原因「その他」が 0 なら記述、'
                    '1 つでもあれば司令へ (値で止めない)。jnp_c1 の mkey の版の差 ≤ 24 行は PROP-125 S1 の許容'),
    g4=dict(rule='記述。予測 |層ごとの MRR の差 (NB on − 再生 tpos_1)| ≤ 0.003 [仮]。超えた層は §3.3 の登録し直しに NB の値を使う'),
    s1=dict(rule='PROP-125 の線そのまま: 6 lane で S1_gate かつ S2_pass (scripts/p125_identity.py nb_lane)'),
    s4=dict(rule='p127 NB の cell = p125b の cell (文が同じ) + 3 cell の挿入、変わった cell は LOADED の 1 つだけで差は 2 置換 (p127_make_nb.LOADED_*)'),
    T=dict(rule='e180_400 の secs ≤ PROP-125 の e180_b の secs (6454.1) + 300 s、secs_c127 ≤ 120 s (P7: 守り ~0 s)。超えたら記述して司令へ', p125_e180_secs=6454.1,
           slack=300.0, c127_max=120.0),
)


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wk(run):
    return os.path.join(SM, run, 'kroot/kaggle/working')


# ======================================================================== m5 (.venv_fwd で呼ぶ)
def sub_check():
    import re
    import pandas as pd
    from rdkit import Chem
    st = re.compile(r'[@/\\]')

    def destereo(s):
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None if st.search(s) else s
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)
    out = {}
    for run in RUNS:
        W = wk(run)
        if not os.path.exists(os.path.join(W, 'submission.csv')):
            out[run] = dict(missing=True); continue
        L = json.load(open(os.path.join(W, 'p127/lists.json')))
        h = json.load(open(os.path.join(W, 'p127_health.json')))
        sub = 'off' if run.endswith('_off') else 'on'
        fs = pd.read_csv(os.path.join(W, 'submission.csv'))
        bad = []
        for mid, s in zip(fs.molecule_id, fs.smiles.fillna('')):
            seen, lst = set(), []
            for x in L[sub][str(mid)]:
                y = destereo(x)
                if y is None or y in seen:
                    continue
                seen.add(y); lst.append(y)
            if ';'.join(lst[:25]) != s:
                bad.append(str(mid))
        out[run] = dict(sub=sub, health_sub=h.get('sub'), n_mol=int(len(fs)), mols_eq=sorted(map(str, fs.molecule_id)) == sorted(L[sub]),
                        mismatch=len(bad), ex=bad[:5], rdkit=Chem.rdBase.rdkitVersion)
        out[run]['pass'] = bool(out[run]['mismatch'] == 0 and out[run]['mols_eq'] and h.get('sub') == sub)
    json.dump(out, open(os.path.join(EV, 'sub.json'), 'w'), indent=1, ensure_ascii=False)
    print('[p127 id sub]', json.dumps({r: v.get('pass') for r, v in out.items()}), flush=True)


# ======================================================================== 本体 (.venv)
def boosters():
    import lightgbm as lgb
    from c125 import feat as CF
    ds = json.load(open(os.path.join(ROOT, 'experiments/evidence/p127-smoke/dataset.json')))
    idc0 = json.load(open(os.path.join(ROOT, 'experiments/evidence/p127-c0/identity.json')))
    B, sh = [], {}
    for sd in CF.SEEDS:
        f = os.path.join(ds['tree'], 'models', f'b2_abs_s{sd}.txt')
        sh[sd] = sha256(f)
        assert sh[sd] == ds['models'][f'b2_abs_s{sd}.txt'], (sd, '重みの sha が dataset.json と違う')
        B.append(lgb.Booster(model_file=f))
    c0sh = json.dumps(idc0, default=str)
    m4 = dict(models_in_c0_identity=all(v in c0sh for v in sh.values()), lightgbm=lgb.__version__)
    g_tree = sha256(os.path.join(ds['tree'], 'c127/guard.py'))
    g_wt = sha256(os.path.join(ROOT, 'src/c127/guard.py'))
    g_c0 = hashlib.sha256(subprocess.run(['git', '-C', ROOT, 'show', f'{C0_GUARD_COMMIT}:src/c127/guard.py'], capture_output=True, check=True).stdout).hexdigest()
    m4.update(guard_sha=dict(tree=g_tree, worktree=g_wt, c0_commit=g_c0), guard_same=bool(g_tree == g_wt == g_c0))
    return B, m4


def ulp_line(a, b, mult):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = np.abs(a - b)
    tol = mult * np.spacing(np.maximum(np.abs(a), np.abs(b)))
    return dict(max_abs=float(d.max()), n_nonzero=int((d > 0).sum()), n_over=int((d > tol).sum()), n=int(len(d)))


def build_local(W, B, MN):
    """NB の C の表 (p125/ctab) から手元の予測で off/on の list を作る (NB の cell の文は使わない)"""
    import c127
    from c125 import feat as CF
    T5 = pd.read_parquet(os.path.join(W, 'p125/ctab.parquet'))
    T7 = pd.read_parquet(os.path.join(W, 'p127/ctab.parquet'))
    assert len(T5) == len(T7) > 0, ('C の表が空か行数が違う', len(T5), len(T7))
    assert (T5.molecule_id.astype(str).values == T7.molecule_id.astype(str).values).all() and (T5.key.values == T7.key.values).all()
    for c in ('e1_rank', 'A_a_rank'):
        assert np.array_equal(T5[c].values.astype(float), T7[c].values.astype(float), equal_nan=True), (c, 'p125 と p127 の ctab で違う')
    X = T5[CF.F_ALLOW]
    pr = np.vstack([b.predict(X) for b in B]); rw = np.vstack([b.predict(X, raw_score=True) for b in B])
    sb, rb = pr.mean(0), rw.mean(0)
    pred = dict(s=ulp_line(T7.s.values, sb, LINES['pred']['ulp_mult']), r=ulp_line(T7.r.values, rb, LINES['pred']['ulp_mult']))
    seeds = {}
    for i, sd in enumerate(CF.SEEDS):
        seeds[sd] = dict(p=ulp_line(T7[f'p_{sd}'].values, pr[i], LINES['pred']['ulp_mult']), raw=ulp_line(T7[f'raw_{sd}'].values, rw[i], LINES['pred']['ulp_mult']),
                         scale_local=float(np.abs(1 / (1 + np.exp(-rw[i])) - pr[i]).max()),
                         scale_nb=float(np.abs(1 / (1 + np.exp(-T7[f'raw_{sd}'].values)) - T7[f'p_{sd}'].values).max()))
    pred['seeds'] = seeds
    pred['pass'] = bool(pred['s']['n_over'] == 0 and pred['r']['n_over'] == 0 and all(v['p']['n_over'] == 0 and v['raw']['n_over'] == 0 for v in seeds.values()))
    pred['scale_pass'] = bool(all(v['scale_local'] <= LINES['scale']['tol'] and v['scale_nb'] <= LINES['scale']['tol'] for v in seeds.values()))
    D = pd.DataFrame(dict(m=T5.molecule_id.values, s=sb, r=rb, a=T5.A_a_rank.values, k=T5.mkey.fillna('#' + T5.key.astype(str)).values,
                          e1top=(T5.e1_rank == 1).values, smiles=T5.smiles.values, _row=np.arange(len(T5))))
    R = c127.ranked_table(D)
    Gon, info = c127.guard(R, THETA_ON)
    Goff, _ = c127.guard(R, 0.0)
    lst = lambda G: {str(m): list(g.smiles.values) for m, g in c127.cut(G).groupby('m', sort=False)}
    Lon, Loff = lst(Gon), lst(Goff)
    Lord = {str(m): v for m, v in CF.order(T5, sb).items()}
    fsa = pd.read_csv(os.path.join(W, 'p125/submission_alpha_d.csv'))
    alp = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(fsa.molecule_id, fsa.smiles.fillna(''))}
    cap = json.load(open(os.path.join(W, 'p125/capped.json')))
    FB = {str(m) for v in cap.values() for m in v}
    nmiss = [0]

    def mkn(s):
        if s not in MN:
            nmiss[0] += 1
        return MN.get(s)
    full = {}
    for nm, L in (('off', Loff), ('on', Lon)):
        out = {}
        for m in alp:
            if m in FB or not L.get(m):
                out[m] = list(alp[m])
            else:
                out[m] = CF.fill_short(L[m], alp[m], mkn)[0]
        full[nm] = out
    used = {m for m in alp if m not in FB and Lon.get(m)}
    info.index = info.index.astype(str)
    # m6: e が無い分子の内訳
    D['m'] = D.m.astype(str)
    has_e_any = set(D.m[D.e1top])
    ok_smi = D.smiles.map(lambda x: isinstance(x, str) and len(x) > 0)
    has_e_smi = set(D.m[D.e1top & ok_smi])
    noe = {m for m in used if info.e_pos.get(m, 0) == 0}
    m6 = dict(no_e=len(noe), lost_in_dedup=len(noe & has_e_smi), e_rows_without_smiles=len((noe & has_e_any) - has_e_smi), no_e1top_row=len(noe - has_e_any))
    chg = {m for m in alp if full['on'][m] != full['off'][m]}
    fire = set(info.index[info.fire.values]) & used
    tops = {str(m): s for m, s in Gon[Gon.pos == 1].set_index('m').smiles.items()}
    g3 = dict(changed_eq_fired=chg == fire, top_is_e=all(full['on'][m][0] == tops[m] for m in fire),
              set_eq=sorted(zip(Gon.m.astype(str), Gon.k)) == sorted(zip(R.m.astype(str), R.k)) and len(Gon) == len(R))
    g0 = dict(guard0_eq_order=Loff == Lord, n_diff_guard0_order=sum(1 for m in set(Lord) | set(Loff) if Lord.get(m) != Loff.get(m)))
    return dict(T5=T5, D=D, R=R, info=info, full=full, used=used, fire=fire, noe=noe, sb=sb, rb=rb), dict(pred=pred, g0=g0, g3=g3, m6=m6, mk_missing=nmiss[0],
                                                                                                     n_used=len(used), n_fire=len(fire), n_capped=len(FB & set(alp)))


def nb_run(run, B):
    W = wk(run)
    MN = json.load(open(os.path.join(W, 'p125/mk_nb.json')))
    loc, r = build_local(W, B, MN)
    L = json.load(open(os.path.join(W, 'p127/lists.json')))
    I = pd.read_parquet(os.path.join(W, 'p127/info.parquet'))
    I['m'] = I.m.astype(str); I = I.set_index('m')
    h = json.load(open(os.path.join(W, 'p127_health.json')))
    for nm in ('off', 'on'):
        a, b = L[nm], loc['full'][nm]
        r[f'list_{nm}'] = dict(n_mol=len(a), mols_eq=set(a) == set(b), mismatch=sum(1 for m in set(a) | set(b) if a.get(m) != b.get(m)),
                               ex=[m for m in sorted(set(a) | set(b)) if a.get(m) != b.get(m)][:5])
    li = loc['info']
    nb_used = loc['used']   # 分子の集合は lists の一致で結ぶ (C を使う = α_d に戻さず C の list がある)
    nb_fire = set(I.index[I.fire.values]) & nb_used
    nb_noe = {m for m in nb_used if I.e_pos.get(m, 0) == 0}
    ep = I.e_pos.reindex(li.index)
    r['G2'] = dict(fire_eq=nb_fire == loc['fire'], n_fire_nb=len(nb_fire), n_fire_local=len(loc['fire']), noe_eq=nb_noe == loc['noe'], n_noe=len(nb_noe),
                   info_index_eq=set(I.index) == set(li.index), e_pos_mismatch=int((ep.fillna(-1).astype(int).values != li.e_pos.values).sum()),
                   fire_frac=len(nb_fire) / max(len(nb_used), 1), noe_over_used=len(nb_noe) / max(len(nb_used), 1), gap_neg=int(sum(1 for m in nb_fire if I.gap[m] < 0)))
    eg = I[I.e_pos >= 2]
    import c127
    dth = (eg.gap - THETA_ON).abs()
    bmask = (dth <= c127.gap_tol(eg.w_r, eg.e_r)).values
    r['G5'] = dict(n_e_pos2=int(len(eg)), tol=int(bmask.sum()), mols=sorted(eg.index[bmask])[:20], le_1e6=int((dth <= 1e-6).sum()), le_1e3=int((dth <= 1e-3).sum()))
    r['health'] = {k: h.get(k) for k in ('sub', 'used', 'why', 'g0', 'g3', 'fire', 'no_e', 'e_top1', 'boundary', 'bad', 'secs_c127', 'health_in')}
    r['G0_pass'] = bool(r['list_off']['mismatch'] == 0 and r['list_off']['mols_eq'] and r['g0']['guard0_eq_order'] and h['g0']['order_eq'])
    r['G1_pass'] = bool(r['list_on']['mismatch'] == 0 and r['list_on']['mols_eq'] and r['pred']['pass'] and r['pred']['scale_pass'])
    r['G2_pass'] = bool(r['G2']['fire_eq'] and r['G2']['noe_eq'] and r['G2']['info_index_eq'] and r['G2']['e_pos_mismatch'] == 0)
    r['G3_pass'] = bool(all(r['g3'].values()) and all(h['g3'].values()))
    rj = json.load(open(os.path.join(SM, run, 'run.json')))
    r['run'] = dict(ok=rj.get('ok'), error=(rj.get('error') or '')[:300], secs=rj.get('secs'), soft_fail=[x.get('i') for x in rj.get('soft_fail', [])],
                    mem=rj.get('mem') or rj.get('mem_gb'))
    return r, loc


# ---- G2′ (R1): 判定の表との照合
def judge_tables(lanes, B):
    import p123_fit as P
    import c127
    from c125 import feat as CF
    pm = pd.read_parquet(os.path.join(PR, 'p127/c0/per_mol.parquet')); pm['molecule_id'] = pm.molecule_id.astype(str)
    out = {}
    for l in lanes:
        F = pd.read_parquet(os.path.join(P.FEAT120, f'{l}.parquet'))
        F['molecule_id'] = F.molecule_id.astype(str)
        if l != 'jnp_c1':
            F, _ = P.aprime_swap(F, l)
        F['molecule_id'] = F.molecule_id.astype(str)
        F = P.rel(F, 'molecule_id').reset_index(drop=True)
        X = F[CF.F_ALLOW]
        sb = np.vstack([b.predict(X) for b in B]).mean(0); rb = np.vstack([b.predict(X, raw_score=True) for b in B]).mean(0)
        D = pd.DataFrame(dict(m=F.molecule_id.values, s=sb, r=rb, a=F.A_a_rank.values, k=F.mkey.fillna('#' + F.key).values,
                              e1top=(F.e1_rank == 1).values, smiles=F.smiles.values, y=F.y.values.astype(bool), _row=np.arange(len(F))))
        R = c127.ranked_table(D)
        G, info = c127.guard(R, THETA_ON)
        P_ = pm[pm.lane == l].set_index('molecule_id')
        mids = list(P_.index)
        tp = G[G.y].groupby('m').pos.min().reindex(mids).fillna(0).astype(int)
        chk = dict(e_pos=int((info.e_pos.reindex(mids).fillna(0).astype(int).values != P_.e_pos.values).sum()),
                   fire=int((info.fire.reindex(mids).fillna(False).astype(bool).values != P_.fire_1.values.astype(bool)).sum()),
                   tpos=int((tp.values != P_.tpos_1.values).sum()))
        chk['pass'] = bool(sum(chk.values()) == 0)
        out[l] = dict(F=F, D=D, info=info, pm=P_, chk=chk)
    return out


def g2prime(lane, loc, J):
    li, ji = loc['info'], J['info']
    T5, F = loc['T5'], J['F']
    mids = sorted(loc['used'] & set(J['pm'].index))
    r = dict(n_used=len(loc['used']), n_judge=len(J['pm']), n_both=len(mids), used_not_in_judge=len(loc['used'] - set(J['pm'].index)))
    ne = lambda inf, m: int(inf.e_pos.get(m, 0))
    nf = lambda inf, m: bool(inf.fire.get(m, False))
    diff = [m for m in mids if ne(li, m) != ne(ji, m) or nf(li, m) != nf(ji, m)]
    r.update(n_diff=len(diff), diff_fire=sum(1 for m in mids if nf(li, m) != nf(ji, m)), diff_noe=sum(1 for m in mids if (ne(li, m) == 0) != (ne(ji, m) == 0)),
             diff_epos=sum(1 for m in mids if ne(li, m) != ne(ji, m)))
    A = pd.DataFrame(dict(m=T5.molecule_id.astype(str).values, key=T5.key.values, k=loc['D'].k.values, smi=loc['D'].smiles.notna().values,
                          e1=loc['D'].e1top.values, s=loc['sb']))
    Bj = pd.DataFrame(dict(m=F.molecule_id.values, key=F.key.values, k=J['D'].k.values, smi=J['D'].smiles.notna().values, e1=J['D'].e1top.values, s=J['D'].s.values))
    A = A[A.m.isin(diff)]; Bj = Bj[Bj.m.isin(diff)]
    M = A.merge(Bj, on=['m', 'key'], how='outer', suffixes=('_nb', '_j'), indicator=True)
    cause = {}
    for m, g in M.groupby('m'):
        if (g._merge != 'both').any():
            cause[m] = 'rows'
        elif (g.k_nb != g.k_j).any():
            cause[m] = 'mkey_version'
        elif (g.smi_nb != g.smi_j).any():
            cause[m] = 'smiles'
        elif (g.e1_nb != g.e1_j).any():
            cause[m] = 'e1_flag'
        elif (g.s_nb != g.s_j).any():
            cause[m] = 's_value'
        else:
            cause[m] = 'other'
    for m in diff:
        cause.setdefault(m, 'other')
    r['cause'] = {c: sum(1 for v in cause.values() if v == c) for c in ('rows', 'mkey_version', 'smiles', 'e1_flag', 's_value', 'other')}
    r['ex'] = {m: cause[m] for m in diff[:10]}
    r['other_zero'] = bool(r['cause']['other'] == 0)
    return r


def g4(lane, run, J):
    import p125_identity as P1
    from casmi.metric import metric_key  # noqa: F401  (P1.mk_fill が使う)
    W = wk(run)
    L = json.load(open(os.path.join(W, 'p127/lists.json')))
    tr = pd.read_parquet(os.path.join(json.load(open(os.path.join(SM, run, 'run.json')))['comp'], 'truth.parquet'))
    P1.mk_fill(tr.smiles.tolist() + [s for a in L.values() for v in a.values() for s in v])
    truth = {str(m): P1.mk(s) for m, s in zip(tr.molecule_id, tr.smiles)}
    lay = pd.read_parquet(os.path.join(PR, 'p125/c0/formula/per_mol.parquet'))
    lay = lay[lay.lane == lane].copy(); lay['molecule_id'] = lay.molecule_id.astype(str)
    pm = J['pm'].copy()
    pm['layer'] = lay.set_index('molecule_id').layer.reindex(pm.index)
    pm['rr_replay'] = np.where((pm.tpos_1 >= 1) & (pm.tpos_1 <= 25), 1.0 / np.maximum(pm.tpos_1, 1), 0.0)
    pm['rr_replay_c'] = np.where((pm.tpos_c >= 1) & (pm.tpos_c <= 25), 1.0 / np.maximum(pm.tpos_c, 1), 0.0)
    for nm in ('on', 'off'):
        x = P1.rr_of(L[nm], truth); pm['nb_' + nm] = pm.index.map(x)
    assert pm[['nb_on', 'nb_off']].notna().all().all(), (lane, '正解の無い分子')
    out = {}
    for ly, g in pm.groupby(pm.layer.fillna('?')):
        out[ly] = dict(n=int(len(g)), nb_on=float(g.nb_on.mean()), replay=float(g.rr_replay.mean()), on_minus_replay=float((g.nb_on - g.rr_replay).mean()),
                       off_minus_replay_c=float((g.nb_off - g.rr_replay_c).mean()), on_minus_off_nb=float((g.nb_on - g.nb_off).mean()),
                       guard_replay=float((g.rr_replay - g.rr_replay_c).mean()), moved=float(((g.nb_on - g.rr_replay).abs() > 1e-9).mean()))
    out['_all'] = dict(n=int(len(pm)), on_minus_replay=float((pm.nb_on - pm.rr_replay).mean()), on_minus_off_nb=float((pm.nb_on - pm.nb_off).mean()))
    out['_over_line'] = [ly for ly, v in out.items() if not ly.startswith('_') and abs(v['on_minus_replay']) > 0.003]
    return out


def s4_cells():
    import p127_make_nb as M
    a = [''.join(c['source']) for c in json.load(open(NB_P125B))['cells']]
    b = [''.join(c['source']) for c in json.load(open(NB_P127))['cells']]
    heads = (M.H_L, M.H_C, M.H_H)
    ins = [i for i, c in enumerate(b) if c.startswith(heads)]
    rest = [c for i, c in enumerate(b) if i not in ins]
    changed = [i for i, (x, y) in enumerate(zip(a, rest)) if x != y]
    two = False
    if len(changed) == 1:
        x = a[changed[0]]
        two = x.replace(M.LOADED_DS_OLD, M.LOADED_DS_NEW).replace(M.LOADED_P_OLD, M.LOADED_P_NEW) == rest[changed[0]]
    r = dict(n_p125b=len(a), n_p127=len(b), inserted=ins, len_eq=len(rest) == len(a), changed=changed, loaded_two_replacements=bool(two),
             sha_p125b=sha256(NB_P125B)[:12], sha_p127=sha256(NB_P127)[:12])
    r['pass'] = bool(r['len_eq'] and len(ins) == 3 and len(changed) == 1 and two)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub', action='store_true')
    ap.add_argument('--runs', default=','.join(RUNS))
    ap.add_argument('--skip-s1', action='store_true')
    a = ap.parse_args()
    if a.sub:
        return sub_check()
    global np, pd
    import numpy as np
    import pandas as pd
    os.makedirs(EV, exist_ok=True)
    rep = dict(lines=LINES)
    B, rep['m4'] = boosters()
    runs = a.runs.split(',')
    lanes = [r for r in runs if r in LANES6]
    import p125_identity as P1
    P1.mk_load()
    J = judge_tables(lanes, B)
    rep['judge_rebuild'] = {l: v['chk'] for l, v in J.items()}
    print('[p127 id] 判定の表の作り直し', rep['judge_rebuild'], flush=True)
    rep['runs'] = {}
    for run in runs:
        r, loc = nb_run(run, B)
        if run in J:
            r['G2prime'] = g2prime(run, loc, J[run])
            r['G4'] = g4(run, run, J[run])
        rep['runs'][run] = r
        print('[p127 id]', run, json.dumps({k: r[k] for k in ('G0_pass', 'G1_pass', 'G2_pass', 'G3_pass', 'n_used', 'n_fire', 'm6')}, default=str),
              json.dumps(r.get('G2prime', {}).get('cause'), default=str), flush=True)
    del loc
    # m5: .venv_fwd (NB の rdkit) で submission.csv の stereo 除去を照合
    subprocess.run([os.path.join(ROOT, '.venv_fwd/bin/python'), os.path.abspath(__file__), '--sub'], check=True)
    rep['sub'] = json.load(open(os.path.join(EV, 'sub.json')))
    rep['S4'] = s4_cells()
    fj = json.load(open(os.path.join(SM, 'fault/run.json')))
    rep['S5'] = dict(error=(fj.get('error') or '')[:300], fired='casmi26-p127-c のファイルが MANIFEST と違う' in (fj.get('error') or ''))
    e = rep['runs'].get('e180_400', {})
    secs = (e.get('run') or {}).get('secs')
    c127s = max((v['health'].get('secs_c127') or 0) for v in rep['runs'].values())
    rep['T'] = dict(e180_secs=secs, p125_e180_secs=LINES['T']['p125_e180_secs'], c127_secs_max=c127s,
                    pass_=bool(secs is not None and secs <= LINES['T']['p125_e180_secs'] + LINES['T']['slack'] and c127s <= LINES['T']['c127_max']),
                    secs={r: (v.get('run') or {}).get('secs') for r, v in rep['runs'].items()})
    if not a.skip_s1:
        import lightgbm as lgb
        from c125 import feat as CF
        P1.SM = SM
        B5 = {arm: [lgb.Booster(model_file=os.path.join(P1.MODELS, f'{arm}_s{sd}.txt')) for sd in CF.SEEDS] for arm in CF.ARMS}
        CF.check_boosters(B5)
        rep['S1'] = {}
        for l in lanes:
            x = P1.nb_lane(l, B5)
            rep['S1'][l] = dict(S1_gate=x['S1_gate'], S2_pass=x['S2_pass'], S1_pass=x['S1']['S1_pass'], mkey_version_rows=x['S1']['mkey_version_rows'],
                                mkey_version_mols=x['S1']['mkey_version_mols'], S1prime=x['S1prime'], S2=x['S2'], S3=x['S3'])
            print('[p127 id] S1', l, x['S1_gate'], x['S2_pass'], flush=True)
    R = rep['runs']
    rep['summary'] = dict(
        G0=all(v['G0_pass'] for v in R.values()), G1=all(v['G1_pass'] for v in R.values()), G2=all(v['G2_pass'] for v in R.values()),
        G3=all(v['G3_pass'] for v in R.values()), sub=all(v.get('pass') for v in rep['sub'].values() if v.get('sub')),
        judge_rebuild=all(v['pass'] for v in rep['judge_rebuild'].values()),
        G2prime_other_zero=all(v['G2prime']['other_zero'] for v in R.values() if 'G2prime' in v),
        G4_over=[(r, v['G4']['_over_line']) for r, v in R.items() if 'G4' in v and v['G4']['_over_line']],
        S1=all(v['S1_gate'] and v['S2_pass'] for v in rep.get('S1', {}).values()) if 'S1' in rep else None,
        S4=rep['S4']['pass'], S5=rep['S5']['fired'], T=rep['T']['pass_'], m4_guard_same=rep['m4']['guard_same'],
        pred_max_abs=max(max(v['pred']['s']['max_abs'], v['pred']['r']['max_abs']) for v in R.values()),
        hidden_fire_frac={r: round(v['G2']['fire_frac'], 4) for r, v in R.items()}, noe_over_used={r: round(v['G2']['noe_over_used'], 3) for r, v in R.items()})
    json.dump(rep, open(os.path.join(EV, 'identity.json'), 'w'), indent=1, ensure_ascii=False, default=str)
    print('[p127 id] summary', json.dumps(rep['summary'], ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
