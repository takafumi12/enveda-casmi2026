"""PROP-086 gate 0 段 0 の再生 (.venv_fwd、rdkit 2025.3.6)。規則 experiments/evidence/p086-prereg/rules.json (sha256 1868c942…)。

本線 p071 の全段の再生 (PROP-076/079 の仕組み: p079_replay.build_inputs で入力を 1 回作り、腕ごとに提出 NB のセルを exec) に、
昇格の条件と PubChem 枠の順を変えた腕を通す。engine 2 の list は本線の保存物のまま (変えない)。
合意 = 枠の c15 順の 1 位 (cell 22 の p['pc'][0]) が、混ぜた採点の engine 2 の list (PROP-085 e2k25 の eng_lists.json、40 本) で 2 位以内。

腕 (セルへの足し方):
  none : 本線 (identity: v4/c19/xf/post = p076 の保存物)
  P+   : cell 22 の昇格の条件に ' or _ag86(mid, p)'。さらに cell 22 の後ろに改修版の cell 24 (hidden の会計 + 合意) と新しい健全性セルを
         足して IS_RERUN True (hidden の分岐) で exec する (identity (5))
  P0 / Pall / A- : cell 22 の条件を False / True / (旗) and 合意
  R    : cell 18 (c15) の末尾で枠を RRF(c15 順, engine 2 の順 (保守)) に並べ替える
  Rb   : cell 18 の前の枠 (pc・pc_keys・pc_form) を engine 2 の順 (保守) にし、pc_fz を −(位置) に替える
出力: data/processed/p086/{agree,order,replay}/<panel>/
--base p084 (U7、PROP-084 採用時、規則 p086-prereg + experiments/evidence/p086-prereg/rules_u7.json): engine 2 の list = PROP-084 の
  data/processed/p084/e2/pcl/<panel>/eng_lists.json、GL/ICE = 保存物 ∪ PROP-071 の追加 ∪ PROP-084 の追加 (data/processed/p084/g0/<panel>/{gl,ice}_add)、
  合意・engine 2 の順 = scripts/p086_e2.py --base p084 の出力 (data/processed/p086/e2p84/e2k25/<panel>/{p086_agree.json,p085_inj.pkl})。
  identity (1) の参照 = PROP-084 の再生の new:r150 (対象の分子) と p076 (engine 2 の list が p071 と同じ分子)。出力 data/processed/p086/replay_p084/
usage:
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p086_replay.py --panel e180_400
"""
import argparse, copy, json, os, pickle, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = os.path.join(ROOT, 'data/processed/p086')
P85 = os.path.join(ROOT, 'data/processed/p085')
PCW = {'mb116': 'data/processed/p042/local/mb116', 'e180_400': 'data/processed/p042/local/e180_400_ref',
       'e180_rest1172': 'data/processed/p042/local/e180_rest1172_ref'}
ARMS = ('none', 'P+', 'P0', 'Pall', 'A-', 'R', 'Rb')
AGREE_TH = 2
KRR = 3.0

COND_OLD = "        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 150.0):\n"
COND_NEW = {
    'P+': "        if ((S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 150.0)) or _ag86(mid, p):   # [PROP-086 P+]\n",
    'A-': "        if ((S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 150.0)) and _ag86(mid, p):   # [PROP-086 A-]\n",
    'P0': "        if False and (rel > 150.0):   # [PROP-086 神託 P0]\n",
    'Pall': "        if True or (rel > 150.0):   # [PROP-086 神託 Pall]\n",
}
AG_DEFS = '''
# [PROP-086 追加] engine 2 の合意 (枠の 1 位が混ぜた採点の engine 2 の list で AGREE_TH86 位以内)。引けた/引けないを数える
import json as _j86
_AG86 = _j86.load(open(_AG86_PATH))
AGREE_TH86 = 2
_AG86_STATS = dict(lookup=0, found=0, resolved=0, agree=0)


def _ag86_peek(mid, p):
    d = _AG86.get(str(mid))
    if not d or not p.get('pc'):
        return None
    t = p['pc'][0]
    if t not in d['inj']:
        return None
    return d['rank'].get(t, 99) <= AGREE_TH86


def _ag86(mid, p):
    _AG86_STATS['lookup'] += 1
    d = _AG86.get(str(mid))
    if d and d.get('inj'):
        _AG86_STATS['found'] += 1
    a = _ag86_peek(mid, p)
    if a is not None:
        _AG86_STATS['resolved'] += 1
    _AG86_STATS['agree'] += int(bool(a))
    return bool(a)
'''
# 改修版 cell 24 (hidden の会計に合意で新しく昇格した分子を足す)。元のセルへの文字列置換 (各 1 回を assert)
C24_REPL = [
    ("    _n_old = _n_band = _n_band_ok = _n_elig = 0\n", "    _n_old = _n_band = _n_band_ok = _n_elig = _n_ag86 = _n_ag86_ok = 0\n"),
    ("            _n_band_ok += int(_s70.get(str(_m), '').split(';')[0] == _p['pc'][0])\n",
     "            _n_band_ok += int(_s70.get(str(_m), '').split(';')[0] == _p['pc'][0])\n"
     "        if not _o and not (_r > _REL70_NEW) and _ag86_peek(_m, _p):   # [PROP-086] 合意で新しく昇格\n"
     "            _n_ag86 += 1\n"
     "            _n_ag86_ok += int(_s70.get(str(_m), '').split(';')[0] == _p['pc'][0])\n"),
    ("    P70.update(n_eligible=_n_elig, promoted_old_rule=_n_old, band_150_250=_n_band, band_top1_is_pc0=_n_band_ok, merge=dict(stats))\n",
     "    P70.update(n_eligible=_n_elig, promoted_old_rule=_n_old, band_150_250=_n_band, band_top1_is_pc0=_n_band_ok, merge=dict(stats),\n"
     "               agree86=_n_ag86, agree86_top1_is_pc0=_n_ag86_ok)\n"
     "    if _n_ag86_ok != _n_ag86:\n"
     "        _bad70.append(f'合意で昇格した分子の 1 位が PubChem の 1 位でない ({_n_ag86_ok}/{_n_ag86})')\n"),
    ("    if stats['promoted'] != _n_old + _n_band:\n        _bad70.append(f'promoted の会計が合わない ({stats[\"promoted\"]} vs 旧 {_n_old} + band {_n_band})')\n",
     "    if stats['promoted'] != _n_old + _n_band + _n_ag86:\n        _bad70.append(f'promoted の会計が合わない ({stats[\"promoted\"]} vs 旧 {_n_old} + band {_n_band} + 合意 {_n_ag86})')\n"),
]
HEALTH86 = '''
# [PROP-086 追加] 合意の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので帯で見る
_bad86 = []
_elig86 = sum(1 for _m in te.molecule_id.unique() if (PC.get(_m) or {}).get('pc') and BASE.get(_m, ([], [], 0.0))[2] < LIB_TAU)
P86 = dict(stats=dict(_AG86_STATS), eligible=_elig86, promoted=int(stats['promoted']))
P86['found_rate'] = _AG86_STATS['found'] / max(1, _AG86_STATS['lookup'])
P86['new_promoted_rate'] = _AG86_STATS['agree'] / max(1, _elig86)
if _AG86_STATS['lookup'] == 0:
    _bad86.append('合意を引いた分子が 0 (配線)')
if P86['found_rate'] < 0.95:
    _bad86.append(f"合意の表に分子が無い率が高い (found {P86['found_rate']:.3f} < 0.95)")
if not (0.005 <= P86['new_promoted_rate'] <= 0.30):
    _bad86.append(f"合意で新しく昇格した率が帯 [0.005, 0.30] の外 ({P86['new_promoted_rate']:.4f})")
json.dump(P86, open('p086_health.json', 'w'), indent=1, default=str)
print('[p086] HEALTH', json.dumps(P86, default=str), flush=True)
print('[p086] HEALTH_FAIL' if _bad86 else '[p086] HEALTH_OK', _bad86, flush=True)
if _bad86 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad86, _bad86
'''


def pc_raw(panel):
    return json.load(open(os.path.join(ROOT, PCW[panel], 'kroot/kaggle/working/pc_lists.json')))


def build_agree(panel):
    """合意の表 (rules の file_format)。list の順位 = e2k25 の engine 2 の list の位置 (1 始まり、40 本の中だけ)"""
    E = json.load(open(os.path.join(P85, 'e2', 'e2k25', panel, 'eng_lists.json')))
    X = pickle.load(open(os.path.join(P85, 'e2', 'e2k25', panel, 'p085_inj.pkl'), 'rb'))['rec']
    A = {}
    for m, r in X.items():
        inj = list(r['inj_smiles'])
        if not inj:
            continue
        s = set(inj)
        A[str(m)] = dict(inj=inj, rank={x: i + 1 for i, x in enumerate(E[m]['smiles']) if x in s})
    assert A and sum(len(v['rank']) for v in A.values()) > 0, panel
    return A, X


def e2_order(raw, rec):
    """engine 2 の順 (保守): 注入でない候補を生の順で先頭、その後に注入の候補を blend の順位の昇格順"""
    br = dict(zip(rec['inj_smiles'], rec['inj_blend_rank']))
    return [s for s in raw if s not in br] + sorted(br, key=lambda s: br[s])


def rrf(a, b):
    sc = {}
    for lst in (a, b):
        for i, s in enumerate(lst):
            sc[s] = sc.get(s, 0.0) + 1.0 / (KRR + i + 1)
    return sorted(sc, key=lambda s: (-sc[s], a.index(s)))


R_HOOK = '''
# [PROP-086 腕 R] cell 18 の後の枠を RRF(c15 順, engine 2 の順) に並べ替える (pc_fz[0] は元の値)
import json as _j86r
_E2O86 = _j86r.load(open(_E2O86_PATH))
_nR86 = 0
for _m86, _p86 in PC.items():
    _o2 = _E2O86.get(str(_m86))
    if not _o2 or not _p86.get('pc'):
        continue
    _a = list(_p86['pc'])
    assert set(_o2) == set(_a), ('R: 枠の集合が違う', _m86)
    _sc = {}
    for _lst in (_a, _o2):
        for _i, _s in enumerate(_lst):
            _sc[_s] = _sc.get(_s, 0.0) + 1.0 / (3.0 + _i + 1)
    _new = sorted(_sc, key=lambda _s: (-_sc[_s], _a.index(_s)))
    _ix = [_a.index(_s) for _s in _new]
    _fz0 = _p86['pc_fz'][0]
    _p86['pc'] = [_a[_i] for _i in _ix]; _p86['pc_keys'] = [_p86['pc_keys'][_i] for _i in _ix]
    _p86['pc_fz'] = [_fz0] + [_p86['pc_fz'][_i] for _i in _ix][1:]
    _nR86 += int(_new[0] != _a[0])
print('[p086 R] top changed', _nR86)
'''


def build_agree_p84(panel):
    d = os.path.join(OUT, 'e2p84', 'e2k25', panel)
    A = json.load(open(os.path.join(d, 'p086_agree.json')))
    X = pickle.load(open(os.path.join(d, 'p085_inj.pkl'), 'rb'))['rec']
    chk = json.load(open(os.path.join(d, 'p086_check.json')))
    assert chk.get('ok') is True and chk.get('base') == 'p084', ('U7: engine 2 (p084) の check が ok でない', chk)
    assert A and sum(len(v['rank']) for v in A.values()) > 0, panel
    return A, X


def stage_replay(panels, base='p071'):
    import pandas as pd
    import rdkit
    assert rdkit.__version__ == '2025.03.6', rdkit.__version__
    import p070_gate0 as G
    import p076_funnel as F
    import p079_replay as P79
    cells0 = F.code_cells()
    workers = int(os.environ.get('CASMI_MAX_WORKERS', '8'))
    i15 = F.one(cells0, '# --- CLAW FIX')
    i22 = F.one(cells0, '# [PROP-033 置換 A+p4')
    i24 = F.one(cells0, '# [PROP-070 追加] 昇格の条件 rel > 150 の健全性')
    assert cells0[i22].count(COND_OLD) == 1
    for panel in panels:
        t0 = time.time()
        od = os.path.join(OUT, 'replay' if base == 'p071' else 'replay_p084', panel)
        assert not os.path.exists(os.path.join(od, 'p086_variants.parquet')), f'{od} に出力が既にある'
        os.makedirs(os.path.join(od, 'comp'), exist_ok=True)
        A, X = build_agree(panel) if base == 'p071' else build_agree_p84(panel)
        ad = os.path.join(OUT, 'agree' if base == 'p071' else 'agree_p084'); os.makedirs(ad, exist_ok=True)
        ag_path = os.path.join(ad, f'{panel}.json'); json.dump(A, open(ag_path, 'w'))
        raw = pc_raw(panel)
        E2O = {m: e2_order(raw[m]['pc'], X[m]) for m in X if raw.get(m, {}).get('pc') and X[m]['inj_smiles']}
        for m, o in E2O.items():
            assert sorted(o) == sorted(raw[m]['pc']), m
        e2o_path = os.path.join(ad, f'{panel}_e2order.json'); json.dump(E2O, open(e2o_path, 'w'))
        I = P79.build_inputs(panel, workers)
        if base == 'p084':
            import p071_replay as R71
            E84 = json.load(open(os.path.join(ROOT, 'data/processed/p084/e2/pcl', panel, 'eng_lists.json')))
            assert set(I['mids']) <= set(E84), 'p084 の engine 2 の list に無い分子'
            I['ENG'] = E84
            n84 = {}
            for name in ('gl', 'ice'):
                D = I['GL'] if name == 'gl' else I['ICE']; k = 0
                for m, d in R71._load_add(os.path.join(ROOT, 'data/processed/p084/g0', panel), name).items():
                    tg = D.setdefault(m, {})
                    for c, v in d.items():
                        if c not in tg:
                            tg[c] = v; k += 1
                n84[name] = k
            assert n84['gl'] > 0, n84
            I['meta']['n_added_p084'] = n84
        mids = I['mids']
        pd.DataFrame({'molecule_id': mids, 'smiles': 'CCO'}).to_csv(os.path.join(od, 'comp', 'sample_submission.csv'), index=False)
        V76 = pd.read_parquet(os.path.join(F.OUT, panel, 'p076_variants.parquet'))
        S76 = {v: dict(zip(g.molecule_id.astype(str), g.smiles.astype(str))) for v, g in V76.groupby('variant')}
        if base == 'p084':      # identity (1) の参照: p084 の再生の new:r150 (対象の分子) で p076 を上書き。対象の外は engine 2 の list が p071 と同じ
            V84 = pd.read_parquet(os.path.join(ROOT, 'data/processed/p084/g0', panel, 'p084_variants.parquet'))
            E71l = json.load(open(os.path.join(ROOT, 'data/processed/p071/e2/new', panel, 'eng_lists.json')))
            cov = set()
            for st in ('v4', 'c19', 'xf', 'post'):
                g = V84[V84.variant == f'new:r150:{st}']
                for m, x in zip(g.molecule_id.astype(str), g.smiles.astype(str)):
                    S76[st][m] = x; cov.add(m)
            unc = [m for m in S76['post'] if m not in cov and I['ENG'].get(m) != E71l.get(m)]
            # PROP-084 の再生の対象は list の key が違う分子。key が同じで文字列だけ違う分子は参照が無いので identity の比較から外して数える
            NOREF = {m for m in unc if (I['ENG'].get(m) or {}).get('keys') == (E71l.get(m) or {}).get('keys')}
            strict = [m for m in unc if m not in NOREF]
            assert not strict, f'U7 identity の参照が無い分子 (list の key が p071 と違うのに p084 の再生に無い) {strict[:5]}'
        else:
            NOREF = set()

        P76 = pd.read_parquet(os.path.join(ROOT, 'experiments/evidence/p076-funnel/per_molecule.parquet'))
        P76 = P76[P76.panel == panel].set_index(P76[P76.panel == panel].molecule_id.astype(str))
        MI, allrows, metas, S = {}, [], {}, {}
        for arm in ARMS:
            cells = list(cells0)
            J = dict(I)
            hdr, rest = cells0[i22].split('\n', 1)
            defs = f"_AG86_PATH = {ag_path!r}\n" + AG_DEFS
            c22 = rest
            if arm in COND_NEW:
                c22 = c22.replace(COND_OLD, COND_NEW[arm])
            if arm == 'P+':
                c24 = cells0[i24]
                for old, new in C24_REPL:
                    assert c24.count(old) == 1, ('cell 24 の置換', old[:60], c24.count(old))
                    c24 = c24.replace(old, new)
                c22 = c22 + '\n' + c24 + '\n' + HEALTH86
            cells[i22] = hdr + '\n' + defs + c22
            if arm == 'R':
                cells[i15] = cells0[i15] + '\n' + f"_E2O86_PATH = {e2o_path!r}\n" + R_HOOK
            if arm == 'Rb':
                PCb = copy.deepcopy(I['PC'])
                n_rb = 0
                for m, o in E2O.items():
                    p = PCb.get(m)
                    if not p or not p.get('pc') or 'pc_form' not in p:
                        continue
                    ix = [p['pc'].index(s) for s in o]
                    assert p.get('fz_top') is not None, ('Rb: fz_top が None', m)
                    p['pc'] = [p['pc'][i] for i in ix]; p['pc_keys'] = [p['pc_keys'][i] for i in ix]
                    p['pc_form'] = [p['pc_form'][i] for i in ix]
                    p['pc_fz'] = [-float(k) for k in range(len(ix))]
                    n_rb += 1
                assert n_rb > 0
                J['PC'] = PCb
            try:
                rows, meta = P79.run_arm(panel, J, cells, arm, 1.0, False, set(), MI, od)
            except Exception as e:
                print(f'[p086 replay] {panel} {arm} FAILED {e!r}', flush=True)
                raise
            if arm == 'P+':
                L = open(os.path.join(od, f'exec_{arm}.log')).read()
                assert '[p070] HEALTH_OK' in L and '[p086] HEALTH_OK' in L, f'identity (5): {panel} P+ の hidden の健全性が通らない'
                meta['p086_health'] = json.load(open(os.path.join(od, 'p086_health.json')))
                meta['p070_health'] = json.load(open(os.path.join(od, 'p070_health.json')))
            allrows += rows
            S[arm] = {}
            for a, st, m, x in rows:
                S[arm].setdefault(st, {})[m] = x
            ic = {st: sum(S[arm][st][m] != S76[st][m] for m in mids if m not in NOREF) for st in ('v4', 'c19', 'xf', 'post')}
            meta['identity_noref'] = sorted(NOREF)
            meta['diff_vs_p076'] = ic
            metas[arm] = meta
            print(f'[p086 replay] {panel} {arm} {meta["secs"]}s diff_vs_p076 {ic}', flush=True)
            if arm == 'none':
                assert not any(ic.values()), f'identity (1): none が p076 と違う {ic}'
                # 期待の集合 (identity (2)) を none の c15 の枠から作る
                c15 = {m: [x for x in S['none']['pc_c15'][m].split(';') if x] for m in mids}
                gated = {m: I['BASE'][m][2] >= G.LIB_TAU for m in mids}
                haspc = {m: bool((I['PC'].get(m) or {}).get('pc')) for m in mids}
                flag = {m: bool(P76.at[m, 'promoted']) for m in mids}
                assert all(gated[m] == (P76.at[m, 'gate'] == 'untouched') for m in mids if haspc[m]), 'gate の定義が p076 と違う'

                def agree(m):
                    d = A.get(m)
                    if not d or not c15[m] or c15[m][0] not in d['inj']:
                        return False
                    return d['rank'].get(c15[m][0], 99) <= AGREE_TH
                ag = {m: agree(m) for m in mids}
                base = {m for m in mids if not gated[m] and haspc[m]}
                EXP = {'P+': {m for m in base if not flag[m] and ag[m]}, 'P0': {m for m in base if flag[m]},
                       'Pall': {m for m in base if not flag[m]}, 'A-': {m for m in base if flag[m] and not ag[m]}}
                metas['expected_sets'] = {k: len(v) for k, v in EXP.items()}
                json.dump({k: sorted(v) for k, v in EXP.items()}, open(os.path.join(od, 'expected_sets.json'), 'w'))
            elif arm in EXP:
                dv4 = {m for m in mids if S[arm]['v4'][m] != S['none']['v4'][m]}
                top1 = {m for m in mids if S[arm]['v4'][m].split(';')[0] != S['none']['v4'][m].split(';')[0]}
                assert dv4 <= EXP[arm] and top1 == EXP[arm], f'identity (2): {panel} {arm} v4 の差 {len(dv4)} 1 位の差 {len(top1)} 期待 {len(EXP[arm])}'
                out_set = [m for m in mids if m not in EXP[arm]]
                for st in ('v4', 'c19', 'xf', 'post'):
                    bad = [m for m in out_set if S[arm][st][m] != S['none'][st][m]]
                    assert not bad, f'identity (2): {panel} {arm} 集合の外の分子が {st} で動いた {bad[:3]}'
            else:   # R・Rb
                for m in mids:
                    a0 = set(x for x in S['none']['pc_c15'][m].split(';') if x)
                    a1 = set(x for x in S[arm]['pc_c15'][m].split(';') if x)
                    assert a0 == a1, f'identity (3): {panel} {arm} 枠の集合が違う {m}'
        pd.DataFrame(allrows, columns=['arm', 'variant', 'molecule_id', 'smiles']).to_parquet(os.path.join(od, 'p086_variants.parquet'), index=False)
        json.dump(dict(panel=panel, n_mol=len(mids), inputs=I['meta'], arms=metas, secs=round(time.time() - t0, 1)),
                  open(os.path.join(od, 'p086_meta.json'), 'w'), indent=1, default=str)
        print(f'[p086 replay] {panel} ALL DONE {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', action='append')
    ap.add_argument('--base', choices=['p071', 'p084'], default='p071')
    a = ap.parse_args()
    stage_replay(a.panel or ['e180_400', 'e180_rest1172', 'mb116'], a.base)
