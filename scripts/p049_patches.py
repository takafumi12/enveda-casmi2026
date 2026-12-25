"""PROP-049: 提出 NB に入れるパッチの文字列 (A-pos = MH の spectrum がある分子では posnon を FPNet に入れない)。

scripts/p049_make_nb.py (NB の生成) と scripts/p049_patch_test.py (手元の単体検査) が同じ文字列を使う。
規則は PROP-049 §2.1 と同じ: MH = '[M+H]+'、neg = 末尾 '-'、それ以外の正イオン (posnon) を外す。MH が無い分子は全 spectrum のまま。
"""

# ---- engine 2 (prvsiyan 系、攻め cell 8 / 規約系統 cell 4 の casmi_engine.py) ------------------------------------------
E2_OLD = ("            zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),\n"
          "                                         list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),\n"
          "                                         ces, modes)")
E2_NEW = ("            _nl49 = sub.adduct.isna().to_numpy(); _ad49 = np.asarray([str(x) for x in sub.adduct], dtype=str)  # [PROP-049] A-pos: MH があれば posnon を FPNet に入れない (adduct 欠測の行は判定せず残す)\n"
          "            _k49 = ((_ad49 == '[M+H]+') | np.char.endswith(_ad49, '-') | _nl49) if (_ad49 == '[M+H]+').any() else np.ones(len(_ad49), bool)\n"
          "            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p049_e2_sel.txt'), 'a') as _f49:\n"
          "                _f49.write(f'{mid}\\t{int(_k49.sum())}\\t{len(_k49)}\\n')\n"
          "            zlog = pv_fp.molecule_logits(models, [s_ for s_, k_ in zip(specs, _k49) if k_], sub.precursor_mz.values.astype(np.float32)[_k49],\n"
          "                                         list(_ad49[_k49]), list(sub.instrument_type.astype(str).values[_k49]),\n"
          "                                         ces[_k49], modes[_k49])")


def e2_patch_code(var):
    """ENG_FILES / E2_SRC (dict の変数名 var) の casmi_engine.py を書き換えるコード (ファイルに書き出す前に置く)。"""
    return (f"# [PROP-049 追加] engine 2 の FPNet に入れる spectrum を A-pos で選ぶ (それ以外の段は全 spectrum のまま)\n"
            f"_E2_OLD49 = {E2_OLD!r}\n"
            f"_E2_NEW49 = {E2_NEW!r}\n"
            f"assert {var}['casmi_engine.py'].count(_E2_OLD49) == 1, 'PROP-049: engine 2 の置換先が 1 か所でない'\n"
            f"{var}['casmi_engine.py'] = {var}['casmi_engine.py'].replace(_E2_OLD49, _E2_NEW49)\n"
            f"print('[p049] engine 2 patch OK', flush=True)\n")


# ---- Ahmed PubChem channel (攻め cell 10 の RUNNER) ------------------------------------------------------------------
PC_REPL = [
    ("    tasks, extra = [], {}\n",
     "    tasks, extra = [], {}\n    X49 = set(); N49 = dict(mol=0, exposed=0, x_none=0)  # [PROP-049]\n"),
    ("        spectra = spectra[:16]\n        try:\n            z = pc.molecule_logits(bank, spectra)\n",
     "        _ad49 = [str(s['adduct']) for s in spectra]  # [PROP-049] A-pos の選択 (判断は全 spectrum の z、list の中身と順は選んだ z)\n"
     "        _sx49 = [s for s, a in zip(spectra, _ad49) if a == '[M+H]+' or a.endswith('-') or s['adduct'] is None] if '[M+H]+' in _ad49 else spectra\n"
     "        _exp49 = len(_sx49) < len(spectra)\n"
     "        spectra = spectra[:16]\n        try:\n            z = pc.molecule_logits(bank, spectra)\n"
     "            zx49 = pc.molecule_logits(bank, _sx49[:16]) if _exp49 else None\n"),
    ("        tasks.append((mid, target, z))\n",
     "        tasks.append((mid, target, z))\n        N49['mol'] += 1\n"
     "        if _exp49:\n            N49['exposed'] += 1\n"
     "            if zx49 is None:\n                N49['x_none'] += 1\n"
     "            else:\n                X49.add(mid); tasks.append((mid + '|p049x', target, zx49))\n"),
    ("            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), top_pop=d.get('top_pop', 0.0), **extra[mid])\n",
     "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), top_pop=d.get('top_pop', 0.0), **extra[mid[:-6] if mid.endswith('|p049x') else mid])\n"),
    ("    json.dump(res, open(OUT, 'w'))\n",
     "    # [PROP-049] 露出分子: list の中身と順 (pc・pc_fz・pc_keys) を選んだ z の結果に、判断の入力 (fz_top・S・top_pop・best_pool_fz) は全 spectrum の z のまま\n"
     "    N49['merged'] = 0; N49['base_fz_top_none'] = 0\n"
     "    for m49 in sorted(X49):\n"
     "        rx = res.pop(m49 + '|p049x', None)\n"
     "        if rx is None or m49 not in res:\n            continue\n"
     "        if res[m49]['fz_top'] is None and res[m49]['pc_fz']:\n"
     "            res[m49]['fz_top'] = res[m49]['pc_fz'][0]; N49['base_fz_top_none'] += 1\n"
     "        res[m49].update(pc=rx['pc'], pc_fz=rx['pc_fz'], pc_keys=rx['pc_keys'], p049_x=True)\n"
     "        N49['merged'] += 1\n"
     "    assert not any(k.endswith('|p049x') for k in res), 'PROP-049: 選んだ z の list が残った'\n"
     "    json.dump(N49, open(os.path.join(os.path.dirname(OUT), 'p049_pc_sel.json'), 'w'))\n"
     "    print('[p049] pubchem selection', N49, flush=True)\n"
     "    json.dump(res, open(OUT, 'w'))\n"),
]


def pc_patch_code():
    lines = ["# [PROP-049 追加] PubChem channel の runner: 露出分子は z を 2 つ作る (判断 = 全 spectrum、list = A-pos)",
             f"_PC_REPL49 = {PC_REPL!r}",
             "for _o49, _n49 in _PC_REPL49:",
             "    assert RUNNER.count(_o49) == 1, ('PROP-049: RUNNER の置換先が 1 か所でない', _o49[:60])",
             "    RUNNER = RUNNER.replace(_o49, _n49)",
             "print('[p049] pubchem runner patch OK', flush=True)", ""]
    return "\n".join(lines)


# ---- engine 1 (Ahmed v4n、攻め: cell 13 の後に置く) -------------------------------------------------------------------
E1_CELL = r'''# [PROP-049 追加] engine 1 の FPNet (FP bank の M ブロックと V1FE.model_views の A/B/D) に入れる spectrum を A-pos で選ぶ。
# library・analog・生成・断片などは全 spectrum のまま。Engine.run の該当 2 行だけを文字列で置き換える (一致数を assert)
import inspect as _in49, re as _re49
import casmi.engine as _ce49
import v1engine as _v149
P049_E1 = dict(m_calls=0, m_filtered=0, mv_calls=0, mv_filtered=0)


def _p049_sel(spectra, _k=None):
    ads = [str(s['adduct']) for s in spectra]
    out = [s for s, a in zip(spectra, ads) if a == '[M+H]+' or a.endswith('-') or s['adduct'] is None] if '[M+H]+' in ads else list(spectra)
    if _k:
        P049_E1[_k + '_calls'] += 1
        P049_E1[_k + '_filtered'] += int(len(out) < len(spectra))
    return out


_src49 = _in49.getsource(_ce49.Engine.run).replace('\r\n', '\n')
_ind49 = len(_src49) - len(_src49.lstrip(' '))
_src49 = '\n'.join(l[_ind49:] if l.startswith(' ' * _ind49) else l for l in _src49.split('\n'))
_src49, _n1 = _re49.subn(r"for s in spectra:(\s+)pm, pi = fpnet\.prep_peaks", r"for s in _p049_sel(spectra, 'm'):\1pm, pi = fpnet.prep_peaks", _src49)
_o2 = "grp = [s for s in spectra if s['mode'] == md]"
_n2 = _src49.count(_o2)
assert _n1 == 1 and _n2 == 1, ('PROP-049: engine 1 の置換先', _n1, _n2)
_src49 = _src49.replace(_o2, "grp = [s for s in _p049_sel(spectra) if s['mode'] == md]")
_g49 = dict(_ce49.__dict__)
_g49['_p049_sel'] = _p049_sel
exec(compile(_src49, _ce49.__file__ + ':p049', 'exec'), _g49)
_ce49.Engine.run = _g49['run']
_v6o49 = _v149.v6_items
_v149.v6_items = lambda spectra: _v6o49(_p049_sel(spectra, 'mv'))
print('[p049] engine 1 patch OK', flush=True)
'''

# ---- 健全性 (攻め、最後に置く) ---------------------------------------------------------------------------------------
ATK_HEALTH = r'''# [PROP-049 追加] A-pos の配線の健全性 — 記録してから assert する。採点の経路は変えない
_e2f49 = '/kaggle/working/eng/p049_e2_sel.txt'
_e2l49 = [l.split('\t') for l in open(_e2f49).read().splitlines()] if os.path.exists(_e2f49) else []
_e2m49 = {}
for _r49 in _e2l49:
    _e2m49[_r49[0]] = (int(_r49[1]), int(_r49[2]))
_pcs49 = json.load(open('/kaggle/working/p049_pc_sel.json')) if os.path.exists('/kaggle/working/p049_pc_sel.json') else {}
_te49 = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'adduct'])
_ex49 = _te49.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a)) and any(str(x).endswith('+') and x != '[M+H]+' for x in a))
_unk49 = sorted(set(_te49.adduct.astype(str)) - {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M-H]-',
                                                  '[M+CH2O2-H]-', '[M+Cl]-', '[M-H2O-H]-'})
_H49 = dict(n_mol=int(_te49.molecule_id.nunique()), exposed_expected=int(_ex49.sum()), exposed_frac=float(_ex49.mean()),
            e1=P049_E1, e2_rows=len(_e2l49), e2_mols=len(_e2m49), e2_exposed=sum(1 for k, n in _e2m49.values() if k < n),
            pc=_pcs49, unknown_adducts=_unk49)
json.dump(_H49, open('p049_health.json', 'w'), indent=1, default=str)
print('[p049] HEALTH', json.dumps(_H49, default=str), flush=True)
_b49 = []
if _H49['e2_mols'] < 0.9 * _H49['n_mol']: _b49.append('engine 2 の選択の記録が分子数に足りない')
if not (0.95 * _H49['exposed_expected'] <= _H49['e2_exposed'] <= _H49['exposed_expected']): _b49.append(f"engine 2 の露出 {_H49['e2_exposed']} が期待 {_H49['exposed_expected']} と合わない")
if not _pcs49 or not (0.95 * _H49['exposed_expected'] <= _pcs49.get('exposed', -1) <= _H49['exposed_expected']) or _pcs49.get('merged', -1) + _pcs49.get('x_none', 0) != _pcs49.get('exposed'):
    _b49.append(f'PubChem の露出の記録が合わない {_pcs49}')
if P049_E1['m_calls'] == 0 or P049_E1['mv_calls'] == 0: _b49.append('engine 1 の選択が呼ばれていない')
if _H49['exposed_expected'] > 0 and (P049_E1['m_filtered'] == 0 or P049_E1['mv_filtered'] == 0): _b49.append('engine 1 で選択が 1 回も効いていない')
if IS_RERUN and not (0.10 <= _H49['exposed_frac'] <= 0.45): _b49.append(f"hidden の露出の割合が想定の帯の外 {_H49['exposed_frac']:.3f}")
assert not _b49, f'[p049] HEALTH NG: {_b49}'
print('[p049] HEALTH_OK', flush=True)
'''

# ---- 規約系統 (casmi.a_infer.predict の前に置く) ----------------------------------------------------------------------
CONS_CELL = r'''# [PROP-049 追加] 自前の FPNet (F100 の対・A の FPNet) に入れる spectrum を A-pos で選ぶ (資産の casmi は書き換えず、呼び出しを包む)
#  - F100 の対 (pubfp.pair_logits): 分子ごとに選んだ行だけで計算 (merged も選んだ行から)。外した行は選んだ行の平均で埋める (下で使わない)
#  - unit_features: FPNet 4 列 (fp_ll_mean・fp_ll_max・_rk・_gap) を選んだ行だけで作り直す (features.py と同じ式)
#  - pubchem_list・a_fpnet_top: 直前の unit_features と同じ分子の、選んだ行の logits だけを渡す
import numpy as _np49
import casmi.channels.pubfp as _pf49
import casmi.pubchem_cands as _pcc49
import casmi.pubchem_rank as _pcr49
from casmi.fp import loglik as _ll49
_t49 = test.reset_index(drop=True)
_nl49 = _t49['adduct'].isna().to_numpy()   # adduct 欠測の行は判定せず残す (件数は P049_C に記録)
_ad49 = _np49.asarray([str(x) for x in _t49['adduct']], dtype=str)
_hasmh49 = _t49.assign(_m49=_ad49 == '[M+H]+').groupby('molecule_id', sort=False)['_m49'].transform('any').to_numpy()
P049_KEEP = ~_hasmh49 | (_ad49 == '[M+H]+') | _np49.char.endswith(_ad49, '-') | _nl49
P049_C = dict(adduct_null=int(_nl49.sum()), pair_calls=0, pair_groups_filtered=0, uf_calls=0, uf_filtered=0, pcl_filtered=0, top_filtered=0, rows_dropped=int((~P049_KEEP).sum()))
_CUR49 = {}
_pair0 = _pf49.pair_logits


def _pair49(groups, nets, device='cpu'):
    P049_C['pair_calls'] += 1
    sel = [g[P049_KEEP[g.index.to_numpy()]] for g in groups]
    out, st = _pair0(sel, nets, device)
    full = _np49.zeros((sum(len(g) for g in groups), out.shape[1]), _np49.float32)
    a = b = 0
    for g, s in zip(groups, sel):
        o = out[b:b + len(s)]
        k = P049_KEEP[g.index.to_numpy()]
        full[a:a + len(g)][k] = o
        if (~k).any():
            full[a:a + len(g)][~k] = o.mean(0)
            P049_C['pair_groups_filtered'] += 1
        a += len(g); b += len(s)
    assert b == len(out)
    st = dict(st, no_input_rows=int((_np49.abs(full).sum(1) == 0).sum()))   # 埋めた行も数える (呼ぶ側の assert と合わせる)
    return full, st


_pf49.pair_logits = _pair49
_uf0 = a_infer.unit_features


def _uf49(cu, rows, lib_q, ana_q, L, fp, fp_model=None):
    k = P049_KEEP[_np49.asarray(rows)]
    _CUR49['k'] = k
    P049_C['uf_calls'] += 1
    f = _uf0(cu, rows, lib_q, ana_q, L, fp, fp_model)
    if k.all():
        return f
    P049_C['uf_filtered'] += 1
    pids = cu['pidx'].to_numpy()
    bits = _np49.unpackbits(fp_model[pids], axis=1)[:, :L.shape[1]] if fp_model is not None else None
    assert bits is not None, 'PROP-049: fp_model が無い (6,930 bit 前提)'
    Ls = L[k]
    ll = _np49.stack([_ll49(Ls[j], bits) for j in range(len(Ls))], 1)
    f['fp_ll_mean'], f['fp_ll_max'] = ll.mean(1), ll.max(1)
    v = f['fp_ll_mean'].fillna(f['fp_ll_mean'].min() if f['fp_ll_mean'].notna().any() else 0)
    f['fp_ll_mean_rk'] = v.rank(ascending=False, method='min')
    f['fp_ll_mean_gap'] = v - v.max()
    return f


a_infer.unit_features = _uf49
_pcl0 = _pcc49.pubchem_list


def _pcl49(ix, masses, LA, LP, *a, **kw):
    k = _CUR49['k']
    assert len(k) == len(LA) == len(LP), 'PROP-049: pubchem_list の行数が直前の分子と違う'
    if not k.all():
        P049_C['pcl_filtered'] += 1
        LA, LP = LA[k], LP[k]
    return _pcl0(ix, masses, LA, LP, *a, **kw)


_pcc49.pubchem_list = _pcl49
_top0 = _pcr49.a_fpnet_top


def _top49(LP, bits, k=5):
    kk = _CUR49['k']
    assert len(kk) == len(LP), 'PROP-049: a_fpnet_top の行数が直前の分子と違う'
    if not kk.all():
        P049_C['top_filtered'] += 1
        LP = LP[kk]
    return _top0(LP, bits, k)


_pcr49.a_fpnet_top = _top49
print('[p049] own FPNet patch OK', P049_C, flush=True)
'''

CONS_HEALTH = r'''# [PROP-049 追加] A-pos の配線の健全性 — 記録してから assert する
_e2f49 = os.path.join(WORK, 'eng', 'p049_e2_sel.txt')
_e2m49 = {}
for _l49 in (open(_e2f49).read().splitlines() if os.path.exists(_e2f49) else []):
    _r49 = _l49.split('\t'); _e2m49[_r49[0]] = (int(_r49[1]), int(_r49[2]))
_ex49 = _t49.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a.astype(str))) and any(str(x).endswith('+') and x != '[M+H]+' for x in a))
_H49 = dict(n_mol=int(_t49.molecule_id.nunique()), exposed_expected=int(_ex49.sum()), exposed_frac=float(_ex49.mean()),
            own=P049_C, e2_mols=len(_e2m49), e2_exposed=sum(1 for k, n in _e2m49.values() if k < n))
STATS['p049'] = _H49
json.dump(_H49, open(os.path.join(WORK, 'p049_health.json'), 'w'), indent=1, default=str)
print('[p049] HEALTH', json.dumps(_H49, default=str), flush=True)
_b49 = []
if _H49['e2_mols'] < 0.9 * _H49['n_mol']: _b49.append('engine 2 の選択の記録が分子数に足りない')
if not (0.95 * _H49['exposed_expected'] <= _H49['e2_exposed'] <= _H49['exposed_expected']): _b49.append(f"engine 2 の露出 {_H49['e2_exposed']} が期待 {_H49['exposed_expected']} と合わない")
if P049_C['pair_calls'] == 0 or P049_C['uf_calls'] < 0.9 * _H49['n_mol']: _b49.append('自前 FPNet の選択が呼ばれていない')
if P049_C['pair_groups_filtered'] != P049_C['pair_calls'] * _H49['exposed_expected'] or P049_C['uf_filtered'] != _H49['exposed_expected']:
    _b49.append(f"自前 FPNet の露出の数が合わない {P049_C} vs {_H49['exposed_expected']}")
assert not _b49, f'[p049] HEALTH NG: {_b49}'
print('[p049] HEALTH_OK', flush=True)
'''
