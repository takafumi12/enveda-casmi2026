"""PROP-053: 提出 NB に入れるパッチの文字列 (X = WR1: MH のある分子で posnon の重みを Na・K 0 / NH4・H2O 0.25、merged は S_τ から)。

scripts/p053_make_nb.py (NB の生成) と scripts/p053_patch_test.py・p053_e1test.py (手元の単体検査) が同じ文字列を使う。
規則は PROP-053 §2.1・p053-tune の X と同じ (係数は直書き)。重みは adduct だけで決まる (WR1) ので、engine をまたいで同じ値になる。
  w_j = λ(adduct_j) (MH のある分子の posnon)、それ以外 1 → 分子の中で規格化
  S_τ = 極性ごとに w >= 0.45·max(同じ極性の w) − 1e-9 (WR1 では A-pos の選択と同じ集合)
  single 側 = Σ w_j z_j、merged・engine 1 の model_views = S_τ の spectrum から。重みが一様な分子は元の経路のまま (ビット一致)
攻めの Ahmed PubChem は変えない (承認 a)。
"""

W_SRC = r'''
P053_LAM = {'[M+Na]+': 0.0, '[M+K]+': 0.0, '[M+NH4]+': 0.25, '[M-H2O+H]+': 0.25, '[M-2H2O+H]+': 0.25}   # [PROP-053] X = WR1 (p053-tune)
P053_TAU = 0.45


def p053_w(adducts):
    """adduct の列 → (規格化した重み, S_τ の bool)。MH の無い分子・未知の adduct は重み 1。極性は末尾 '-' で判定。"""
    a = [str(x) for x in adducts]
    has = '[M+H]+' in a
    w = np.array([P053_LAM[x] if (has and x in P053_LAM) else 1.0 for x in a], np.float64)
    neg = np.array([x.endswith('-') for x in a], bool)
    keep = np.zeros(len(a), bool)
    for m in (neg, ~neg):
        if m.any():
            mx = w[m].max()
            keep[m] = (w[m] >= P053_TAU * mx - 1e-9) if mx > 0 else True
    s = w.sum()
    return (w / s if s > 0 else np.full(len(a), 1.0 / max(len(a), 1))), keep
'''

# ---- engine 2 (prvsiyan 系、攻め cell 8 / 規約系統 cell 4) -------------------------------------------------------------
PVFP_APPEND = "\n\n# ---- [PROP-053 追加] spectrum の重み付きの束ね方 (重みが一様な分子では使わない) ----\n" + W_SRC + r'''

def logits_batch_w53(P, nets, dev, prec, adduct, instr, ce, mode, w):
    """logits_batch と同じ入力の組み方で、spectrum の平均を重み付きにする (前処理で空の行は落として重みを規格化し直す)。"""
    keep = [i for i, (a, _) in enumerate(P) if len(a)]
    if not keep: return None
    ww = np.asarray(w, np.float64)[keep]
    ww = ww / ww.sum() if ww.sum() > 0 else np.full(len(keep), 1.0 / len(keep))
    P = [P[i] for i in keep]
    B = len(P); N = max(len(a) for a, _ in P)
    mz = np.zeros((B, N), np.float32); it = np.zeros((B, N), np.float32); pad = np.ones((B, N), bool)
    for i, (a, b) in enumerate(P):
        mz[i, :len(a)] = a; it[i, :len(b)] = b; pad[i, :len(a)] = False
    T = lambda x: torch.as_tensor(x, device=dev)
    args = (T(mz), T(it), T(pad),
            T(np.asarray(prec, np.float32)[keep]),
            T(np.array([ADDUCT_IX.get(a, ADDUCT_IX['<unk>']) for a in np.asarray(adduct, object)[keep]])),
            T(np.array([instr_family(s) for s in np.asarray(instr, object)[keep]])),
            T(np.asarray(ce, np.float32)[keep]),
            T(np.asarray(mode, np.float32)[keep]))
    with torch.no_grad():
        return np.mean([(n(*args).float().cpu().numpy().astype(np.float64) * ww[:, None]).sum(0).astype(np.float32) for n in nets], axis=0)


def molecule_logits_w53(models, specs, prec, adduct, instr, ce, mode, w, keep):
    """molecule_logits と同じ (single の平均 + merged の 1 本の平均)。single は重み付き、merged は keep (S_τ) の spectrum から。"""
    single, merged, dev = models
    out = []
    if single:
        P = [prep_peaks(a, b, p) for (a, b), p in zip(specs, prec)]
        za = logits_batch_w53(P, single, dev, prec, adduct, instr, ce, mode, w)
        if za is not None: out.append(za)
    if merged:
        ks = [i for i, k in enumerate(keep) if k]
        mz, it = merge_peaks([specs[i] for i in ks])
        pm = float(np.median(np.asarray(prec, np.float64)[ks]))
        P = [prep_peaks(mz, it, pm)]
        zb = logits_batch(P, merged, dev, [pm], [list(adduct)[ks[0]]], [list(instr)[ks[0]]], [25.0],
                          [float(np.mean(np.asarray(mode, np.float64)[ks]))])
        if zb is not None: out.append(zb)
    return np.mean(out, axis=0) if out else None
'''

E2_OLD = ("            zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),\n"
          "                                         list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),\n"
          "                                         ces, modes)")
E2_NEW = ("            _w53, _k53 = pv_fp.p053_w(list(sub.adduct.astype(str).values))  # [PROP-053] WR1 の重みと S_τ (一様なら元の経路)\n"
          "            _x53 = bool(np.ptp(_w53) > 0)\n"
          "            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p053_e2_w.txt'), 'a') as _f53:\n"
          "                _f53.write(f'{mid}\\t{int(_x53)}\\t{int(_k53.sum())}\\t{len(_k53)}\\t' + ','.join('%.4f' % _v for _v in _w53) + '\\n')\n"
          "            if _x53:\n"
          "                zlog = pv_fp.molecule_logits_w53(models, specs, sub.precursor_mz.values.astype(np.float32),\n"
          "                                                 list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),\n"
          "                                                 ces, modes, _w53, _k53)\n"
          "            else:\n"
          "                zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),\n"
          "                                             list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),\n"
          "                                             ces, modes)")


def e2_patch_code(var):
    """ENG_FILES / E2_SRC (dict の変数名 var) の casmi_engine.py・pv_fp.py を書き換えるコード (ファイルに書き出す前に置く)。"""
    return (f"# [PROP-053 追加] engine 2 の FPNet: single は WR1 の重み付き平均、merged は S_τ から (重みが一様な分子は元の経路)\n"
            f"_E2_OLD53 = {E2_OLD!r}\n"
            f"_E2_NEW53 = {E2_NEW!r}\n"
            f"_PV_APP53 = {PVFP_APPEND!r}\n"
            f"assert {var}['casmi_engine.py'].count(_E2_OLD53) == 1, 'PROP-053: engine 2 の置換先が 1 か所でない'\n"
            f"assert 'def molecule_logits(' in {var}['pv_fp.py'] and 'p053_w' not in {var}['pv_fp.py'], 'PROP-053: pv_fp.py の版が違う'\n"
            f"{var}['casmi_engine.py'] = {var}['casmi_engine.py'].replace(_E2_OLD53, _E2_NEW53)\n"
            f"{var}['pv_fp.py'] = {var}['pv_fp.py'] + _PV_APP53\n"
            f"print('[p053] engine 2 patch OK', flush=True)\n")


# ---- engine 1 (Ahmed v4n、攻め: cell 13 の後に置く) -------------------------------------------------------------------
E1_CELL = r'''# [PROP-053 追加] engine 1 の FPNet: FP bank の M ブロックは single の z と元素 head を WR1 の重み付き平均、極性ごとの merged は S_τ から。
# V1FE.model_views (fe A/B/D) は平均が下流の family にあるので S_τ の spectrum を渡す。library・analog・生成・断片などは全 spectrum のまま。
# Engine.run の 3 か所を文字列で置き換える (一致数を assert)。重みが一様な分子は元の式 (.mean(0)) のまま
import inspect as _in53, re as _re53
import numpy as np
import casmi.engine as _ce53
import v1engine as _v153
''' + W_SRC + r'''
P053_E1 = dict(mv_calls=0, mv_filtered=0, wmean_calls=0, wmean_weighted=0)   # merged の S_τ は wmean_weighted と同じ分子で効く


def _p053_sel(spectra, _k=None):
    _w, keep = p053_w([s['adduct'] for s in spectra])
    out = [s for s, k in zip(spectra, keep) if k]
    if _k:
        P053_E1[_k + '_calls'] += 1
        P053_E1[_k + '_filtered'] += int(len(out) < len(spectra))
    return out


def _p053_wmean(Z, spectra, _count=True):
    w, _keep = p053_w([s['adduct'] for s in spectra])
    if _count:
        P053_E1['wmean_calls'] += 1
    if np.ptp(w) == 0:
        return Z.mean(0)
    assert len(Z) == len(w), ('PROP-053: engine 1 の z の行数が spectrum と違う', len(Z), len(w))
    if _count:
        P053_E1['wmean_weighted'] += 1
    return (Z.astype(np.float64) * w[:, None]).sum(0).astype(Z.dtype)


_src53 = _in53.getsource(_ce53.Engine.run).replace('\r\n', '\n')
_ind53 = len(_src53) - len(_src53.lstrip(' '))
_src53 = '\n'.join(l[_ind53:] if l.startswith(' ' * _ind53) else l for l in _src53.split('\n'))
_R53 = [("grp = [s for s in spectra if s['mode'] == md]", "grp = [s for s in _p053_sel(spectra) if s['mode'] == md]"),
        ("z_single = zs.mean(0)", "z_single = _p053_wmean(zs, spectra)"),
        ("els.mean(0)", "_p053_wmean(els, spectra, False)")]
for _o53, _n53 in _R53:
    assert _src53.count(_o53) == 1, ('PROP-053: engine 1 の置換先', _o53, _src53.count(_o53))
    _src53 = _src53.replace(_o53, _n53)
_g53 = dict(_ce53.__dict__)
_g53.update(_p053_sel=_p053_sel, _p053_wmean=_p053_wmean)
exec(compile(_src53, _ce53.__file__ + ':p053', 'exec'), _g53)
_ce53.Engine.run = _g53['run']
_v6o53 = _v153.v6_items
_v153.v6_items = lambda spectra: _v6o53(_p053_sel(spectra, 'mv'))
print('[p053] engine 1 patch OK', flush=True)
'''

# ---- 健全性 (攻め、最後に置く) ---------------------------------------------------------------------------------------
ATK_HEALTH = r'''# [PROP-053 追加] WR1 の配線の健全性 — 記録してから assert する。採点の経路は変えない
_e2f53 = '/kaggle/working/eng/p053_e2_w.txt'
_e2m53 = {}
for _l53 in (open(_e2f53).read().splitlines() if os.path.exists(_e2f53) else []):
    _r53 = _l53.split('\t')
    _e2m53[_r53[0]] = (int(_r53[1]), int(_r53[2]), int(_r53[3]), [float(x) for x in _r53[4].split(',')])
_te53 = pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id', 'adduct'])
_ex53 = _te53.groupby('molecule_id').adduct.agg(lambda a: ('[M+H]+' in set(a.astype(str))) and any(str(x) in P053_LAM for x in a))
_unk53 = sorted(set(_te53.adduct.astype(str)) - {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M-H]-',
                                                  '[M+CH2O2-H]-', '[M+Cl]-', '[M-H2O-H]-'})
_wsum53 = max((abs(sum(v[3]) - 1.0) for v in _e2m53.values()), default=0.0)
_H53 = dict(n_mol=int(_te53.molecule_id.nunique()), exposed_expected=int(_ex53.sum()), exposed_frac=float(_ex53.mean()),
            multi_frac=float((_te53.groupby('molecule_id').size() >= 2).mean()),
            e1=P053_E1, e2_mols=len(_e2m53), e2_weighted=sum(v[0] for v in _e2m53.values()),
            e2_stau_dropped_mols=sum(1 for v in _e2m53.values() if v[1] < v[2]), e2_wsum_maxdev=_wsum53,
            pubchem_untouched=not os.path.exists('/kaggle/working/p049_pc_sel.json'), unknown_adducts=_unk53)
json.dump(_H53, open('p053_health.json', 'w'), indent=1, default=str)
print('[p053] HEALTH', json.dumps(_H53, default=str), flush=True)
_b53 = []
if _H53['e2_mols'] < 0.9 * _H53['n_mol']: _b53.append('engine 2 の重みの記録が分子数に足りない')
if not (0.95 * _H53['exposed_expected'] <= _H53['e2_weighted'] <= _H53['exposed_expected']): _b53.append(f"engine 2 の重み付きの分子 {_H53['e2_weighted']} が期待 {_H53['exposed_expected']} と合わない")
if _H53['e2_wsum_maxdev'] > 1e-3: _b53.append('engine 2 の重みの和が 1 でない')
if P053_E1['mv_calls'] == 0 or P053_E1['wmean_calls'] == 0: _b53.append('engine 1 の重み・選択が呼ばれていない')
if _H53['exposed_expected'] > 0 and (P053_E1['wmean_weighted'] == 0 or P053_E1['mv_filtered'] == 0): _b53.append('engine 1 で重みが 1 回も効いていない')
if not _H53['pubchem_untouched']: _b53.append('PubChem に 049 のパッチが残っている')
if IS_RERUN and not (0.10 <= _H53['exposed_frac'] <= 0.45): _b53.append(f"hidden の露出の割合が想定の帯の外 {_H53['exposed_frac']:.3f}")
assert not _b53, f'[p053] HEALTH NG: {_b53}'
print('[p053] HEALTH_OK', flush=True)
'''
