"""PROP-067 配線の確認 (§6.9、ledger submission-p067-wire-rule) の部品の文字列 (唯一の場所)。

LB 0.425 を付けた casmi26-p067-src v2 の 37 セルに対して、変えるのは健全性の 2 か所だけ (採点の経路は変えない):
  HEALTH_W (旧 [p067] HEALTH を置き換え、cell 15 = ICE/GL の直後):
    ① 重み: GL_PKG = 差し替え先・ckpt の sha256 = F25_s1・写した package の .py が公式と同じ・runner の meta に `GLACIER loaded`
       (log_tail は最後の 40 行なので、hidden で行が流れたときは meta の t_load と n_pred > 0 で代える。commit では行そのものを要求)
    ② 適用対象への被覆率: 分母 = gl_items (候補があり [M+H]+ の spectrum を持つ分子 = GL の対象)、分子 = 有限の点が 1 本でも付いた
       分子 / 候補の本数でも同じく。線 0.95 (PROP-071 の GL_HEALTH と同じ定義、ただし NaN は付いていない側に数える)。
       adduct ごとの分子数・対象 / 非対象 (候補なし・[M+H]+ なし) の内訳を残す
    ③ 欠けの理由: 対象の分子・候補のうち点が無いものを理由ごとに数える (GL の段の例外・runner の error・plan の例外・score の例外・
       時間切れ・NaN・その他 / 候補は None・NaN・runner の結果に無い)。runner の n_pred_fail・n_feat_fail・n_bad_smiles も。
       線 (事前に固定): **止めるのは ② の被覆率 0.95 だけ**。時間切れ・例外が 0 でなければ `[p067w] NOTE` に記録し止めない
       (止めると hidden の ~5 h を失う。損の上限は被覆率の線で 5% × GL の寄与 0.0185 ≈ 0.001 に抑えられる)
    ④ 公式との点の差 (commit だけ): 同じ gl_items を公式の package で採点し、同じ候補の点の差 (最大・中央値・変化した割合) を出す。
       変化した割合 > 0 を assert (= FT の重みが実際に効いている)。hidden では重いので回さない
  POST_W (新規、N0F2 の健全性 [p062] HEALTH の直後):
    ① N0F2 の 2 回目の GL も同じ package・FT の重み・`GLACIER loaded` (commit では cell 15 と合わせて 2 回)
    ③ 点が欠けた対象の分子の落ち先 (ICE・fraggap・元の順) と、N0F2 の GL の被覆 (記録のみ、[p062] HEALTH が 0.9 で見ている)
両セルとも、記録 → print → 失敗なら submission.csv を消して assert。
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p067_nbcells import HEALTH  # noqa: E402,F401  (置き換え元、make_nb が照合する)

GL_MIN = 0.95
P62_HEALTH_HEAD = '# [PROP-062 追加] 式をまたぐ GLACIER の健全性'

HEALTH_W = f'''# [PROP-067 §6.9 置換] 配線の確認の健全性 (ledger submission-p067-wire-rule) — 記録してから assert。採点の経路は変えない
# ① 重み ② 適用対象 (gl_items) への被覆率 ③ 欠けの理由 ④ 公式との点の差 (commit だけ)。止めるのは ① と ② (線 {GL_MIN}) と commit の ④
import math as _mt67, statistics as _st67, glob as _gb67
from collections import Counter as _Cn67
_W67 = dict(mode='hidden' if IS_RERUN else 'commit')
_bad67, _note67 = [], []
_gi67 = globals().get('gl_items') or []
_gs67 = GL_SCORES if isinstance(GL_SCORES, dict) else {{}}
def _fin67(v):
    return isinstance(v, (int, float)) and _mt67.isfinite(v)
def _meta67(d):
    _f = os.path.join(d, 'gl_out.json.meta.json')
    return json.load(open(_f)) if os.path.exists(_f) else {{}}
def _loaded67(m):
    """runner が重みを読んだ証拠: log_tail の `GLACIER loaded` 行 (流れていれば meta の t_load と n_pred > 0)"""
    n = sum('GLACIER loaded' in str(l) for l in (m.get('log_tail') or []))
    alt = m.get('t_load') is not None and (m.get('n_pred') or 0) > 0 and len(m.get('log_tail') or []) >= 40
    return n, ('line' if n else ('meta(t_load,n_pred)' if alt else 'none'))
# ① 重み
_W67.update(gl_pkg=globals().get('GL_PKG'), expected=P67_GL_PKG, ckpt_sha=_sha67(os.path.join(P67_GL_PKG, 'ckpt', 'glacier.pt')))
_py67 = sorted(os.path.relpath(p, _src67) for p in _gb67.glob(os.path.join(_src67, '**', '*.py'), recursive=True))
_W67['pkg_py_same_as_official'] = bool(_py67) and all(_sha67(os.path.join(P67_GL_PKG, p)) == _sha67(os.path.join(_src67, p)) for p in _py67)
_m67 = _meta67('/kaggle/working/gl_work')
_W67['gl1_loaded_lines'], _W67['gl1_loaded_evidence'] = _loaded67(_m67)
_W67['gl1_meta'] = {{k: _m67.get(k) for k in ('status', 'n_mols', 'n_mols_covered', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred',
                                             'n_pred_fail', 'n_feat_fail', 'n_bad_smiles', 't_load', 'seconds', 'pred_per_s')}}
_W67['gl1_n_errors'] = len(_m67.get('errors') or [])
_W67['gl_health'] = str(globals().get('CLAW_GL_HEALTH'))
if _W67['gl_pkg'] != P67_GL_PKG: _bad67.append('[p067] cell 15 の GL_PKG が差し替え先でない')
if _W67['ckpt_sha'] != P67_FT_SHA: _bad67.append('[p067] GL_PKG の重みが FT でない')
if not _W67['pkg_py_same_as_official']: _bad67.append('[p067w] 写した package の .py が公式と違う')
if _W67['gl1_loaded_evidence'] == 'none' or (not IS_RERUN and not _W67['gl1_loaded_lines']):
    _bad67.append(f"[p067w] cell 15 の GL の runner が重みを読んだ証拠が無い ({{_W67['gl1_loaded_evidence']}})")
# ② 適用対象への被覆率 (分母 = gl_items) と adduct の内訳
_ad67 = {{}}
for _m, _a in zip(te.molecule_id.astype(str), te.adduct.astype(str)):
    _ad67.setdefault(_m, set()).add(_a)
_it67 = {{str(_it['mid']) for _it in (globals().get('items') or [])}}
_tg67 = {{str(_it['mid']) for _it in _gi67}}
_W67['adduct_mols'] = dict(_Cn67(_a for _s in _ad67.values() for _a in _s).most_common())
_W67['split'] = dict(test_mols=len(_ad67), with_mh=sum('[M+H]+' in _s for _s in _ad67.values()),
                     without_mh=sum('[M+H]+' not in _s for _s in _ad67.values()), with_cands=len(_it67),
                     target=len(_tg67), nontarget_mh_no_cands=sum(1 for _m, _s in _ad67.items() if '[M+H]+' in _s and _m not in _it67),
                     nontarget_cands_no_mh=len(_it67 - _tg67))
_W67['n_gl_items'] = len(_gi67)
_W67['gl_mols_scored'] = sum(1 for _it in _gi67 if any(_fin67(v) for v in (_gs67.get(str(_it['mid'])) or {{}}).values()))
_W67['gl_cands'] = sum(len(_it['cands']) for _it in _gi67)
_W67['gl_cands_scored'] = sum(1 for _it in _gi67 for _c in _it['cands'] if _fin67((_gs67.get(str(_it['mid'])) or {{}}).get(_c)))
_W67['gl_mol_frac'] = round(_W67['gl_mols_scored'] / max(len(_gi67), 1), 4)
_W67['gl_cand_frac'] = round(_W67['gl_cands_scored'] / max(_W67['gl_cands'], 1), 4)
_W67['gl_min'] = {GL_MIN}
if not _gi67 or not _W67['gl_mols_scored']: _bad67.append('[p067] GL の点が 0 分子 (GL が落ちて公式も FT も使われていない)')
elif _W67['gl_mol_frac'] < {GL_MIN} or _W67['gl_cand_frac'] < {GL_MIN}:
    _bad67.append(f"[p067w] GL の被覆率が線 {GL_MIN} 未満 (分子 {{_W67['gl_mols_scored']}}/{{len(_gi67)}}・候補 {{_W67['gl_cands_scored']}}/{{_W67['gl_cands']}})")
# ③ 欠けの理由
_er67 = [str(e) for e in (_m67.get('errors') or [])]
_pe67 = {{e.split(':')[0] for e in _er67 if ': plan' in e}}
_se67 = {{e.split(':')[0] for e in _er67 if ': score' in e}}
_rm67, _rc67, P67W_UNSCORED = _Cn67(), _Cn67(), []
for _it in _gi67:
    _mid = str(_it['mid']); _g = _gs67.get(_mid) or {{}}
    if any(_fin67(v) for v in _g.values()):
        for _c in _it['cands']:
            _v = _g.get(_c, '__missing__')
            if _v == '__missing__': _rc67['cand_not_in_result'] += 1
            elif _v is None: _rc67['cand_none'] += 1
            elif not _fin67(_v): _rc67['cand_nonfinite'] += 1
        continue
    if _W67['gl_health'].startswith('GL FAILED') or not _gs67: _r = 'gl_stage_exception'
    elif not _m67: _r = 'no_meta (subprocess killed?)'
    elif _m67.get('status') in ('error', 'bad_input'): _r = 'runner_error'
    elif _mid in _pe67: _r = 'plan_exception'
    elif _mid in _se67: _r = 'score_exception'
    elif _m67.get('status') == 'budget': _r = 'timeout'
    elif any(v is not None for v in _g.values()): _r = 'nonfinite'
    else: _r = 'none_other (plan 空・SMILES 全却下・有限の類似度なし)'
    _rm67[_r] += 1; _rc67[_r] += len(_it['cands']); P67W_UNSCORED.append(_mid)
_W67['unscored_mols_by_reason'] = dict(_rm67)
_W67['unscored_cands_by_reason'] = dict(_rc67)
_hard67 = {{k: v for k, v in _rm67.items() if k != 'none_other (plan 空・SMILES 全却下・有限の類似度なし)'}}
if _hard67 or _m67.get('status') not in ('ok', None) or _W67['gl1_n_errors']:
    _note67.append(f"時間切れ・例外あり (止めない、線は被覆率だけ): 分子 {{_hard67}}・status {{_m67.get('status')}}・errors {{_W67['gl1_n_errors']}}")
# ④ 公式との点の差 (commit だけ)
_W67['vs_official'] = 'skipped (hidden)'
if not IS_RERUN:
    _t = time.time()
    _off67 = gl_fuse.run_gl(_src67, _gi67, workdir='/kaggle/working/gl_work_off', device='cuda', budget_s=900,
                            site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
    _d67 = [abs(_gs67[_m][_c] - _off67[_m][_c]) for _m in _gs67 for _c in (_gs67[_m] or {{}})
            if _fin67(_gs67[_m][_c]) and _fin67((_off67.get(_m) or {{}}).get(_c))]
    _W67['vs_official'] = dict(n_common=len(_d67), max_abs=round(max(_d67), 6) if _d67 else None,
                               median_abs=round(_st67.median(_d67), 6) if _d67 else None,
                               frac_changed=round(sum(d > 1e-6 for d in _d67) / max(len(_d67), 1), 4),
                               official_loaded=_loaded67(_meta67('/kaggle/working/gl_work_off'))[1], secs=round(time.time() - _t, 1))
    if not _d67 or _W67['vs_official']['frac_changed'] <= 0:
        _bad67.append(f"[p067w] 公式の点と変わらない / 比べられない (FT の重みが効いていない) {{_W67['vs_official']}}")
json.dump(_W67, open('/kaggle/working/p067_health.json', 'w'), indent=1, default=str)
print('[p067] health', json.dumps(_W67, default=str, ensure_ascii=False), flush=True)
print(f"[p067w] GL coverage mol {{_W67['gl_mols_scored']}}/{{len(_gi67)}} = {{_W67['gl_mol_frac']}} | cand {{_W67['gl_cands_scored']}}/{{_W67['gl_cands']}} = {{_W67['gl_cand_frac']}} | line {GL_MIN}", flush=True)
print('[p067w] weights', _W67['ckpt_sha'][:12], 'py_same', _W67['pkg_py_same_as_official'], 'loaded', _W67['gl1_loaded_evidence'], _W67['gl1_loaded_lines'], flush=True)
print('[p067w] split', _W67['split'], 'adducts', _W67['adduct_mols'], flush=True)
print('[p067w] unscored', _W67['unscored_mols_by_reason'], _W67['unscored_cands_by_reason'], flush=True)
print('[p067w] vs_official', _W67['vs_official'], flush=True)
for _n in _note67: print('[p067w] NOTE', _n, flush=True)
print('[p067] HEALTH_FAIL' if _bad67 else '[p067] HEALTH_OK', _bad67, flush=True)
if _bad67 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad67, _bad67
'''

POST_W = '''# [PROP-067 §6.9 追加] N0F2 の後の健全性 (ledger submission-p067-wire-rule) — 記録してから assert。採点の経路は変えない
# ① 2 回目の GL (gl_work2) も FT の package を読んだか (commit では `GLACIER loaded` が cell 15 と合わせて 2 回) ③ 点が欠けた対象の分子の落ち先
_P67W = dict(mode='hidden' if IS_RERUN else 'commit')
_badp67 = []
_m267 = _meta67('/kaggle/working/gl_work2')
_P67W['gl2_ran'] = bool(P62.get('n_items'))
_P67W['gl2_loaded_lines'], _P67W['gl2_loaded_evidence'] = _loaded67(_m267)
_P67W['loaded_lines_total'] = _W67['gl1_loaded_lines'] + _P67W['gl2_loaded_lines']
_P67W['gl_pkg_at_n0f2'] = globals().get('GL_PKG')
_P67W['ckpt_sha_at_n0f2'] = _sha67(os.path.join(P67_GL_PKG, 'ckpt', 'glacier.pt'))
_P67W['gl2'] = dict({k: _m267.get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred_fail', 'seconds')},
                    p62_n_cand=P62.get('n_cand'), p62_n_scored=P62.get('n_scored'), n_errors=len(_m267.get('errors') or []))
if _P67W['gl_pkg_at_n0f2'] != P67_GL_PKG: _badp67.append('[p067w] N0F2 の GL_PKG が差し替え先でない')
if _P67W['ckpt_sha_at_n0f2'] != P67_FT_SHA: _badp67.append('[p067w] N0F2 の時点で重みが FT でない')
if _P67W['gl2_ran'] and _P67W['gl2_loaded_evidence'] == 'none': _badp67.append('[p067w] N0F2 の GL の runner が重みを読んだ証拠が無い')
if not IS_RERUN and _P67W['gl2_ran'] and _P67W['loaded_lines_total'] != 2:
    _badp67.append(f"[p067w] commit で GLACIER loaded が {_P67W['loaded_lines_total']} 回 (cell 15 と N0F2 の 2 回のはず)")
# ③ 落ち先: 対象 (gl_items) で GL の点が無い分子 → ICE の点があれば ICE (PROP-042 ①)、無ければ fraggap (PROP-060)、どちらも無ければ元の順
_dst67 = _Cn67()
for _mid in P67W_UNSCORED:
    _ice = ICE_SCORES.get(_mid, {}) if isinstance(ICE_SCORES, dict) else {}
    _dst67['ice' if any(v is not None for v in _ice.values()) else ('fraggap' if FRAG_GAP.get(_mid) else 'base_order')] += 1
_P67W['unscored_target_fallback'] = dict(_dst67)
_P67W['p042_q1_eligible'] = P42_H.get('q1_eligible'); _P67W['p060_n_eligible'] = P60_H.get('n_eligible')
json.dump(_P67W, open('/kaggle/working/p067w_post.json', 'w'), indent=1, default=str)
print('[p067w] POST', json.dumps(_P67W, default=str, ensure_ascii=False), flush=True)
print('[p067w] POST_FAIL' if _badp67 else '[p067w] POST_OK', _badp67, flush=True)
if _badp67 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _badp67, _badp67
'''
