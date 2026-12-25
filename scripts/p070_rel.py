"""PROP-070 の部品 = 昇格の構造証拠の条件 rel > 250 → rel > 150 の文字列 (唯一の場所)。提出 NB の生成 (p070_make_nb.py) と offline smoke (p070_smoke.py) がここから読む。

移植元: 公開 seyitkaangunes/casmi26-e006-pubchem-promo-rel-150-lb-0-446 v2 の cell 17 の 1 行 (`or (rel > 150.0)`)。
本線 casmi26-p068-src の 2 か所を置き換える:
  - code 11 (cell 17、採点経路): 昇格条件の `(rel > 250.0)` → `(rel > 150.0)` (コメント行も)
  - code 12 (PROP-033 の A+p4 配線検査、commit だけ): 数えの `_rel > 250.0` → `_rel > 150.0`
健全性セル (code 12 の後・fraggap の前、採点経路は変えない):
  - commit: IPython の入力履歴 `In` から cell 17 の文字列を取り出し、合成の te・PC・BASE・COMP の名前空間 (一時 dir) で exec して、
    rel 200 の分子が昇格し rel 120 の分子が merge のままになることを確かめる (条件式の写しに当てる同語反復を避ける、設計レビュー R5)
  - hidden: cell 17 の出力 (submission.csv) で、rel が (150, 250] の分子の 1 位が PubChem の 1 位になっていることと、
    stats['promoted'] = 旧条件 ∪ 新条件 の会計を確かめる。band の分子 0 は warn (記録だけ)
  - 落ちるときは submission.csv を消してから assert (途中の版が黙って採点される経路を塞ぐ、PROP-068 B2 の型)
"""

TAG = '# [PROP-070 追加'
C11_OLD = ('        # rel > 250 captures confident PubChem outliers that popularity alone misses\n'
           '        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):\n')
C11_NEW = ('        # rel > 250 captures confident PubChem outliers that popularity alone misses\n'
           '        # [PROP-070 置換] rel promotion threshold 150.0 (公開 seyit rel150 v2 の 1 行、ledger submission-p070-rule)\n'
           '        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 150.0):\n')
C12_OLD = ('        _n_old += int(_old); _n_rel += int(_rel > 250.0); _n_new += int(_old or _rel > 250.0)\n'
           '    _A4 = dict(n_mol=int(te.molecule_id.nunique()), promote_old=_n_old, promote_new=_n_new, rel_gt_250=_n_rel, merge=dict(stats))\n')
C12_NEW = ('        _n_old += int(_old); _n_rel += int(_rel > 150.0); _n_new += int(_old or _rel > 150.0)   # [PROP-070 置換] 250 → 150\n'
           '    _A4 = dict(n_mol=int(te.molecule_id.nunique()), promote_old=_n_old, promote_new=_n_new, rel_gt_150=_n_rel, merge=dict(stats))\n')
C11_HEAD = '# [PROP-033 置換 A+p4'
C12_HEAD = '# [PROP-033 追加] arm A+p4 の配線検査'

HEALTH = '''# [PROP-070 追加] 昇格の条件 rel > 150 の健全性 — 記録してから assert する。採点の経路は変えない (落ちるときは submission.csv を消す)
import tempfile as _tf70, shutil as _sh70
_bad70, _warn70 = [], []
P70 = dict(mode='hidden' if IS_RERUN else 'commit')
_REL70_NEW, _REL70_OLD = 150.0, 250.0
def _rel70(p):
    return (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] if np.isfinite(p['best_pool_fz']) else 1e9
if not IS_RERUN:
    # commit: 可視 12 分子は全分子が library 一致で昇格の分岐に入らない → 実行した cell 17 の文字列を合成の名前空間で回す
    _hist = globals().get('In') or globals().get('_ih') or []
    _c17 = [c for c in _hist if isinstance(c, str) and c.startswith('# [PROP-033 置換 A+p4')]
    P70['c17_found'] = len(_c17)
    if not _c17:
        _bad70.append('入力履歴 (In) に cell 17 が無い')
    else:
        _d70 = _tf70.mkdtemp(prefix='p070_'); _cwd70 = os.getcwd()
        try:
            _mids = ['syn_rel200', 'syn_rel120', 'syn_rel300']
            os.makedirs(os.path.join(_d70, 'comp'), exist_ok=True)
            pd.DataFrame({'molecule_id': _mids, 'smiles': 'CCO'}).to_csv(os.path.join(_d70, 'comp', 'sample_submission.csv'), index=False)
            _B = {m: (['CCO' + 'C' * (i + 1), 'CCCO', 'CCCCO'], [f'kb{i}a', f'kb{i}b', f'kb{i}c'], 0.5) for i, m in enumerate(_mids)}
            _P = {m: dict(pc=['c1ccccc1O', 'c1ccccc1N'], pc_keys=[f'kp{i}a', f'kp{i}b'], pc_fz=[0.0, -1.0], fz_top=r, best_pool_fz=0.0,
                          S=0.0, top_pop=0.0) for i, (m, r) in enumerate(zip(_mids, (200.0, 120.0, 300.0)))}
            _ns = dict(np=np, pd=pd, os=os, json=json, time=time, T0=time.time(), te=pd.DataFrame({'molecule_id': _mids}),
                       BASE=_B, PC=_P, COMP=os.path.join(_d70, 'comp'), LIB_TAU=LIB_TAU, REL_TH=REL_TH,
                       SLOTS_AGG=SLOTS_AGG, SLOTS_GENTLE=SLOTS_GENTLE, CLAW_ICE_HEALTH='syn', CLAW_GL_HEALTH='syn',
                       n_err=0, MAN={'families': None}, dev='cpu', torch=None)
            os.chdir(_d70)
            import contextlib as _cl70, io as _io70
            with _cl70.redirect_stdout(_io70.StringIO()):
                exec(_c17[-1], _ns)
            _s = dict(zip(*pd.read_csv('submission.csv')[['molecule_id', 'smiles']].values.T))
            _top = {m: _s[m].split(';')[0] for m in _mids}
            P70['synthetic'] = dict(top1=_top, promoted=int(_ns['stats']['promoted']))
            if not (_top['syn_rel200'] == 'c1ccccc1O' and _top['syn_rel300'] == 'c1ccccc1O' and _top['syn_rel120'] != 'c1ccccc1O'
                    and _ns['stats']['promoted'] == 2):
                _bad70.append(f'合成の陽性対照が合わない (rel 200・300 は昇格、120 は merge のはず) {P70["synthetic"]}')
        except Exception as _e70:
            _bad70.append(f'合成の陽性対照の実行に失敗 {_e70!r}')
        finally:
            os.chdir(_cwd70); _sh70.rmtree(_d70, ignore_errors=True)
else:
    # hidden: cell 17 の出力で、(150, 250] の分子の 1 位 = PubChem の 1 位、promoted の会計
    _s70 = dict(zip(pd.read_csv('submission.csv').molecule_id.astype(str), pd.read_csv('submission.csv').smiles.astype(str)))
    _n_old = _n_band = _n_band_ok = _n_elig = 0
    for _m in te.molecule_id.unique():
        _p = PC.get(_m); _lm = BASE.get(_m, ([], [], 0.0))[2]
        if _p is None or not _p['pc'] or _lm >= LIB_TAU:
            continue
        _n_elig += 1
        _S = _p.get('S'); _pt = float(_p.get('top_pop') or 0.0); _r = _rel70(_p)
        _o = (_S is not None and float(_S) > S_TAU and _pt >= POP_TAU) or _r > _REL70_OLD
        _n_old += int(_o)
        if not _o and _REL70_NEW < _r <= _REL70_OLD:
            _n_band += 1
            _n_band_ok += int(_s70.get(str(_m), '').split(';')[0] == _p['pc'][0])
    P70.update(n_eligible=_n_elig, promoted_old_rule=_n_old, band_150_250=_n_band, band_top1_is_pc0=_n_band_ok, merge=dict(stats))
    if _n_band_ok != _n_band:
        _bad70.append(f'(150, 250] の分子の 1 位が PubChem の 1 位でない ({_n_band_ok}/{_n_band})')
    if stats['promoted'] != _n_old + _n_band:
        _bad70.append(f'promoted の会計が合わない ({stats["promoted"]} vs 旧 {_n_old} + band {_n_band})')
    if _n_band == 0:
        _warn70.append('hidden で rel (150, 250] の分子が 0 (配線は会計で確認、効き目は 0)')
P70['warn'] = _warn70
json.dump(P70, open('p070_health.json', 'w'), indent=1, default=str)
print('[p070] HEALTH', json.dumps(P70, default=str), flush=True)
print('[p070] HEALTH_FAIL' if _bad70 else '[p070] HEALTH_OK', _bad70, _warn70, flush=True)
if _bad70 and os.path.exists('submission.csv'):
    os.remove('submission.csv')
assert not _bad70, _bad70
'''
