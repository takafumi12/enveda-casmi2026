"""PROP-145 段 ④: 提出 NB casmi26-p145-src を作る (push はしない)。土台 = PROP-143 の版 A の NB casmi26-p143-src (sha 803b9f03、Dataset casmi26-p143-c はそのまま使う)。

変えるのは 4 セル (NB 全体の番号、見出しで照合):
  1  (markdown) 版の注記
  21 (δ の重み・守りの Dataset) features.json の θ (2.1472、PROP-143) の assert の直後に P145 の定数 (w = 0.15、θ_off) を置き、P128_THETA_ON を θ_off に替える
  51 (δ のまとめた C と守り) 8 本の raw (_rw128) に w·pop0 を足し、確率を sigmoid で作り直す (手元の p145-s1 の off と同じ作り: seed ごとに sigmoid(raw + w·pop0) → 平均)。
     pop0 = C の表 (P125_F) の pop (A の表の log1p SID + log1p PMID、欠けは 0)。足す前に健全性 (pop の列が在る・全部欠けでない・値の範囲・pop の無い分子の割合 ≤ 10%・
     確率 = sigmoid(raw)) を記録 (p145_health.json) してから assert。ctab に pop0 の列を足す
  55 (δ と守りの健全性) hidden の θ の照合を θ_off に
θ_off = experiments/evidence/p145-smoke/nb_theta.json (scripts/p145/nb_theta.py、PROP-143 の final_theta と同じ手順を off の H の OOF で)
確かめ (どれかが落ちたら NB を書かない): 変えたセルがこの 4 つだけ・置換の元の数・全 code セルが compile できる・θ の古い値は cell 21 の features.json の assert にだけ残る
出力: data/processed/kaggle_push/casmi26-p145-src/{casmi26-p145.ipynb,kernel-metadata.json}、experiments/evidence/p145-smoke/{make_nb.json,nb_diff.txt,dataset.json}
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p145/make_nb.py
"""
import difflib, hashlib, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KP = PR / 'kaggle_push'
KA = PR / 'kaggle_assets'
EV = WT / 'experiments/evidence/p145-smoke'
BASE = KP / 'casmi26-p143-src/casmi26-p143.ipynb'
BASE_SHA = '803b9f0385856556b9141aeb1cf5fafab8a4c86510388fe6bfa5207d1958c905'
KID, NBN = 'casmi26-p145-src', 'casmi26-p145.ipynb'
DS = 'casmi26-p143-c'
DS_MAN_SHA = '759fe9eb46172f23ff281667734a827adabcb842a304252251204a6da1a0447c'
TH143 = '2.1472138640841756'
W = 0.15
CHG = [1, 21, 51, 55]
H = {21: '# [PROP-128] δ の重み・注入の器・守りの Dataset', 51: '# [PROP-128] δ のまとめた C と守り', 55: '# [PROP-128] δ と守りの健全性'}

A21 = ("assert P128_FJ.get('arm') == 'NP_full_Rfz' and P128_THETA_ON == 2.1472138640841756 and P128_FJ['n_trees'] == 178 and len(P128_FEATS) == 155 "
       "and len(P128_E1) == 126, ('[p128] features.json の形', P128_THETA_ON)\n")
B21 = A21 + """# [PROP-145 追加] off の腕: C の 8 本の raw に w·pop0 を足す (cell 51)。守りの θ は off の H の OOF で PROP-143 と同じ手順 (fit_x.theta_of、q50) で選び直した値
P145_W, P145_THETA, P145_THETA_C = {w!r}, {th!r}, P128_THETA_ON
P128_THETA_ON = P145_THETA
"""
A51 = "_rw128 = _np128.array([_b.predict(_X128, raw_score=True) for _b in P128_B])\n"
B51 = A51 + """# [PROP-145 追加] off の腕: seed ごとに raw' = raw + w·pop0、prob' = sigmoid(raw') (手元の p145-s1 と同じ作り)。pop0 = C の表の pop (A の表の log1p SID + log1p PMID、欠けは 0)。
# 足す前に健全性を記録してから assert (0 は配線切れと区別できないので数で見る)
_bad145 = []
if 'pop' not in P125_F.columns:
    _bad145.append('C の表に pop の列が無い')
    _pop145 = _np128.full(len(P125_F), _np128.nan)
else:
    _pop145 = pd.to_numeric(P125_F['pop'], errors='coerce').values.astype(float)
_p0145 = _np128.nan_to_num(_pop145, nan=0.0)
_fin145 = _np128.isfinite(_pop145)
_npm145 = pd.Series(_fin145).groupby(P125_F.molecule_id.astype(str).values).sum()
_win145 = P125_F.e1_rank.notna().values
_sig145 = float(_np128.max(_np128.abs(1.0 / (1.0 + _np128.exp(-_rw128)) - _pr128))) if _rw128.size else 0.0
P145 = dict(prop='PROP-145', w=P145_W, theta=P145_THETA, theta_c=P145_THETA_C, rows=int(len(_pop145)), na=float((~_fin145).mean()) if len(_pop145) else None,
            win_rows=int(_win145.sum()), na_win=float((~_fin145[_win145]).mean()) if _win145.any() else None,
            mols=int(len(_npm145)), mols_nopop=int((_npm145 == 0).sum()), changed_rows=int((_p0145 != 0).sum()),
            pop_min=float(_np128.min(_pop145[_fin145])) if _fin145.any() else None, pop_max=float(_np128.max(_pop145[_fin145])) if _fin145.any() else None,
            sigmoid_err=_sig145)
json.dump(P145, open('p145_health.json', 'w'), indent=1)
print('[p145] POP', json.dumps(P145), flush=True)
if not _fin145.any() or P145['changed_rows'] == 0:
    _bad145.append('pop が全部欠け (配線切れ)')
elif P145['pop_min'] < 0 or P145['pop_max'] > 40:
    _bad145.append(f"pop の値の範囲が log1p SID + log1p PMID でない [{P145['pop_min']}, {P145['pop_max']}]")
if P145['mols'] and P145['mols_nopop'] / P145['mols'] > 0.10:   # 手元の feat_r では pop の無い分子は 0〜2% (mm2a_0 8/394・EV1 15/1568)
    _bad145.append(f"pop の在る候補が 0 の分子 {P145['mols_nopop']} / {P145['mols']} > 10%")
if _sig145 >= 1e-6:
    _bad145.append(f'C の確率が sigmoid(raw) でない {_sig145}')
if _bad145:
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    raise AssertionError(('[p145]', _bad145))
_rw128 = _rw128 + P145_W * _p0145[None, :]
_pr128 = 1.0 / (1.0 + _np128.exp(-_rw128))
"""
A51b = "_ct128['s'] = _D128.s.values; _ct128['r'] = _D128.r.values\n"
B51b = A51b + "_ct128['pop0'] = _p0145   # [PROP-145 追加]\n"
A51c = "            secs_c128=round(time.time() - T128c, 1))\n"
B51c = "            secs_c128=round(time.time() - T128c, 1), p145=P145)   # [PROP-145 追加]\n"
A55 = "P128_THETA_ON == 2.1472138640841756 and P128['sub']"


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def S(c):
    return ''.join(c['source'])


def rep(s, pairs, where):
    for a, b, *n in pairs:
        n = n[0] if n else 1
        assert s.count(a) == n, ('置換の元の数', where, a[:80], s.count(a), n)
        s = s.replace(a, b)
    return s


def main():
    raw = BASE.read_bytes(); assert sha_b(raw) == BASE_SHA, '土台の NB の sha が違う'
    base = json.loads(raw)
    km0 = json.load(open(BASE.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    assert f'kanekotakafumi/{DS}' in km0['dataset_sources']
    tree = KA / DS / DS
    assert sha_b((tree / 'MANIFEST.json').read_bytes()) == DS_MAN_SHA, 'Dataset casmi26-p143-c の MANIFEST が PROP-143 の物と違う'
    fj = json.load(open(tree / 'features.json'))
    assert repr(float(fj['theta'])) == TH143 and fj['arm'] == 'NP_full_Rfz'
    tj = json.load(open(EV / 'nb_theta.json'))
    assert tj['identity']['pass_'] and tj['identity']['theta_value'] == float(TH143) and tj['w'] == W
    th = float(tj['choice']['theta'])
    assert tj['choice']['sel'] == 'q50' and not tj['choice']['fallback'] and repr(th) != TH143, tj['choice']
    nb = json.loads(json.dumps(base))
    C = nb['cells']
    for k, h in H.items():
        assert S(C[k]).startswith(h), (k, h, S(C[k])[:60])

    def put(k, s):
        compile(s, f'p145cell{k}', 'exec')
        C[k]['source'] = s.splitlines(keepends=True)
    put(21, rep(S(C[21]), [(A21, B21.format(w=W, th=th))], 'cell 21'))
    put(51, rep(S(C[51]), [(A51, B51), (A51b, B51b), (A51c, B51c)], 'cell 51'))
    put(55, rep(S(C[55]), [(A55, A55.replace(TH143, repr(th)))], 'cell 55'))
    C[1]['source'] = (f'> **[PROP-145 の off の腕 (知名度)]** PROP-143 の版 A (casmi26-p143-src、Dataset casmi26-p143-c はそのまま) の C の 8 本の raw 点に '
                      f'{W}·pop0 (候補の知名度 = log1p SID + log1p PMID、欠けは 0) を足し、確率を sigmoid で作り直した版 (cell 51)。守りの θ は off の点で選び直した '
                      f'q50 = {th:.4f} (PROP-143 は 2.1472、cell 21)。他は PROP-143 のまま。\n\n' + S(C[1])).splitlines(keepends=True)
    allc = [S(c) for c in C if c['cell_type'] == 'code']
    for c in C:
        if c['cell_type'] == 'code':
            compile(S(c), 'p145', 'exec')
    n_old = sum(s.count(TH143) for s in allc)
    assert n_old == 1 and S(C[21]).count(TH143) == 1, ('θ の古い値が features.json の assert 以外に残った', n_old)   # cell 21 の features.json の assert だけ
    chg = [k for k in range(len(C)) if S(C[k]) != S(base['cells'][k])]
    assert chg == CHG, ('変えたセル', chg)
    txt = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN)
    assert km['dataset_sources'] == km0['dataset_sources']
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [S(c) for c in base['cells']]; b_ = [S(c) for c in C]
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p143 (803b9f03)', KID, lineterm='', n=0))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(prop='PROP-145', base=str(BASE), base_sha=BASE_SHA, kernel_id=km['id'], out=str(outd / NBN), out_sha=sha_b(txt.encode()),
               w=W, theta=th, theta_143=float(TH143), dataset=DS, manifest_sha=DS_MAN_SHA, changed_cells=chg, dataset_sources=km['dataset_sources'],
               diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
               enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    d143 = [dict(x='d', arm='NP_full_Rfz', name=DS, tree=str(tree), manifest_sha=DS_MAN_SHA, theta_in_features=float(TH143), theta_nb=th,
                 fault=str(KA / f'{DS}-fault' / DS), note='PROP-143 の Dataset をそのまま使う (新しい Dataset は作らない)')]
    json.dump(d143, open(EV / 'dataset.json', 'w'), indent=1, ensure_ascii=False)
    print('[p145 make_nb]', res['out_sha'][:12], chg, 'θ', th, 'diff+', res['diff_plus_lines'])


if __name__ == '__main__':
    main()
