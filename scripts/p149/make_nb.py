"""PROP-149 段 ④: 提出 NB casmi26-p149-src を作る (push はしない)。土台 = δ_R の本番 NB casmi26-p136d-src 版 2 (sha 87bea85b、LB 0.401、Dataset 8 本はそのまま)。

変えるのは 2 つだけ (F1 版、2026-11-15 ユーザー「F1で」。版 1 はセルを最後に足し、hidden で落ちる cell 56 の後ろで届かず LB が δ_R のまま = submission-p149-lb invalid):
  1  (markdown) 版の注記を先頭に足す
  56 (新しい code セル、cell 55 (δ と守り・memo の健全性) の後、段の健全性 (PROP-026、土台の cell 56 → 57 にずれる) の前) P1 の書き出し。
     cell 53〜55 の健全性は δ_R の submission で通してから書き換える (cell 53 の「5 本未満の list が 1% 超」の assert は P1 の [He] で落ちるので、P1 を検査の前に挟まない)。
     段の健全性 (PROP-026) は hidden でも落ちうる (panel の smoke では毎回 ICE の採点不足で落ちる) ので、答えを書き換えるセルはその前に置く。
     段の健全性は P1 の file を読み、行の数・stereo だけを見る (list の長さは記録だけ) ので P1 の file で通る (make_nb で前の smoke の P1 の file に当てて確かめる)
セル 56 の中身: src/casmi/popprobe.py の本文をそのまま文字列で埋め込み別の名前空間で exec (NB の名前と衝突させない) →
  submission.csv を submission_delta.csv へ **move** (os.replace。このセルが途中のどこで落ちても submission.csv は無く、δ_R の答えが黙って採点されない、PROP-068 B2 の型) → C の表 P125_F (cell 50) の 6 列 (molecule_id・key・mkey・smiles・pop・lib) を p149/p1_in.parquet に保存 →
  popprobe.order → 分子は退避した submission の molecule_id の順。印の分子 (A の lib の最大 ≥ 0.7) と P125_F に行の無い分子は [He]、他は行の smiles を
  cell 52 の _destereo に通して重複を除き 25 個以内 (空なら [He])。健全性 p149_health.json を書いてから assert (落ちたら submission.csv を消して raise)。全部通った最後にだけ submission.csv を書き、その sha を p149/p1_written.json に
確かめ (どれかが落ちたら NB を書かない): 土台の sha・足したセルを除くと変えたセルは [1] だけ・全 code セルが compile・埋め込んだ本文 = popprobe.py・
  P1 のセルは cell 53〜55 の健全性の後で段の健全性の前・P1 の後ろのセルは段の健全性 1 本だけで submission.csv を書き換えない (読むだけ)・
  段の健全性の submission の検査 (行の数 = sample・stereo 0) が前の smoke の P1 の file (data/processed/p149/smoke/<区画>) で通る
出力: data/processed/kaggle_push/casmi26-p149-src/{casmi26-p149.ipynb,kernel-metadata.json}、experiments/evidence/p149-smoke2/{make_nb.json,nb_diff.txt,dataset.json}
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p149/make_nb.py
"""
import ast, difflib, hashlib, json, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent.parent
PR = (WT / 'data').resolve() / 'processed'
KP = PR / 'kaggle_push'
EV = WT / 'experiments/evidence/p149-smoke2'
SMK1 = PR / 'p149/smoke'   # 版 1 の smoke (P1 の file の乾いた確かめに使う)
BASE = KP / 'casmi26-p136d-src/casmi26-p136d.ipynb'
BASE_SHA = '87bea85b2c81f43ab44139bd79a1e1648bc415cfacc9655fb512e97c9aaa40a5'
KID, NBN = 'casmi26-p149-src', 'casmi26-p149.ipynb'
PP = WT / 'src/casmi/popprobe.py'
H56 = '# [PROP-026 追加] 段の健全性 — 記録してから assert する (B3)。採点の経路は変えない'
H53 = '# [PROP-121] A (H′) と α_d の健全性'
H54 = '# [PROP-125] C の健全性'
H55 = '# [PROP-128] δ と守りの健全性'
P1_AT = 56   # P1 のセルを差し込む位置 (土台の cell 56 = 段の健全性の前)
# submission.csv を書き換える・置き換える書き方 (P1 の後ろのセルにあってはならない)
WRITE_RE = r"to_csv\(\s*['\"]submission\.csv|open\(\s*['\"]submission\.csv['\"]\s*,\s*['\"][wa]|\b(copy|copyfile|copy2|move|replace|rename)\([^)]*submission\.csv"

C57 = '''# [PROP-149] P1 (POPPROBE、情報のための提出) — δ_R の健全性 (cell 53〜55) を通した後、段の健全性 (PROP-026、hidden でも落ちうる) の前のセル。submission.csv を P1 の list に書き換える
globals().get('P131_AT', lambda _c: None)('nb56p149')   # [PROP-131] memo の呼び出しをセルごとに数える
# 規則 submission-p149-rule: 分子ごとに A の集合 (C の表 P125_F の行) を知名度 pop (float16) の降順・同点は sha256(key) の昇順・pop の欠けは最下位で並べ、
# metric の key (mkey) で重複を除き上位 25。A の lib の最大 ≥ 0.7 の分子 (照合の点が高い = 印) と C の表に行の無い分子は当たりえない固定の 1 個 [He]
# (空の list は公式 metric が落とす)。stereo は cell 52 の _destereo で除く。関数は src/casmi/popprobe.py の本文そのもの (sha は p149_health.json)
import types as _ty149, hashlib as _hl149
_SRC149 = {src!r}
_PP149 = _ty149.ModuleType('popprobe149')
exec(compile(_SRC149, 'popprobe149', 'exec'), _PP149.__dict__)


def _fail149(msg):
    if os.path.exists('submission.csv'):
        os.remove('submission.csv')
    raise AssertionError(('[p149]', msg))


if not os.path.exists('submission.csv'):
    raise AssertionError(('[p149]', 'δ_R の submission.csv が無い'))
os.replace('submission.csv', 'submission_delta.csv')   # move (copy でない): このセルが途中で落ちたら submission.csv は無い = δ_R の答えが黙って採点されない (PROP-068 B2)。smoke で参照の submission.csv と比べる
_fsd149 = pd.read_csv('submission_delta.csv')
_mids149 = _fsd149.molecule_id.astype(str).tolist()
_need149 = ['molecule_id', 'key', 'mkey', 'smiles', 'pop', 'lib']
_miss149 = [c for c in _need149 if c not in P125_F.columns]
if _miss149:
    _fail149(f'C の表 P125_F に列が無い {{_miss149}}')
_in149 = P125_F[_need149].copy().reset_index(drop=True)
_in149['molecule_id'] = _in149.molecule_id.astype(str)
os.makedirs('p149', exist_ok=True)
_in149.to_parquet('p149/p1_in.parquet', index=False)
_o149 = _PP149.order(_in149)
_HE149 = _PP149.HE
_sub149, _why149 = [], dict(flag=0, noA=0, empty_after_destereo=0, popA=0)
for _m in _mids149:
    if _m not in _o149:
        _lst = [_HE149]; _why149['noA'] += 1
    elif _o149[_m][0]:
        _lst = [_HE149]; _why149['flag'] += 1
    else:
        _seen, _lst = set(), []
        for _i in _o149[_m][1]:
            _y = _destereo(str(_in149.smiles.values[_i]))
            if _y is None or _y in _seen:
                continue
            _seen.add(_y); _lst.append(_y)
        if _lst:
            _why149['popA'] += 1
        else:
            _lst = [_HE149]; _why149['empty_after_destereo'] += 1
    _sub149.append((_m, ';'.join(_lst[:25])))
_fs149 = pd.DataFrame(_sub149, columns=['molecule_id', 'smiles'])
_fs149['molecule_id'] = _fsd149.molecule_id.values   # 型は元の submission のまま
_len149 = _fs149.smiles.map(lambda s: len([x for x in s.split(';') if x]))
_pna149 = pd.to_numeric(_in149['pop'], errors='coerce')
_lna149 = pd.to_numeric(_in149['lib'], errors='coerce')
_nA149 = int(_in149.molecule_id.nunique())
P149 = dict(prop='PROP-149', arm='P1', src_sha256=_hl149.sha256(_SRC149.encode()).hexdigest(), lib_t=_PP149.LIB_T, k=_PP149.K, he=_HE149,
            n_mol=int(len(_fs149)), n_mol_A=_nA149, rows_A=int(len(_in149)), why=_why149,
            flag_frac_A=(_why149['flag'] / _nA149) if _nA149 else None,
            pop_na_rows=float(_pna149.isna().mean()) if len(_in149) else None, lib_na_rows=float(_lna149.isna().mean()) if len(_in149) else None,
            pop_f16_exact=float((_pna149.dropna().astype('float16').astype(float) == _pna149.dropna().astype(float)).mean()) if _pna149.notna().any() else None,
            len_dist=dict(one=int((_len149 == 1).sum()), mid=int(((_len149 > 1) & (_len149 < 25)).sum()), full=int((_len149 == 25).sum()),
                          max=int(_len149.max()) if len(_len149) else 0),
            he_mols=int((_fs149.smiles == _HE149).sum()), stereo=int(_fs149.smiles.str.contains(_STEREO).sum()),
            samp_n=int(len(samp)), capped_mols=int(len(P125_FB125)))
json.dump(P149, open('p149_health.json', 'w'), indent=1, default=str)
print('[p149] P1', json.dumps(P149, default=str), flush=True)
_bad149 = []
if set(_fs149.molecule_id.astype(str)) != set(samp.molecule_id.astype(str)) or _fs149.molecule_id.duplicated().any() or len(_fs149) != len(samp):
    _bad149.append('分子の集合が sample_submission と違う')
if (_len149 < 1).any() or _fs149.smiles.isna().any():
    _bad149.append('空の list がある')
if P149['len_dist']['max'] > 25:
    _bad149.append('25 個を超える list がある')
if P149['stereo']:
    _bad149.append('stereo が残っている')
if _nA149 == 0 or len(_in149) == 0:
    _bad149.append('C の表に分子が無い (配線切れ)')
if not _pna149.notna().any():
    _bad149.append('pop が全部欠け (配線切れ)')
if not _lna149.notna().any() or P149['lib_na_rows'] > 0.05:
    _bad149.append(f"lib の欠けが多い {{P149['lib_na_rows']}} (印が作れない)")
if _why149['flag'] + _why149['popA'] + _why149['empty_after_destereo'] != _nA149 - len(set(_o149) - set(_mids149)):
    _bad149.append('印・知名度の list・空の数が C の表の分子の数と合わない')
if _bad149:
    _fail149(_bad149)
_fs149.to_csv('submission.csv', index=False)
_wb149 = open('submission.csv', 'rb').read()
json.dump(dict(sha256=_hl149.sha256(_wb149).hexdigest(), bytes=len(_wb149), n_mol=int(len(_fs149))), open('p149/p1_written.json', 'w'))   # smoke で最後の submission.csv と同じかを見る
print('[p149] P1_OK', _why149, len(_wb149), 'byte', flush=True)
'''


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def S(c):
    return ''.join(c['source'])


def check_order(C):
    """P1 のセルの置き場所: cell 53〜55 の健全性の後・段の健全性の前。P1 の後ろの code セルは段の健全性だけで、submission.csv を書き換えない (読むだけ)"""
    code = [k for k, c in enumerate(C) if c['cell_type'] == 'code']
    at = {h: [k for k in code if S(C[k]).startswith(h)] for h in (H53, H54, H55, H56)}
    assert all(len(v) == 1 for v in at.values()), ('健全性のセルの見出し', at)
    p1 = [k for k in code if S(C[k]).startswith('# [PROP-149] P1')]
    assert p1 == [P1_AT], p1
    assert at[H53][0] < at[H54][0] < at[H55][0] < P1_AT < at[H56][0], ('並び', at, P1_AT)
    after = [k for k in code if k > P1_AT]
    assert after == at[H56], ('P1 の後ろの code セル', after)
    wr = {k: re.search(WRITE_RE, S(C[k])) is not None for k in after}
    assert not any(wr.values()), ('P1 の後ろのセルが submission.csv を書き換える', wr)
    reads = {k: re.findall(r"[^\n]*submission\.csv[^\n]*", S(C[k])) for k in after}
    assert all(all("pd.read_csv('submission.csv')" in x for x in v) for v in reads.values()), ('P1 の後ろのセルの submission.csv の使い方', reads)
    # P1 の前の健全性 (cell 53〜55) が submission.csv を書き換えないこと (δ_R の list を見て、消すのは落ちるときだけ)
    pre = {k: re.search(WRITE_RE, S(C[k])) is not None for k in (at[H53][0], at[H54][0], at[H55][0])}
    assert not any(pre.values()), pre
    return dict(h53=at[H53][0], h54=at[H54][0], h55=at[H55][0], p1=P1_AT, h56=at[H56][0], p1_code_ordinal=code.index(P1_AT),
                h56_code_ordinal=code.index(at[H56][0]), n_code=len(code), after_p1=after, after_p1_writes=wr, after_p1_reads=reads)


def dry_health(order):
    """段の健全性 (PROP-026) のうち submission.csv を見る assert (行の数 = sample・stereo 0) を版 1 の smoke の P1 の file に当てる。
    list の長さ (sub_cco_only・sub_len_mean) は記録だけで assert しない (土台の source で確かめる)"""
    import pandas as pd
    out = {}
    for l in ('visible', 'mm2a_0', 'mm2a_1'):
        w = SMK1 / l / 'kroot/kaggle/working'
        fs = pd.read_csv(w / 'submission.csv'); fd = pd.read_csv(w / 'submission_delta.csv')
        lists = fs.smiles.fillna('').map(lambda s: [x for x in s.split(';') if x])
        stereo = int(fs.smiles.fillna('').str.contains(r'[@/\\]').sum())
        one = int((lists.map(len) <= 1).sum())
        out[l] = dict(sub_rows=len(fs), samp_rows=len(fd), sub_with_stereo=stereo, sub_cco_only=one, frac_le1=round(one / max(len(fs), 1), 4),
                      pass_=bool(len(fs) == len(fd) and stereo == 0))
    assert all(v['pass_'] for v in out.values()), out
    return out


def main():
    raw = BASE.read_bytes(); assert sha_b(raw) == BASE_SHA, '土台の NB の sha が違う'
    base = json.loads(raw)
    km0 = json.load(open(BASE.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True and len(km0['dataset_sources']) == 8
    src = PP.read_text()
    assert 'import hashlib' in src and 'def order(' in src and "HE = '[He]'" in src and 'LIB_T = 0.7' in src and 'K = 25' in src
    nb = json.loads(json.dumps(base))
    C = nb['cells']
    assert len(C) == 57 and C[56]['cell_type'] == 'code' and S(C[56]).startswith(H56) and "'[casmi] HEALTH_OK'" in S(C[56]), '土台の最後のセルが段の健全性でない'
    c57 = C57.format(src=src)
    compile(c57, 'p149cell57', 'exec')
    # 埋め込んだ本文 = popprobe.py (exec して同じ文字列が取れるか)
    emb = [ast.literal_eval(n.value) for n in ast.parse(c57).body
           if isinstance(n, ast.Assign) and [getattr(t, 'id', None) for t in n.targets] == ['_SRC149']]
    assert emb == [src], '埋め込んだ本文が popprobe.py と違う'
    C.insert(P1_AT, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=c57.splitlines(keepends=True)))
    C[1]['source'] = ('> **[PROP-149 P1 (POPPROBE、情報のための提出)、F1 版]** δ_R の本番 NB (casmi26-p136d-src 版 2、LB 0.401、Dataset はそのまま) の段の健全性 (PROP-026) の前にセルを 1 つ足し、'
                      '分子ごとに A の集合 (C の表の行) を知名度 pop だけで並べた 25 個を書き出す版。照合の点が高い分子 (A の lib の最大 ≥ 0.7) と C の表に行の無い分子は'
                      '当たりえない固定の 1 個 [He]。採点の対象ではなく、test の正解が A の中でどれだけ有名かを LB で測るための提出。他のセルは δ_R のまま。\n\n'
                      + S(C[1])).splitlines(keepends=True)
    for c in C:
        if c['cell_type'] == 'code':
            compile(S(c), 'p149', 'exec')
    Cw = C[:P1_AT] + C[P1_AT + 1:]   # 足したセルを除いた並び
    chg = [k for k in range(len(base['cells'])) if S(Cw[k]) != S(base['cells'][k])]
    assert chg == [1] and len(C) == len(base['cells']) + 1, ('変えたセル', chg, len(C))
    order = check_order(C)
    dry = dry_health(order)
    txt = json.dumps(nb, indent=1, ensure_ascii=False) + '\n'
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN)
    assert km['dataset_sources'] == km0['dataset_sources']
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [S(c) for c in base['cells']]; b_ = [S(c) for c in C]
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### cell {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### cell {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p136d (87bea85b)', KID, lineterm='', n=0))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(prop='PROP-149', base=str(BASE), base_sha=BASE_SHA, kernel_id=km['id'], out=str(outd / NBN), out_sha=sha_b(txt.encode()),
               popprobe_sha=sha_b(src.encode()), changed_cells=chg, added_cells=[P1_AT], n_cells=len(C), order=order, dry_health_on_v1_p1=dry,
               n_code=sum(1 for c in C if c['cell_type'] == 'code'), dataset_sources=km['dataset_sources'],
               diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
               enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    # Dataset は δ_R の物をそのまま使う: δ_R の smoke の dataset.json の木の MANIFEST の sha を今の木で確かめて写す (器の前段が見る)
    ds = json.load(open(WT / 'experiments/evidence/p136-smoke-d/dataset.json'))
    for x in ds:
        assert sha_b((Path(x['tree']) / 'MANIFEST.json').read_bytes()) == x['manifest_sha'], ('Dataset の木が δ_R の smoke の時と違う', x['tree'])
        x['note'] = 'δ_R (PROP-136) の Dataset をそのまま使う (新しい Dataset は作らない)'
    json.dump(ds, open(EV / 'dataset.json', 'w'), indent=1, ensure_ascii=False)
    print('[p149 make_nb]', res['out_sha'][:12], 'chg', chg, 'added', res['added_cells'], 'code', res['n_code'], 'diff+', res['diff_plus_lines'])


if __name__ == '__main__':
    main()
