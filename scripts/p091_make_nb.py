"""PROP-091: 攻めの本線 casmi26-p086-src に GL の調停 (R0s、p091-prereg) を足した提出 NB を作る (push はしない)。

変えるもの (他のセルは無改変、土台の nb_build.json の sha256 と照合):
  ① cell 29 (fuse2) の直前に 新 A: v4 の 1 位を記録 (P91_V4TOP)。採点の経路は変えない
  ② cell 39 (rank2 の健全性、submission.csv を書く) の後に 新 B (採点の経路: R0s) と 新 C (健全性: assert は h1・h2・h5、h3・h3'・h4 は記録)
  ③ PubChemLite を公開版でなく private の写し kanekotakafumi/casmi26-pcl から読む (ファイルは無改変で sha256 同じ):
     kernel-metadata の dataset_sources を差し替え、cell 12 (PCL の健全性) で読んだ dir が写しであることを assert、cell 34 (帰属の markdown) に 1 文
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p091_make_nb.py --out data/processed/kaggle_push/casmi26-p091-src --slug casmi26-p091-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402

BASE_DIR = os.path.join(ROOT, 'data/processed/kaggle_push/casmi26-p086-src')
TAG = '# [PROP-091 追加]'
PCL_PUBLIC = 'franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints'
PCL_PRIVATE = 'kanekotakafumi/casmi26-pcl'

CELL_A = (f"{TAG} 融合の前 (v4) の 1 位を記録する — 採点の経路は変えない (次の cell が v4 として読む submission.csv をそのまま読むだけ)\n"
          "_s91a = pd.read_csv('submission.csv')\n"
          "P91_V4TOP = {}\n"
          "for _m, _s in zip(_s91a.molecule_id, _s91a.smiles.fillna('')):\n"
          "    _t = [x for x in str(_s).split(';') if x and x != 'CCO']\n"
          "    if _t:\n"
          "        P91_V4TOP[str(_m)] = _t[0]\n"
          "assert P91_V4TOP, 'v4 の 1 位が 1 つも記録できない (submission.csv が空)'\n"
          "print('[p091] V4TOP', len(P91_V4TOP), 'of', len(_s91a), flush=True)\n")

CELL_B = (f"{TAG.replace('追加]', '追加 (採点経路)]')} GL の調停 R0s (p091-prereg): 融合の前 (v4) の 1 位 a と今の 1 位 b が key で違い、中性化した分子式が同じで、\n"
          "# GL (a・b 両方に GL2 の点があれば GL2、無ければ GL1) が a を b より上に置く分子だけ、a を 1 位に戻す (b 以下は 1 つずつ下へ、25 本で切る)。\n"
          "# rank2 と同じ型: submission.csv を submission_pre91.csv に移して読み、出力は submission_p91.csv。次の健全性セルが通ったときだけ submission.csv を書く\n"
          "import math as _m91, shutil as _sh91\n"
          "def _p91_gl(d, s):\n"
          "    \"\"\"GL の点 (SMILES で引き、無ければ key が同じ最初の有限な点)。(点, 'smiles' | 'key' | None)\"\"\"\n"
          "    d = d or {}\n"
          "    v = d.get(s)\n"
          "    if v is not None and _m91.isfinite(v):\n"
          "        return v, 'smiles'\n"
          "    k = _p68_key(s)\n"
          "    if k is None:\n"
          "        return None, None\n"
          "    hc = heavy_atom_composition(s)   # key = (ik14, 重原子組成) なので組成が違えば key も違う (安い前段、結果は同じ)\n"
          "    for c, x in d.items():\n"
          "        if x is not None and _m91.isfinite(x) and heavy_atom_composition(c) == hc and _p68_key(c) == k:\n"
          "            return x, 'key'\n"
          "    return None, None\n"
          "def p91_arb(L, a, gl2, gl1):\n"
          "    \"\"\"L: 今の list (CCO 除く)、a: v4 の 1 位、gl2・gl1: {SMILES: GL の点}。(新しい list か None, 状態, 情報)\"\"\"\n"
          "    if not L or not a:\n"
          "        return None, 'empty', {}\n"
          "    b = L[0]\n"
          "    ka, kb = _p68_key(a), _p68_key(b)\n"
          "    if ka is None:\n"
          "        return None, 'a_invalid', {}\n"
          "    if ka == kb:\n"
          "        return None, 'same_top', {}\n"
          "    if _Ch2.MolFromSmiles(a) is None or _Ch2.MolFromSmiles(b) is None or _neu62(a)[0] != _neu62(b)[0]:\n"
          "        return None, 'diff_form', {}\n"
          "    (s2a, h2a), (s2b, h2b) = _p91_gl(gl2, a), _p91_gl(gl2, b)\n"
          "    if s2a is not None and s2b is not None:\n"
          "        sa, sb, src, how = s2a, s2b, 2, (h2a, h2b)\n"
          "    else:\n"
          "        (s1a, h1a), (s1b, h1b) = _p91_gl(gl1, a), _p91_gl(gl1, b)\n"
          "        if s1a is None or s1b is None:\n"
          "            return None, 'no_gl', {}\n"
          "        sa, sb, src, how = s1a, s1b, 1, (h1a, h1b)\n"
          "    info = dict(src=src, key_lookup=int('key' in how))\n"
          "    if not sa > sb:\n"
          "        return None, 'gl_prefers_b', info\n"
          "    return ([a] + [t for t in L if _p68_key(t) != ka])[:25], 'fire', info\n"
          "_t91 = time.time()\n"
          "assert os.path.exists('submission.csv'), '調停の入力 submission.csv が無い'\n"
          "_sh91.move('submission.csv', 'submission_pre91.csv')\n"
          "_ST91 = ('empty', 'a_invalid', 'same_top', 'diff_form', 'no_gl', 'gl_prefers_b', 'fire')\n"
          "P91 = dict(rows=0, no_v4=0, src1=0, src2=0, key_lookup=0, a_was_in_list=0, gl1_mols=0, **{k: 0 for k in _ST91})\n"
          "P91_LISTS, P91_A = {}, {}\n"
          "_s91 = pd.read_csv('submission_pre91.csv')\n"
          "_o91 = []\n"
          "for _m, _s in zip(_s91.molecule_id, _s91.smiles.fillna('')):\n"
          "    P91['rows'] += 1\n"
          "    _toks = [t for t in str(_s).split(';') if t and t != 'CCO']\n"
          "    _g1 = gl_of(_m)\n"
          "    P91['gl1_mols'] += int(bool(_g1))\n"
          "    _a = P91_V4TOP.get(str(_m))\n"
          "    if _a is None:\n"
          "        P91['no_v4'] += 1\n"
          "        _o91.append((_m, _s if _s else 'CCO')); continue\n"
          "    _out, _st, _inf = p91_arb(_toks, _a, (GL2_SCORES.get(str(_m)) if isinstance(GL2_SCORES, dict) else None), _g1)\n"
          "    P91[_st] += 1\n"
          "    if _inf:\n"
          "        P91[f\"src{_inf['src']}\"] += 1; P91['key_lookup'] += _inf['key_lookup']\n"
          "    if _out is None:\n"
          "        _o91.append((_m, _s if _s else 'CCO')); continue\n"
          "    P91['a_was_in_list'] += int(any(_p68_key(t) == _p68_key(_a) for t in _toks))\n"
          "    P91_LISTS[str(_m)] = (_toks[:3], _out[:3]); P91_A[str(_m)] = _a\n"
          "    _o91.append((_m, ';'.join(_out)))\n"
          "pd.DataFrame(_o91, columns=['molecule_id', 'smiles']).to_csv('submission_p91.csv', index=False)\n"
          "P91['seconds'] = round(time.time() - _t91, 1)\n"
          "print('[p091] ARB', json.dumps(P91), flush=True)\n")

CELL_C = (f"{TAG} 調停の健全性 — 記録してから assert。assert は結果が決定的に決まる h1・h2・h5 だけ (commit・hidden とも)。\n"
          "# 被覆 h3・h3'・発火率 h4 は記録だけ (hidden のログは見えず、test の正当な分布の違いで submission を消さない — 設計レビュー R6)。全部通ったときだけ submission.csv を書く\n"
          "_bad91 = []\n"
          "# h1 合成の陽性対照 (C3H8O の 3 異性体と C4H10O)\n"
          "_a1, _b1, _c1, _d1 = 'CCCO', 'CC(C)O', 'CCOC', 'CCCCO'\n"
          "_h1 = [p91_arb([_b1, _c1, _a1], _a1, {_a1: 2.0, _b1: 1.0}, {})[:2] == ([_a1, _b1, _c1], 'fire'),      # 同式・GL2 が a を上 → a が 1 位\n"
          "       p91_arb([_b1, _c1], _a1, {_a1: 1.0, _b1: 2.0}, {})[:2] == (None, 'gl_prefers_b'),            # GL2 が b を上 → 動かない\n"
          "       p91_arb([_b1, _c1], _d1, {_d1: 9.0, _b1: 1.0}, {})[:2] == (None, 'diff_form'),               # 式違い → 動かない\n"
          "       p91_arb([_b1, _c1], _a1, {_a1: 2.0}, {_a1: 3.0, _b1: 1.0})[:2] == ([_a1, _b1, _c1], 'fire'),  # GL2 が b に無い → GL1 で動く\n"
          "       p91_arb([_b1, _c1], _a1, {}, {})[:2] == (None, 'no_gl'),                                      # 点が無い → 動かない\n"
          "       p91_arb(['CC(C)O', _c1], 'C(C)(C)O', {_a1: 2.0}, {})[:2] == (None, 'same_top')]               # 書き方だけ違う同じ構造 → 動かない\n"
          "if not all(_h1): _bad91.append(f'h1 合成の陽性対照が合わない {_h1}')\n"
          "# h2 数の会計\n"
          "if P91['rows'] != P91['no_v4'] + sum(P91[k] for k in _ST91): _bad91.append('h2 理由の和が行数と合わない')\n"
          "if P91['fire'] != len(P91_LISTS): _bad91.append('h2 発火数と記録した list の数が違う')\n"
          "if P91['src1'] + P91['src2'] != P91['fire'] + P91['gl_prefers_b']: _bad91.append('h2 GL の源の数が合わない')\n"
          "# 行数は sample_submission と比べる (commit では submission が可視の全 400 行・te は 12 分子なので te とは比べない — v1 の Web 実行で誤って落ちた)\n"
          "if P91['rows'] != len(samp): _bad91.append(f\"h2 行数が sample_submission と違う ({P91['rows']} != {len(samp)})\")\n"
          "if not set(te.molecule_id.astype(str)) <= set(_s91.molecule_id.astype(str)): _bad91.append('h2 te の分子が submission に無い')\n"
          "if not P91_V4TOP or not set(P91_V4TOP) <= set(_s91.molecule_id.astype(str)): _bad91.append('h2 v4 の 1 位の記録が空 / submission に無い分子')\n"
          "# h5 出力\n"
          "_a91 = pd.read_csv('submission_pre91.csv'); _b91 = pd.read_csv('submission_p91.csv')\n"
          "if len(_a91) != len(_b91) or not (_a91.molecule_id.values == _b91.molecule_id.values).all(): _bad91.append('h5 調停の前後で行が違う')\n"
          "elif _b91.smiles.isna().any() or _b91.smiles.map(lambda s: len(str(s).split(';'))).max() > 25: _bad91.append('h5 25 本を超える / 空の行')\n"
          "else:\n"
          "    _pre91 = dict(zip(_a91.molecule_id.astype(str), _a91.smiles.fillna('')))\n"
          "    _n_top = _n_dup = _n_keep = 0\n"
          "    for _m, _s in zip(_b91.molecule_id.astype(str), _b91.smiles):\n"
          "        _t = str(_s).split(';')\n"
          "        if _m in P91_LISTS:   # key の重複は発火した行だけ数える (発火しない行は入力 = rank2 の出力と文字列で同じことを下で確かめる。key の計算は重い)\n"
          "            _k = [_p68_key(x) for x in _t if _p68_key(x) is not None]\n"
          "            _n_dup += int(len(_k) != len(set(_k)))\n"
          "            _n_top += int(_t[0] == P91_A[_m])\n"
          "        else:\n"
          "            _n_keep += int(_s != (_pre91[_m] if _pre91[_m] else 'CCO'))\n"
          "    if _n_top != len(P91_LISTS): _bad91.append(f'h5 発火した行の 1 位が a でない ({_n_top}/{len(P91_LISTS)})')\n"
          "    if _n_keep: _bad91.append(f'h5 発火しない行が変わった ({_n_keep})')\n"
          "    if _n_dup: _bad91.append(f'h5 行の中で key が重複 ({_n_dup})')\n"
          "# 記録だけ: h3 被覆・h3' GL2 の被覆 (a ≠ b を条件にしない)・h4 発火率\n"
          "_den91 = P91['fire'] + P91['gl_prefers_b'] + P91['no_gl']\n"
          "P91H = dict(P91, mode='hidden' if IS_RERUN else 'commit', h1=_h1,\n"
          "            h3_cov=(round((P91['fire'] + P91['gl_prefers_b']) / _den91, 4) if _den91 else None),\n"
          "            h3p_gl2_cov=(round(P62['n_scored'] / P62['n_cand'], 4) if P62.get('n_cand') else None), p62_n_cand=P62.get('n_cand'),\n"
          "            h4_fire_rate=(round(P91['fire'] / P91['gl1_mols'], 4) if P91['gl1_mols'] else None),\n"
          "            moved_examples=dict(list(P91_LISTS.items())[:3]))\n"
          "json.dump(P91H, open('p091_health.json', 'w'), indent=1, default=str)\n"
          "print('[p091] HEALTH', json.dumps(P91H, default=str), flush=True)\n"
          "print('[p091] HEALTH_FAIL' if _bad91 else '[p091] HEALTH_OK', _bad91, flush=True)\n"
          "assert not _bad91, _bad91\n"
          "_sh91.copyfile('submission_p91.csv', 'submission.csv')\n")

PCL_OLD = "    _pd84 = os.path.dirname(_pf84[0])\n"
PCL_NEW = (PCL_OLD +
           f"    P84['pcl_private_copy'] = 'casmi26-pcl' in _pd84 and 'pubchemlite-cc0' not in _pd84   {TAG} 公開版でなく private の写し {PCL_PRIVATE} (ファイルは無改変・sha256 同じ)\n"
           "    if not P84['pcl_private_copy']:\n"
           "        _bad84.append(f'PCL が private の写し (casmi26-pcl) から読まれていない: {_pd84}')\n")
MD_OLD = "The Kaggle copy is labelled CC0; we treat it as CC BY 4.0 and keep this attribution."
MD_NEW = (MD_OLD + f" This notebook reads an unmodified private copy of those files, `{PCL_PRIVATE}` (same sha256, checked at run time).")


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.abspath(a.out) != os.path.abspath(BASE_DIR), '土台の dir に書かない'
    nb = json.load(open(os.path.join(BASE_DIR, 'casmi26-p086.ipynb')))
    md = json.load(open(os.path.join(BASE_DIR, 'kernel-metadata.json')))
    bb = json.load(open(os.path.join(BASE_DIR, 'nb_build.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    kinds = [c['cell_type'] for c in cells]
    assert len(cells) == 42, len(cells)
    hs = list(bb['added'].values()) + list(bb['changed'].values())
    assert all(h in map(sha, srcs) for h in hs), '土台が push した p086-src と違う'

    def one(head, kind='code'):
        i = [k for k, s in enumerate(srcs) if kinds[k] == kind and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    i29 = one('# [PROP-042 置換: cell 19 に ① GL の点が無い分子だけ ICE')
    i39 = one('# [PROP-068 追加] rank2 の健全性')
    i40 = one('# [PROP-026 追加] 採点経路の唯一の改変 = stereo 除去の後処理')
    i12 = one('# [PROP-084 追加] PubChemLite (franciscoangulo')
    i34 = one('# [PROP-084 追加] PubChemLite attribution', 'markdown')
    i35 = one('# [PROP-062 追加 (採点経路)] 式をまたぐ GLACIER')
    i38 = one('# [PROP-068 追加 (採点経路)] rank2')
    assert i35 < i38 < i39 < i40 and i40 == i39 + 1 and i12 < i29 < i35, (i12, i29, i35, i38, i39, i40)
    for nm, s in (('A', CELL_A), ('B', CELL_B), ('C', CELL_C)):
        compile(s, nm, 'exec')
    assert srcs[i12].count(PCL_OLD) == 1 and srcs[i34].count(MD_OLD) == 1
    s12 = srcs[i12].replace(PCL_OLD, PCL_NEW)
    s34 = srcs[i34].replace(MD_OLD, MD_NEW)
    compile(s12, 'c12', 'exec')
    new = []
    for i, c in enumerate(cells):
        if i == i29:
            new.append(code_cell(CELL_A))
        if i == i12:
            new.append(code_cell(s12)); continue
        if i == i34:
            c = dict(c); c['source'] = s34; new.append(c); continue
        new.append(c)
        if i == i39:
            new.append(code_cell(CELL_B)); new.append(code_cell(CELL_C))
    assert len(new) == 45
    unchanged = sum(1 for c in new if src(c) in set(srcs))
    assert unchanged == 40, unchanged
    nb['cells'] = new
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p091.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    ds = list(md['dataset_sources'])
    assert ds.count(PCL_PUBLIC) == 1
    ds[ds.index(PCL_PUBLIC)] = PCL_PRIVATE
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False, dataset_sources=ds)   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info = dict(arm='本線 p086 + GL の調停 R0s (p091-prereg) + PCL を private の写しへ', slug=a.slug, base='casmi26-p086-src',
                n_cells_base=len(cells), n_cells_out=len(new), unchanged=unchanged,
                added=dict(v4top=sha(CELL_A), arb=sha(CELL_B), health=sha(CELL_C)), changed=dict(pcl_health=sha(s12), pcl_md=sha(s34)),
                dataset_sources=ds, docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
