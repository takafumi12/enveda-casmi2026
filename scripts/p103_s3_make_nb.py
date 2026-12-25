"""PROP-103 段 3 (δ′4 の提出版): δ4 の提出 NB (casmi26-p102s-src、ba1de4ee、revert F) を写し、入力 Dataset 4 本を自前の版
(casmi26-p103-{assets,pctier,pcl,own}、scripts/p103_s3_assets.py) に替えた提出 NB casmi26-p103s-src を作る (push はしない)。

置換 (各置換の一致数を assert、置き換えたセルは compile):
  cell 11 (PROP-071 BIO): _BIO_SHA71 の 3 本 → 自前の BIO、行数 98433 → 自前 (engine 2 の再走のログ p103_check.json の bio_new と一致を assert)、
          _keep71 (MANIFEST_p026 の照合 187 本) の後に update = 新しい assets で sha256 が違う key (全部 assets_s3.json・assets_v1d.json の
          replaced か v4b の MANIFEST.json に入ることを assert)
  cell 12 (PROP-084 PCL): _PCL_SHA84 の 3 本 → 自前の PCL、行数 356820 → 自前 (pcl_new)、private の写しの名前 casmi26-pcl → casmi26-p103-pcl
  cell 8 : Q の Dataset 名の文言 casmi26-p102-own → casmi26-p103-own (Q は同じバイト列なので sha256 は不変)
  cell 15: ranker p102_own3d_nodv.pkl → p103_p2nodv_s11.pkl、D p102_own_d_full.pt → p103_own_d_full.pt、D・ranker・MANIFEST の sha256 → casmi26-p103-own
  cell 36 (LOADED): 名前と sha256 を同じく替え、_FORBID102 に δ4 の D・ranker を足す。I4 の検査を足す:
          (a) LOADED (主プロセスと枠の runner) の /kaggle/input の下の path は全部 自前の 4 Dataset か competition の下
          (b) 置き換えた第三者の file (v2-pool・dmitrii の知名度・v4b res・COCONUT・BIO・PCL・engine 2 の学習行・pctier) と δ4 の D・ranker の
              sha256 を _FORBID103 に (file の大きさが同じ物だけ sha256 を取って照らす。同じバイト列なら大きさも同じ)
  markdown 38 (PCL の attribution): casmi26-pcl → casmi26-p103-pcl
  kernel-metadata: id kanekotakafumi/casmi26-p103s-src、dataset_sources = 自前の 4 本、enable_gpu False
出力: data/processed/kaggle_push/casmi26-p103s-src/{casmi26-p103s.ipynb,kernel-metadata.json,nb_build.json}、evidence experiments/evidence/p103-s3/make_nb.json
usage: scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s3_make_nb.py
"""
import hashlib, json, os, pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
MAIN = (WT / 'data').resolve()
KA = MAIN / 'processed/kaggle_assets'
KP = MAIN / 'processed/kaggle_push'
BASE = KP / 'casmi26-p102s-src/casmi26-p102s.ipynb'
BASE_SHA = 'ba1de4eeaad96459cd14724cec72d015f17a6be2866e1e891195002f075b95d4'
OUTD = KP / 'casmi26-p103s-src'
SLUG, NBNAME = 'casmi26-p103s-src', 'casmi26-p103s.ipynb'
DSN = ('casmi26-p103-assets', 'casmi26-p103-pctier', 'casmi26-p103-pcl', 'casmi26-p103-own')
A = KA / 'casmi26-p103-assets'
OWN = KA / 'casmi26-p103-own'
PCL = KA / 'casmi26-p103-pcl'
A71 = KA / 'casmi26-p071-assets'
CHK = MAIN / 'processed/p103/e2pool/o38/e2k25/mb116/p103_check.json'
EV = WT / 'experiments/evidence/p103-s3'
TAG = '# [PROP-103s'
OLD_BIO_SHA = {'bio_fp.npy': 'daa609d2b598f5b7e4a7692116f05b39b508d1a5565a9f19ef163cd0d4e98544',
               'bio_mass.npy': '2407a2ee04bd6bc468db876e7c0569842e7652432386cf1101dc85ef5a5611df',
               'bio_meta.pkl': 'bfc92d81dafe8244a86f3a7b74b0da66b61605a9581b78c60acea619908404d4'}
OLD_PCL_SHA = {'pubchemlite_fp.npy': '724926ecb4bfb2efc7e63014e7f6b8bed8aec34882a435f039c0ddab139e569c',
               'pubchemlite_mass.npy': 'f107bdf361b75fb2f6115abb2a28eda053b476b6c3694f4b0a2bfdadb248730f',
               'pubchemlite_meta.pkl': '3c9a18c7662022bce51759b1660292b712fe7544459020e38299d2f0747517ce'}
D4_D = ('p102_own_d_full.pt', '3a53f742f8f6f17018d370cab2fbae57fa6797881fadc92c38df2e597a084e92')
D4_RK = ('p102_own3d_nodv.pkl', 'a87090772ea724a8da14fed07381fccbc1641c88300424007225ba1afafda719')
D4_MAN = '06a554b438657795de76105d08c33832db8be2a5dae2b7ac75940c1fe10c3a23'
NEW_D, NEW_RK = 'p103_own_d_full.pt', 'p103_p2nodv_s11.pkl'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def rep(s, old, new, what, n=1):
    assert s.count(old) == n, (what, s.count(old), old[:120])
    return s.replace(old, new)


def keys(d, name):
    return [str(k) for k in pickle.load(open(d / name, 'rb'))['keys']]


def forbid_list():
    """置き換えた第三者の file (元の Dataset の実体) の sha256 と大きさ。新しい 4 Dataset に同じバイト列がある物 (許した fp_bits・train_* 等) は外す"""
    s3 = json.load(open(EV / 'assets_s3.json'))['assets']['replaced']
    v1d = json.load(open(WT / 'experiments/evidence/p103-s2/assets_v1d.json'))['replaced']
    rel = sorted(set(s3) | {('casmi26-v4b-models/' + r if r.startswith('code/') else r) for r in v1d})
    src = {f'casmi26-p071-assets/{r}': A71 / r for r in rel if not r.endswith(('.md', 'MANIFEST.json', '.txt'))}
    src.update({f'casmi26-pcl/{n}': KA / 'casmi26-pcl' / n for n in OLD_PCL_SHA})
    src.update({f'casmi26-p026-pctier/{n}': KA / 'casmi26-p026-pctier' / n for n in ('pc_smiles.npy', 'pc_mass.npy', 'pc_off.npy')})
    for k, p in src.items():
        assert p.is_file(), ('元の file が無い', k, p)
    with ThreadPoolExecutor(6) as ex:
        h = dict(zip(src, ex.map(lambda k: sha(src[k]), src)))
    newsha = set()
    for d in DSN:
        man = json.load(open(KA / d / 'MANIFEST.json'))
        for v in (man.get('sha256') or {}).values():
            newsha.add(v)
        for v in (man.get('files') or {}).values():
            if isinstance(v, dict) and 'sha256' in v:
                newsha.add(v['sha256'])
    allowed = sorted(k for k in h if h[k] in newsha)
    F = {h[k]: [k, src[k].stat().st_size] for k in h if h[k] not in newsha}
    F[D4_D[1]] = ['delta4/' + D4_D[0], (KA / 'casmi26-p102-own' / D4_D[0]).stat().st_size]
    F[D4_RK[1]] = ['delta4/' + D4_RK[0], (KA / 'casmi26-p102-own' / D4_RK[0]).stat().st_size]
    assert sha(KA / 'casmi26-p102-own' / D4_D[0]) == D4_D[1] and sha(KA / 'casmi26-p102-own' / D4_RK[0]) == D4_RK[1]
    return F, allowed


def main():
    assert sha(BASE) == BASE_SHA, 'δ4 の NB の sha256 が違う'
    nbb = json.load(open(BASE.parent / 'nb_build.json'))
    assert nbb['out_sha'] == BASE_SHA and nbb['revert'] == ['F'], nbb['revert']
    nb = json.load(open(BASE))
    C = nb['cells']
    S = lambda i: ''.join(C[i]['source'])  # noqa: E731

    def one(pred, what):
        ii = [i for i, c in enumerate(C) if pred(''.join(c['source']))]
        assert len(ii) == 1, (what, ii)
        return ii[0]
    i8 = one(lambda s: 'P096_Q_SHA = ' in s, 'c8')
    i11 = one(lambda s: s.startswith('# [PROP-071 追加] 新 BIO'), 'c11')
    i12 = one(lambda s: s.startswith('# [PROP-084 追加] PubChemLite (franciscoangulo'), 'c12')
    i15 = one(lambda s: s.startswith('# v1 engine exactly'), 'c15')
    i36 = one(lambda s: s.startswith('# [PROP-102p 追加] LOADED の検査'), 'c36')
    i38 = one(lambda s: s.startswith('# [PROP-084 追加] PubChemLite attribution'), 'md38')
    assert C[i38]['cell_type'] == 'markdown'
    # ---------- 期待値
    BIO = A / 'casmi-chebi-lmsd-structures'
    COCO = A / 'coconut-casmi26-candidates'
    bio_sha = {n: sha(BIO / n) for n in OLD_BIO_SHA}
    pcl_sha = {n: sha(PCL / n) for n in OLD_PCL_SHA}
    assert not set(bio_sha.values()) & set(OLD_BIO_SHA.values()) and not set(pcl_sha.values()) & set(OLD_PCL_SHA.values())
    ck = set(keys(COCO, 'coco_meta.pkl'))
    bk = keys(BIO, 'bio_meta.pkl')
    bnew = sum(k not in ck for k in bk)
    ck |= set(bk)
    pnew = sum(k not in ck for k in keys(PCL, 'pubchemlite_meta.pkl'))
    chk = json.load(open(CHK))
    assert (bnew, pnew) == (chk['bio_new'], chk['pcl_new']), ('engine 2 の再走のログの数と違う', bnew, pnew, chk)
    m26 = json.load(open(A71 / 'MANIFEST_p026.json'))['files']
    keep = {k: v for k, v in m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}
    assert len(keep) == 187 and json.load(open(A / 'MANIFEST_p026.json'))['files'] == m26
    for k in keep:
        assert (A / k).is_file(), ('新しい assets に無い', k)
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip(keep, ex.map(lambda k: sha(A / k), keep)))
    upd = {k: {'sha256': got[k]} for k in sorted(keep) if got[k] != keep[k]['sha256']}
    s3 = set(json.load(open(EV / 'assets_s3.json'))['assets']['replaced'])
    v1d = {('casmi26-v4b-models/' + r if r.startswith('code/') else r) for r in json.load(open(WT / 'experiments/evidence/p103-s2/assets_v1d.json'))['replaced']}
    stray = sorted(set(upd) - (s3 | v1d | {'casmi26-v4b-models/MANIFEST.json'}))
    assert not stray, ('差し替えていない entry の sha256 が違う', stray)
    assert len(upd) >= 20, len(upd)
    own_man = json.load(open(OWN / 'MANIFEST.json'))['sha256']
    d_sha, rk_sha, man_sha = sha(OWN / NEW_D), sha(OWN / NEW_RK), sha(OWN / 'MANIFEST.json')
    assert own_man[NEW_D] == d_sha and own_man[NEW_RK] == rk_sha
    rk = pickle.load(open(OWN / NEW_RK, 'rb'))
    assert len(rk['features']) == 141 and len(rk['boosters']) == 4 and int(rk['rounds']) == 500 and not any(f.startswith('derivation') for f in rk['features'])
    F, allowed = forbid_list()
    assert d_sha not in F and rk_sha not in F
    new = {}
    # ---------- cell 11
    s = S(i11)
    for n in OLD_BIO_SHA:
        s = rep(s, f"'{n}': '{OLD_BIO_SHA[n]}'", f"'{n}': '{bio_sha[n]}'", f'c11 bio {n}')
    s = rep(s, "P71['bnew_log'] == P71['bnew_counted'] == 98433", f"P71['bnew_log'] == P71['bnew_counted'] == {bnew}", 'c11 bnew')
    s = rep(s, "期待 98433)')", f"期待 {bnew}  [p103s])')", 'c11 bnew msg')
    old = "    _keep71 = {k: v for k, v in _m26.items() if not k.startswith('chebi-lipidmaps-casmi26/')}\n"
    s = rep(s, old, old + f"    _keep71.update({json.dumps(upd)})  {TAG}] pool・知名度・v4b res・COCONUT・engine 2 の学習行を自前に替えた casmi26-p103-assets の sha256\n", 'c11 keep')
    new[i11] = s
    # ---------- cell 12
    s = S(i12)
    for n in OLD_PCL_SHA:
        s = rep(s, f"'{n}': '{OLD_PCL_SHA[n]}'", f"'{n}': '{pcl_sha[n]}'", f'c12 pcl {n}')
    s = rep(s, "P84['pcnew_log'] == P84.get('pcnew_counted') == 356820", f"P84['pcnew_log'] == P84.get('pcnew_counted') == {pnew}", 'c12 pnew')
    s = rep(s, "期待 356820)')", f"期待 {pnew}  [p103s])')", 'c12 pnew msg')
    s = rep(s, "os.path.basename(_pd84) == 'casmi26-pcl'", "os.path.basename(_pd84) == 'casmi26-p103-pcl'", 'c12 pcl name')
    s = rep(s, "kanekotakafumi/casmi26-pcl", "kanekotakafumi/casmi26-p103-pcl", 'c12 pcl msg')
    new[i12] = s
    # ---------- cell 8
    new[i8] = rep(S(i8), 'casmi26-p102-own', 'casmi26-p103-own', 'c8 doc')
    # ---------- cell 15
    s = S(i15)
    s = rep(s, D4_D[1], d_sha, 'c15 D sha')
    s = rep(s, f"P102P_OWN_SHA, P102P_MAN_SHA = '{D4_RK[1]}', '{D4_MAN}'", f"P102P_OWN_SHA, P102P_MAN_SHA = '{rk_sha}', '{man_sha}'", 'c15 own sha')
    s = rep(s, D4_RK[0], NEW_RK, 'c15 rk name', n=s.count(D4_RK[0]))
    s = rep(s, D4_D[0], NEW_D, 'c15 D name', n=s.count(D4_D[0]))
    assert s.count(NEW_RK) == 2 and s.count(NEW_D) == 2, (s.count(NEW_RK), s.count(NEW_D))
    s = rep(s, "P102S_DS = os.path.dirname(find('p103_p2nodv_s11.pkl'))\n",
            f"P102S_DS = os.path.dirname(find('p103_p2nodv_s11.pkl'))   {TAG} 置換] 自前の Dataset casmi26-p103-own (pool_v1 の上の D・ranker・fragnet)\n", 'c15 ds')
    new[i15] = s
    # ---------- cell 36
    s = S(i36)
    s = rep(s, D4_RK[0], NEW_RK, 'c36 rk name', n=2)
    s = rep(s, D4_D[0], NEW_D, 'c36 D name', n=2)
    s = rep(s, D4_D[1], d_sha, 'c36 D sha', n=2)
    s = rep(s, "_FORBID102 = {", f"_FORBID102 = {{'{D4_D[0]}': '{D4_D[1]}', '{D4_RK[0]}': '{D4_RK[1]}', ", 'c36 forbid')
    i4 = (f"{TAG} 追加] I4: 読んだ file は全部 自前の 4 Dataset か competition の下 / 置き換えた第三者の file と δ4 の D・ranker の sha256 が 0 件\n"
          f"_DS103 = {list(DSN)!r}\n"
          f"_FORBID103 = {json.dumps(F)}   # sha256 -> [元の file, 大きさ]\n"
          "_FSIZE103 = {v[1] for v in _FORBID103.values()}\n"
          "P103I4 = dict(n_checked=0, n_hashed=0, outside=[], forbidden=[])\n"
          "for _who, _L in (('main', _LM102), ('runner', _LR102)):\n"
          "    for _p in _L:\n"
          "        if not _p.startswith('/kaggle/input/'):\n"
          "            continue\n"
          "        P103I4['n_checked'] += 1\n"
          "        if not (any(f'/{_d}/' in _p for _d in _DS103) or _p.startswith(COMP.rstrip('/') + '/')):\n"
          "            P103I4['outside'].append(f'{_who}:{_p}')\n"
          "        if os.path.isfile(_p) and os.path.getsize(_p) in _FSIZE103:\n"
          "            P103I4['n_hashed'] += 1\n"
          "            _h103 = _L[_p] or sha256(_p)\n"
          "            if _h103 in _FORBID103:\n"
          "                P103I4['forbidden'].append(f'{_who}:{_p} = {_FORBID103[_h103][0]}')\n"
          "if P103I4['outside']:\n"
          "    _bad102L.append(f\"自前の 4 Dataset と competition の外の file を読んだ {P103I4['outside'][:5]}\")\n"
          "if P103I4['forbidden']:\n"
          "    _bad102L.append(f\"置き換えた第三者の file か δ4 の D・ranker を読んだ {P103I4['forbidden'][:5]}\")\n"
          "if P103I4['n_checked'] < 10:\n"
          "    _bad102L.append(f\"I4 の検査の対象が少なすぎる (配線切れ) {P103I4['n_checked']}\")\n"
          "print('[p103s] I4', json.dumps(P103I4), flush=True)\n")
    s = rep(s, "P102L = dict(n_main=len(_LM102),", i4 + "P102L = dict(n_main=len(_LM102),", 'c36 i4')
    s = rep(s, "P102L = dict(n_main=len(_LM102), n_runner=len(_LR102), weights=_allsha, bad=_bad102L)",
            "P102L = dict(n_main=len(_LM102), n_runner=len(_LR102), weights=_allsha, bad=_bad102L, p103_i4=P103I4)", 'c36 rec')
    new[i36] = s
    for i, s in new.items():
        compile(s, f'p103s_cell{i}', 'exec')
    # ---------- markdown 38
    new[i38] = rep(S(i38), 'kanekotakafumi/casmi26-pcl', 'kanekotakafumi/casmi26-p103-pcl', 'md38', n=S(i38).count('kanekotakafumi/casmi26-pcl'))
    assert 'casmi26-pcl`' not in new[i38] or 'p103' in new[i38]
    for i, s in new.items():
        C[i] = dict(C[i], source=s.splitlines(True))
    allsrc = ''.join(l for c in C for l in c['source'] if not l.startswith('_FORBID103 = '))   # 禁止の表 (元の sha256 を持つ) は除いて数える
    for h in list(OLD_BIO_SHA.values()) + list(OLD_PCL_SHA.values()) + [D4_MAN]:
        assert h not in allsrc, ('元の sha256 が残る', h)
    assert "'casmi26-pcl'" not in allsrc and 'casmi26-p102-own' not in allsrc
    OUTD.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(OUTD / NBNAME, 'w'), indent=1, ensure_ascii=False)
    km = json.load(open(BASE.parent / 'kernel-metadata.json'))
    km.update(id=f'kanekotakafumi/{SLUG}', title=SLUG, code_file=NBNAME, dataset_sources=[f'kanekotakafumi/{d}' for d in DSN], enable_gpu=False)
    json.dump(km, open(OUTD / 'kernel-metadata.json', 'w'), indent=1)
    out = dict(base=str(BASE), base_sha=BASE_SHA, out_sha=sha(OUTD / NBNAME), changed_cells=sorted(new), dataset_sources=km['dataset_sources'],
               own_manifest_sha=man_sha, ranker_sha=rk_sha, own_d_sha=d_sha, bio_sha=bio_sha, pcl_sha=pcl_sha, bnew=bnew, pnew=pnew,
               keep71_update=sorted(upd), n_keep71_update=len(upd), forbid103={h: v for h, v in F.items()}, n_forbid103=len(F),
               third_party_same_bytes_allowed=allowed,
               cell_sha={i: hashlib.sha256(''.join(c['source']).encode()).hexdigest() for i, c in enumerate(C)})
    json.dump(out, open(OUTD / 'nb_build.json', 'w'), indent=1, ensure_ascii=False)
    EV.mkdir(parents=True, exist_ok=True)
    json.dump({k: v for k, v in out.items() if k != 'cell_sha'}, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p103s nb]', json.dumps({k: out[k] for k in ('out_sha', 'changed_cells', 'own_manifest_sha', 'bnew', 'pnew', 'n_keep71_update', 'n_forbid103',
                                                        'third_party_same_bytes_allowed')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
