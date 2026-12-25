"""PROP-129 段 4 の LB (D+守り): 129 の版 2 の NB (casmi26-p129-src、sha 36653ad8 = p128g + 束のセル 3 つ + p131_patch_nb、LB 0.363) を土台に、
(a) δ の Dataset を 130 の δ_J (casmi26-p130-c、MANIFEST 5a82828f、θ 1.88996、木 370) に差し替え (130 の NB 19cb8a76 が p131g に当てた差分と同じ文字列)、
(b) 束の Dataset を D (casmi26-p129d-c、deltaLR_J・木 201・θ 0.85066) に差し替える。セルの数・位置・他の文字は変えない (push はしない)。

確かめ (make_nb.json に記録、どれかが落ちたら NB を書かない):
  E1: 置き換えを全部逆に戻すと 129 の版 2 の NB と byte 一致 (= 差は置き換えの文字列だけ)
  E2: D の NB から P129 のセル 3 つと LOADED の P129 の足しを除き、PROP-131 のセルの名前 (nbNN、コメント・文言も) を伏せると、code セルが 130 の NB と全部一致
      (= P129 のセルより前の上流と δ_J+守りの list は 130 の提出物と同じ)
出力: data/processed/kaggle_push/casmi26-p129d-src/{casmi26-p129d.ipynb,kernel-metadata.json}、experiments/evidence/p129d-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p129d_make_nb.py
"""
import difflib, hashlib, json, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
WT = Path(__file__).resolve().parent.parent
KP = (WT / 'data').resolve() / 'processed/kaggle_push'
B129 = KP / 'casmi26-p129-src/casmi26-p129.ipynb'
B129_SHA = '36653ad8d147dffc785ef69848c2a813a5923ba4c58ad3a73d3dc552564050fc'
B130 = KP / 'casmi26-p130g-src/casmi26-p130g.ipynb'
B130_SHA = '19cb8a7662b474829a617eaa74ce457fb4306c4a151fe585b310666830741db6'
EV = WT / 'experiments/evidence/p129d-smoke'
KID, NBNAME = 'casmi26-p129d-src', 'casmi26-p129d.ipynb'
TH_D = 0.8506554176272814
M130 = '5a82828f856bc6fc29d16df47b43e56e5a0a8e4e6a396b0c1b444105f03de157'
M128 = 'c3b44164cc780eb97a00b139358d1e5aa326e67500599cf549fe9945f2c9c23f'
M129 = '6f691fb5ff3df427ecad7366f9be859ef79a3ee1454a39db9278f38c2b48a24a'
H_P129 = ('# [PROP-129] 束の重み・RELX・守りの Dataset', '# [PROP-129] 束のまとめた C と守り', '# [PROP-129] 束と守りの健全性')


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def subs(m129d):
    """(old, new, 期待の回数)。(a) は 130 の nb_diff (p131g → p130g) と同じ文字列、(b) は D の Dataset"""
    a = [("casmi26-p128-c", "casmi26-p130-c", 6),
         (f"P128_MAN_SHA = '{M128}'", f"P128_MAN_SHA = '{M130}'", 1),
         ("assert P128_THETA_ON == 1.9543314552835986 and P128_FJ['n_trees'] == 251 and",
          "assert P128_FJ.get('arm') == 'delta_J' and P128_THETA_ON == 1.8899601718792158 and P128_FJ['n_trees'] == 370 and", 1),
         ("f'delta_s{_s}.txt'", "f'delta_J_s{_s}.txt'", 1),
         ("assert _b128.current_iteration() == 251", "assert _b128.current_iteration() == 370", 1),
         ("P128 = dict(kernel=P128_KERNEL,", "P128 = dict(prop='PROP-130', arm=P128_FJ['arm'], n_trees=P128_FJ['n_trees'], kernel=P128_KERNEL,", 1),
         ("P128_THETA_ON == 1.9543314552835986 and P128['sub']", "P128_THETA_ON == 1.8899601718792158 and P128['sub']", 1)]
    b = [("casmi26-p129-c", "casmi26-p129d-c", 6),
         (f"P129_MAN_SHA = '{M129}'", f"P129_MAN_SHA = '{m129d}'", 1),
         ("1.8128227180148817", repr(TH_D), 2),
         ("assert P129_THETA_ON == ", "assert P129_FJ.get('arm') == 'deltaLR_J' and P129_THETA_ON == ", 1),
         ("P129_FJ['n_trees'] == 175", "P129_FJ['n_trees'] == 201", 1),
         ("assert _b129.current_iteration() == 175", "assert _b129.current_iteration() == 201", 1),
         ("f'deltaLR_s{_s}.txt'", "f'deltaLR_J_s{_s}.txt'", 1),
         ("P129 = dict(arm=P129_ARM,", "P129 = dict(prop='PROP-129 段 4 (D)', d_arm=P129_FJ['arm'], arm=P129_ARM,", 1)]
    return a, b


def apply(text, rep):
    for o, n, k in rep:
        assert text.count(o) == k, ('置き換えの回数が違う', o[:60], text.count(o), k)
        assert text.count(n) == 0 or o in n, ('置き換えの先が既にある', n[:60])
        text = text.replace(o, n)
    return text


def revert(text, rep):
    for o, n, k in reversed(rep):
        assert text.count(n) == k, ('戻しの回数が違う', n[:60], text.count(n), k)
        text = text.replace(n, o)
    return text


def code_cells(nb):
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def e2(nbd, nb130):
    """D の NB から P129 の部分を除いて PROP-131 のセルの名前を伏せ、130 の NB と code セルを比べる"""
    cd = [s for s in code_cells(nbd) if not s.startswith(H_P129)]
    out = []
    for s in cd:
        if s.startswith('# [PROP-102p 追加] LOADED の検査'):
            s = s.replace(", 'casmi26-p129d-c']", "]").replace(' / [PROP-129] 束', '')
            i = s.index('# [PROP-129] 正の対照'); j = s.index('P102L = dict(n_main=len(_LM102)')
            s = s[:i] + s[j:]
        out.append(s)
    c130 = code_cells(nb130)
    norm = lambda s: re.sub(r"\bnb\d+\b", "nb#", s)  # noqa: E731  (セルの名前 nbNN は P129 のセルを挿した分だけずれる)
    neq = [i for i, (x, y) in enumerate(zip(out, c130)) if norm(x) != norm(y)]
    nraw = sum(1 for x, y in zip(out, c130) if x != y)
    return dict(n_code_d=len(code_cells(nbd)), n_code_stripped=len(out), n_code_130=len(c130), n_neq_after_norm=len(neq), neq=neq[:10],
                n_cells_differ_only_by_p131_names=nraw - len(neq), pass_=len(out) == len(c130) and not neq)


def main():
    raw = B129.read_bytes(); assert sha_b(raw) == B129_SHA, '129 の版 2 の NB の sha が違う'
    r130 = B130.read_bytes(); assert sha_b(r130) == B130_SHA, '130 の NB の sha が違う'
    ds = json.load(open(EV / 'dataset.json'))
    assert ds['theta'] == TH_D and ds['arm'] == 'deltaLR_J'
    a, b = subs(ds['manifest_sha'])
    t0 = raw.decode()
    t1 = apply(apply(t0, a), b)
    E1 = revert(revert(t1, b), a) == t0
    assert E1, 'E1: 戻すと 129 の NB と一致しない'
    nb = json.loads(t1)
    E2 = e2(nb, json.loads(r130))
    assert E2['pass_'], ('E2: 130 の NB と上流が違う', E2)
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBNAME).write_text(t1)
    km0 = json.load(open(KP / 'casmi26-p129-src/kernel-metadata.json'))
    km130 = json.load(open(KP / 'casmi26-p130g-src/kernel-metadata.json'))
    srcs = [s.replace('casmi26-p128-c', 'casmi26-p130-c').replace('casmi26-p129-c', 'casmi26-p129d-c') for s in km0['dataset_sources']]
    assert sorted(srcs) == sorted(km130['dataset_sources'] + ['kanekotakafumi/casmi26-p129d-c']), (srcs, km130['dataset_sources'])
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBNAME, dataset_sources=srcs)
    for f in ('competition_sources', 'docker_image', 'kernel_sources', 'model_sources', 'enable_gpu', 'enable_internet', 'is_private'):
        assert km[f] == km130[f], ('130 の metadata と違う', f)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    c0, c1 = code_cells(json.loads(t0)), code_cells(nb)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(c0)).split('\n'),
                                          '\n'.join(f'### code {k}\n' + s for k, s in enumerate(c1)).split('\n'),
                                          'p129 版 2 (36653ad8)', 'p129d', lineterm='', n=0))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(base_p129=str(B129), base_p129_sha=B129_SHA, ref_p130=str(B130), ref_p130_sha=B130_SHA, manifest_sha=ds['manifest_sha'],
               manifest_p130=M130, theta=TH_D, theta_base=1.8899601718792158, kernel_id=km['id'], out=str(outd / NBNAME), out_sha=sha_b(t1.encode()),
               n_code=len(c1), subs_a=[dict(old=o, new=n, n=k) for o, n, k in a], subs_b=[dict(old=o, new=n, n=k) for o, n, k in b],
               E1_revert_eq_p129=E1, E2_vs_p130=E2, diff_plus_lines=sum(1 for x in diff.split('\n') if x.startswith('+') and not x.startswith('+++')),
               dataset_sources=srcs)
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p129d make_nb]', json.dumps({k: res[k] for k in ('out_sha', 'n_code', 'E1_revert_eq_p129', 'E2_vs_p130', 'diff_plus_lines')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
