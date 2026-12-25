"""PROP-130 LB の段: δ+守りの NB (PROP-128 の casmi26-p128g、scripts/p128_make_nb.py の出力 = sha を p128-smoke/make_nb.json で照合) を写し、
C の重みを δ_J の 8 本 (Dataset casmi26-p130-c、scripts/p130_dataset.py) に差し替えてから main の scripts/p131_patch_nb.patch_nb を当てる (push はしない)。
kernel は 1 本: casmi26-p130g-src = δ_J+守り (P128_KERNEL = 'g' のまま、θ = q50 1.8899601718792158)。

差し替え (code セルの文字列の置換、各置換の出現数を assert。それ以外のセルは 1 文字も変えない):
  code 14 (# [PROP-128] δ の重み・注入の器・守りの Dataset): Dataset 名 casmi26-p128-c → casmi26-p130-c (3)・MANIFEST の sha・
          θ と木の数の assert (1.9543… / 251 → 1.8899… / 370、features.json の arm = delta_J を足す)・重みの名前 delta_s → delta_J_s・
          current_iteration の 251 → 370・P128 の記録に arm と prop を足す
  code 31 (# [PROP-102p 追加] LOADED の検査): _DS103 と正の対照の文言の casmi26-p128-c → casmi26-p130-c (3)
  code 43 (# [PROP-128] δ と守りの健全性): hidden の θ の照合 1.9543… → 1.8899… (1)
  kernel-metadata: casmi26-p131g-src の写しで id・title・code_file と dataset_sources の casmi26-p128-c → casmi26-p130-c
identity control (可換): 同じ置換を PROP-131 の casmi26-p131g (= patch_nb(p128g)、sha 6c7e9d30) に当てたものと、patch_nb(置換(p128g)) がバイト一致。
  → 出力の NB と δ+守りの LB の版 (p131g) の差は上の置換の行だけ (nb_diff.txt)
出力: data/processed/kaggle_push/casmi26-p130g-src/{casmi26-p130g.ipynb,kernel-metadata.json}、evidence experiments/evidence/p130-smoke/make_nb.json・nb_diff.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p130_make_nb.py
"""
import difflib, hashlib, json, sys
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
from p131_patch_nb import patch_nb  # noqa: E402

KP = (WT / 'data').resolve() / 'processed/kaggle_push'
EV = WT / 'experiments/evidence/p130-smoke'
MK128 = WT / 'experiments/evidence/p128-smoke/make_nb.json'
MK131 = WT / 'experiments/evidence/p131-smoke/make_nb.json'
THETA_OLD, THETA_NEW = '1.9543314552835986', '1.8899601718792158'   # p128-s1 / p130-c0 features.json (q50)
MAN_OLD = 'c3b44164cc780eb97a00b139358d1e5aa326e67500599cf549fe9945f2c9c23f'   # casmi26-p128-c の MANIFEST
KID, NBNAME = 'casmi26-p130g-src', 'casmi26-p130g.ipynb'
N_CODE = 45
H14 = '# [PROP-128] δ の重み・注入の器・守りの Dataset'
H31 = '# [PROP-102p 追加] LOADED の検査'
H43 = '# [PROP-128] δ と守りの健全性'


def rules(man_new):
    """見出し → [(旧, 新, 出現数)]"""
    return {
        H14: [("casmi26-p128-c", "casmi26-p130-c", 3),
              (f"P128_MAN_SHA = '{MAN_OLD}'", f"P128_MAN_SHA = '{man_new}'", 1),
              (f"assert P128_THETA_ON == {THETA_OLD} and P128_FJ['n_trees'] == 251 and",
               f"assert P128_FJ.get('arm') == 'delta_J' and P128_THETA_ON == {THETA_NEW} and P128_FJ['n_trees'] == 370 and", 1),
              ("f'delta_s{_s}.txt'", "f'delta_J_s{_s}.txt'", 1),
              ("current_iteration() == 251,", "current_iteration() == 370,", 1),
              ("P128 = dict(kernel=P128_KERNEL,", "P128 = dict(prop='PROP-130', arm=P128_FJ['arm'], n_trees=P128_FJ['n_trees'], kernel=P128_KERNEL,", 1)],
        H31: [("casmi26-p128-c", "casmi26-p130-c", 3)],
        H43: [(f"P128_THETA_ON == {THETA_OLD}", f"P128_THETA_ON == {THETA_NEW}", 1)],
    }


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def S(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def first_line_starts(s, h):
    return s.startswith(h) or s.split('\n', 2)[0].startswith(h)


def apply(nb, man_new):
    """code セルを見出しで探して置換する (patch_nb の前でも後でも同じ見出しで当たる = 1 行目は patch_nb が変えない)"""
    nb = json.loads(json.dumps(nb))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code) == N_CODE, len(code)
    rs = rules(man_new)
    hit = {}
    for h, reps in rs.items():
        ks = [k for k, c in enumerate(code) if S(c).startswith(h)]
        assert len(ks) == 1, ('見出しのセルが 1 つでない', h, ks)
        k = ks[0]; s = S(code[k])
        for a, b, n in reps:
            assert s.count(a) == n, ('置換の出現数が違う', h, a, s.count(a), n)
            s = s.replace(a, b)
        compile(s, f'p130cell{k}', 'exec')
        code[k]['source'] = s.splitlines(keepends=True)
        hit[h] = k
    # 他に古い重み・θ・Dataset の名前が残っていない
    allc = '\n'.join(S(c) for c in code)
    for bad in ('casmi26-p128-c', THETA_OLD, "f'delta_s{", MAN_OLD):
        assert bad not in allc, ('古い文字列が残った', bad)
    return nb, hit


def main():
    ds = json.load(open(EV / 'dataset.json'))
    man_new = ds['manifest_sha']
    mk128, mk131 = json.load(open(MK128)), json.load(open(MK131))
    p128g = Path(mk128['kernels']['g']['out']); raw = p128g.read_bytes()
    assert sha_b(raw) == mk128['kernels']['g']['out_sha'], 'p128g の NB が make_nb の出力と違う'
    p131g = Path(mk131['kernels']['g']['out']); raw131 = p131g.read_bytes()
    assert sha_b(raw131) == mk131['kernels']['g']['out_sha'], 'p131g の NB が patch_nb の出力と違う'
    nb_r, hit = apply(json.loads(raw), man_new)
    nb2, info, old, new = patch_nb(nb_r, n_code_ok=(N_CODE,))
    out = json.dumps(nb2, indent=1, ensure_ascii=False) + '\n'
    # identity control (可換): 置換(patch_nb(p128g)) = patch_nb(置換(p128g))
    nb131_r, hit131 = apply(json.loads(raw131), man_new)
    out_c = json.dumps(nb131_r, indent=1, ensure_ascii=False) + '\n'
    assert out == out_c, '置換と patch_nb が可換でない (patch_nb が置換の行に触れた)'
    outd = KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBNAME).write_text(out)
    km0 = json.load(open(p131g.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    srcs = [s.replace('casmi26-p128-c', 'casmi26-p130-c') for s in km0['dataset_sources']]
    assert srcs.count('kanekotakafumi/casmi26-p130-c') == 1 and not any('p128-c' in s for s in srcs), srcs
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBNAME, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    # 差 (p131g = δ+守りの LB の版 → p130g) は置換の行だけ
    a = [S(c) for c in json.loads(raw131)['cells'] if c['cell_type'] == 'code']
    b = [S(c) for c in nb2['cells'] if c['cell_type'] == 'code']
    chg = [k for k in range(N_CODE) if a[k] != b[k]]
    assert chg == sorted(hit.values()), (chg, hit)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(a)).split('\n'),
                                          '\n'.join(f'### code {k}\n' + s for k, s in enumerate(b)).split('\n'),
                                          'p131g (6c7e9d30)', 'p130g', lineterm='', n=0))
    nl = sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++'))
    (EV / 'nb_diff.txt').write_text(diff + '\n')
    res = dict(base_p128g=str(p128g), base_p128g_sha=mk128['kernels']['g']['out_sha'], ref_p131g=str(p131g), ref_p131g_sha=mk131['kernels']['g']['out_sha'],
               manifest_sha=man_new, theta=float(THETA_NEW), n_trees=370, kernel_id=km['id'], out=str(outd / NBNAME), out_sha=sha_b(out.encode()),
               n_code=N_CODE, replaced_code=hit, changed_vs_p131g=chg, diff_plus_lines=nl, commute_with_patch_nb=True,
               patch_info={k: info[k] for k in ('keys_sha', 'canon_sha', 'modified', 'n_code', 'at', 'names')},
               code_cells=mk128['kernels']['g']['code_cells'], dataset_sources=km['dataset_sources'])
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p130 make_nb]', json.dumps(dict(out_sha=res['out_sha'][:12], changed_vs_p131g=chg, diff_plus_lines=nl), ensure_ascii=False))


if __name__ == '__main__':
    main()
