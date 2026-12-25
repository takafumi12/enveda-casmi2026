"""PROP-133 段 ④: δ_J+守りの NB (PROP-130 の casmi26-p130g、LB 0.369、sha を p130-smoke/make_nb.json で照合) を写し、C の重みを
LB の腕 2 本の Dataset (scripts/p133/lb_dataset.py) に差し替える (push はしない)。kernel は 2 本:
  d: casmi26-p133d-src = D_r3+守り (θ q50 = 1.9388000071367213、木 236、Dataset casmi26-p133d-c)
  a: casmi26-p133a-src = A′+守り   (θ q50 = 2.0115132073416913、木 224、Dataset casmi26-p133a-c)

差し替え (code セルの文字列の置換、見出しで探し各置換の出現数を assert。それ以外のセルは 1 文字も変えない):
  # [PROP-128] δ の重み・注入の器・守りの Dataset: casmi26-p130-c → casmi26-p133<x>-c (3)・MANIFEST の sha・arm / θ / 木の数の assert・
      重みの名前 delta_J_s → <腕>_s・current_iteration の 370 → 木・P128 の記録の prop
  # [PROP-102p 追加] LOADED の検査: casmi26-p130-c → casmi26-p133<x>-c (3)
  # [PROP-128] δ と守りの健全性: hidden の θ の照合 (1)
  kernel-metadata: casmi26-p130g-src の写しで id・title・code_file と dataset_sources の casmi26-p130-c → casmi26-p133<x>-c
確かめ (どれかが落ちたら NB を書かない): E1 = 置換を逆に戻すと p130g と byte 一致 / E2 = d の NB に d → a の置換を当てると a の NB と byte 一致
  (2 本の差は腕の文字列だけ) / 古い Dataset 名・θ・重みの名前・MANIFEST が残っていない
出力: data/processed/kaggle_push/casmi26-p133{d,a}-src/{casmi26-p133{d,a}.ipynb,kernel-metadata.json}、
      experiments/evidence/p133-smoke/make_nb.json (kernels.{d,a}、smoke_lib の前段が照合)・nb_diff_{d,a}.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p133/lb_make_nb.py
"""
import difflib, hashlib, json
from pathlib import Path

WT = Path(__file__).resolve().parent.parent.parent
KP = (WT / 'data').resolve() / 'processed/kaggle_push'
EV = WT / 'experiments/evidence/p133-smoke'
MK130 = WT / 'experiments/evidence/p130-smoke/make_nb.json'
B130_SHA = '19cb8a7662b474829a617eaa74ce457fb4306c4a151fe585b310666830741db6'
TH130, NT130, MAN130 = '1.8899601718792158', 370, '5a82828f856bc6fc29d16df47b43e56e5a0a8e4e6a396b0c1b444105f03de157'
N_CODE = 45
H14 = '# [PROP-128] δ の重み・注入の器・守りの Dataset'
H31 = '# [PROP-102p 追加] LOADED の検査'
H43 = '# [PROP-128] δ と守りの健全性'


def sha_b(b):
    return hashlib.sha256(b).hexdigest()


def S(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def rules(ds):
    """ds = dataset.json の 1 本 → 見出し → [(旧, 新, 出現数)]"""
    x, arm, th, nt, man = ds['x'], ds['arm'], repr(float(ds['theta'])), int(ds['n_trees']), ds['manifest_sha']
    name = f'casmi26-p133{x}-c'
    return {
        H14: [("casmi26-p130-c", name, 3),
              (f"P128_MAN_SHA = '{MAN130}'", f"P128_MAN_SHA = '{man}'", 1),
              (f"assert P128_FJ.get('arm') == 'delta_J' and P128_THETA_ON == {TH130} and P128_FJ['n_trees'] == {NT130} and",
               f"assert P128_FJ.get('arm') == '{arm}' and P128_THETA_ON == {th} and P128_FJ['n_trees'] == {nt} and", 1),
              ("f'delta_J_s{_s}.txt'", f"f'{arm}_s{{_s}}.txt'", 1),
              (f"current_iteration() == {NT130},", f"current_iteration() == {nt},", 1),
              ("P128 = dict(prop='PROP-130',", "P128 = dict(prop='PROP-133',", 1)],
        H31: [("casmi26-p130-c", name, 3)],
        H43: [(f"P128_THETA_ON == {TH130}", f"P128_THETA_ON == {th}", 1)],
    }


def cells(nb):
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code) == N_CODE, len(code)
    return code


def find(code, h):
    ks = [k for k, c in enumerate(code) if S(c).startswith(h)]
    assert len(ks) == 1, ('見出しのセルが 1 つでない', h, ks)
    return ks[0]


def apply(nb, rs, rev=False):
    nb = json.loads(json.dumps(nb))
    code = cells(nb)
    hit = {}
    for h, reps in rs.items():
        k = find(code, h); s = S(code[k])
        for a, b, n in (reversed(reps) if rev else reps):
            o, w = (b, a) if rev else (a, b)
            assert s.count(o) == n, ('置換の出現数が違う', h, o[:80], s.count(o), n)
            s = s.replace(o, w)
        compile(s, f'p133cell{k}', 'exec')
        code[k]['source'] = s.splitlines(keepends=True)
        hit[h] = k
    return nb, hit


def dump(nb):
    return json.dumps(nb, indent=1, ensure_ascii=False) + '\n'


def main():
    mk = json.load(open(MK130))
    p130g = Path(mk['out']); raw = p130g.read_bytes()
    assert sha_b(raw) == mk['out_sha'] == B130_SHA, 'p130g の NB が make_nb の出力と違う'
    base = json.loads(raw)
    assert dump(base) == raw.decode(), 'p130g の NB の書き方が dump と違う (E1 が byte で比べられない)'
    km0 = json.load(open(p130g.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    DS = {d['x']: d for d in json.load(open(EV / 'dataset.json'))}
    res = dict(base_p130g=str(p130g), base_p130g_sha=B130_SHA, kernels={})
    out_nb = {}
    for x in ('d', 'a'):
        rs = rules(DS[x])
        nb, hit = apply(base, rs)
        allc = '\n'.join(S(c) for c in cells(nb))
        for bad in ('casmi26-p130-c', TH130, "f'delta_J_s{", MAN130, "'delta_J'"):
            assert bad not in allc, ('古い文字列が残った', x, bad)
        txt = dump(nb)
        back, _ = apply(json.loads(txt), rs, rev=True)
        assert dump(back) == raw.decode(), ('E1: 戻すと p130g と一致しない', x)
        kid, nbname = f'casmi26-p133{x}-src', f'casmi26-p133{x}.ipynb'
        outd = KP / kid; outd.mkdir(parents=True, exist_ok=True)
        (outd / nbname).write_text(txt)
        srcs = [s.replace('casmi26-p130-c', f'casmi26-p133{x}-c') for s in km0['dataset_sources']]
        assert srcs.count(f'kanekotakafumi/casmi26-p133{x}-c') == 1 and not any('p130-c' in s for s in srcs), srcs
        km = dict(km0, id=f'kanekotakafumi/{kid}', title=kid, code_file=nbname, dataset_sources=srcs)
        json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
        a_ = [S(c) for c in cells(base)]; b_ = [S(c) for c in cells(nb)]
        chg = [k for k in range(N_CODE) if a_[k] != b_[k]]
        assert chg == sorted(hit.values()), (chg, hit)
        diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                              '\n'.join(f'### code {k}\n' + s for k, s in enumerate(b_)).split('\n'),
                                              'p130g (19cb8a76)', kid, lineterm='', n=0))
        (EV / f'nb_diff_{x}.txt').write_text(diff + '\n')
        out_nb[x] = txt
        res['kernels'][x] = dict(arm=DS[x]['arm'], kernel_id=km['id'], out=str(outd / nbname), out_sha=sha_b(txt.encode()), manifest_sha=DS[x]['manifest_sha'],
                                 theta=DS[x]['theta'], n_trees=DS[x]['n_trees'], replaced_code=hit, changed_vs_p130g=chg,
                                 diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
                                 E1_revert_eq_p130g=True, dataset_sources=srcs)
    # E2: d → a の置換 (腕の文字列だけ) で d の NB が a の NB になる
    rd, ra = rules(DS['d']), rules(DS['a'])
    t = out_nb['d']
    pairs = sorted({(b1, b2) for h in rd for (_, b1, _), (_, b2, _) in zip(rd[h], ra[h]) if b1 != b2}, key=lambda p: -len(p[0]))
    for b1, b2 in pairs:
        t = t.replace(b1, b2)
    t = t.replace('casmi26-p133d-c', 'casmi26-p133a-c')
    res['E2_d_to_a_eq'] = t == out_nb['a']
    assert res['E2_d_to_a_eq'], 'E2: d の NB を腕の文字列だけ替えても a の NB にならない'
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p133 make_nb]', json.dumps({x: dict(sha=v['out_sha'][:12], changed=v['changed_vs_p130g'], plus=v['diff_plus_lines']) for x, v in res['kernels'].items()},
                                       ensure_ascii=False), 'E2', res['E2_d_to_a_eq'])


if __name__ == '__main__':
    main()
