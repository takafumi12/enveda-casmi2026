"""PROP-135 段 2: NB casmi26-p135-src (C_a+守り) を scripts/p133/lb_make_nb.py の器で作る (push はしない)。

3 本目の腕として p130g (sha 19cb8a76) の写しに腕の文字列だけを置換する (lb_make_nb.rules を Dataset 名 casmi26-p135-c・prop PROP-135 に替えた物)。
確かめ (I5): (i) E1 = 置換を逆に戻すと p130g と byte 一致 (ii) E2 型 2 本 = 133 の d・a の NB (p135-rule に固定した sha) に d → 135・a → 135 の
置換を当てると 135 の NB と byte 一致 (iii) 古い Dataset 名・θ・重みの名前・MANIFEST が残らない (iv) kernel-metadata の dataset_sources は
p130g の写しの casmi26-p130-c を casmi26-p135-c に替えただけ (p133a-c・p133d-c を載せない)・internet off・GPU off (置くだけのノートブック)
出力: data/processed/kaggle_push/casmi26-p135-src/{casmi26-p135.ipynb,kernel-metadata.json}、experiments/evidence/p135-smoke/make_nb.json・nb_diff_c.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p135/lb_make_nb.py
"""
import difflib, json, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import lb_make_nb as LM  # noqa: E402

WT = Path(ROOT)
EV = WT / 'experiments/evidence/p135-smoke'
RULE = json.load(open(WT / 'experiments/evidence/p135-rule/rules.json'))
PIN = {'a': RULE['version_pins']['p133a_nb_sha'], 'd': RULE['version_pins']['p133d_nb_sha']}
NAME, KID, NBN = 'casmi26-p135-c', 'casmi26-p135-src', 'casmi26-p135.ipynb'


def rules135(ds):
    r = LM.rules(dict(ds, x='__X__'))
    out = {}
    for h, reps in r.items():
        out[h] = [(a, b.replace('casmi26-p133__X__-c', NAME).replace("P128 = dict(prop='PROP-133',", "P128 = dict(prop='PROP-135',"), n)
                  for a, b, n in reps]
    return out


def main():
    mk = json.load(open(LM.MK130))
    p130g = Path(mk['out']); raw = p130g.read_bytes()
    assert LM.sha_b(raw) == mk['out_sha'] == LM.B130_SHA
    base = json.loads(raw)
    assert LM.dump(base) == raw.decode()
    km0 = json.load(open(p130g.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    ds = json.load(open(EV / 'dataset.json'))[0]
    assert ds['name'] == NAME and ds['arm'] == 'C_a'
    rs = rules135(ds)
    nb, hit = LM.apply(base, rs)
    allc = '\n'.join(LM.S(c) for c in LM.cells(nb))
    for bad in ('casmi26-p130-c', LM.TH130, "f'delta_J_s{", LM.MAN130, "'delta_J'", 'casmi26-p133', "prop='PROP-133'"):
        assert bad not in allc, ('古い文字列が残った', bad)
    txt = LM.dump(nb)
    back, _ = LM.apply(json.loads(txt), rs, rev=True)
    assert LM.dump(back) == raw.decode(), 'E1: 戻すと p130g と一致しない'
    outd = LM.KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    srcs = [s.replace('casmi26-p130-c', NAME) for s in km0['dataset_sources']]
    assert srcs.count(f'kanekotakafumi/{NAME}') == 1 and not any('p130-c' in s or 'p133' in s for s in srcs), srcs
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [LM.S(c) for c in LM.cells(base)]; b_ = [LM.S(c) for c in LM.cells(nb)]
    chg = [k for k in range(LM.N_CODE) if a_[k] != b_[k]]
    assert chg == sorted(hit.values()), (chg, hit)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### code {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p130g (19cb8a76)', KID, lineterm='', n=0))
    (EV / 'nb_diff_c.txt').write_text(diff + '\n')
    # E2 型 2 本: 133 の d・a の NB (固定した sha) → 135
    DS133 = {d['x']: d for d in json.load(open(WT / 'experiments/evidence/p133-smoke/dataset.json'))}
    M133 = json.load(open(WT / 'experiments/evidence/p133-smoke/make_nb.json'))['kernels']
    e2 = {}
    for x in ('a', 'd'):
        p = Path(M133[x]['out']); t = p.read_text()
        assert LM.sha_b(t.encode()) == PIN[x] == M133[x]['out_sha'], (x, '133 の NB が p135-rule の固定した版と違う')
        r1 = LM.rules(DS133[x])
        pairs = sorted({(b1, b2) for h in r1 for (_, b1, _), (_, b2, _) in zip(r1[h], rs[h]) if b1 != b2}, key=lambda q: -len(q[0]))
        for b1, b2 in pairs:
            t = t.replace(b1, b2)
        t = t.replace(f'casmi26-p133{x}-c', NAME)
        e2[x] = t == txt
        km133 = json.load(open(p.parent / 'kernel-metadata.json'))
        assert [s.replace(f'casmi26-p133{x}-c', NAME) for s in km133['dataset_sources']] == srcs, (x, 'metadata の dataset_sources の差が名前だけでない')
        assert {k: v for k, v in km133.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')} == \
               {k: v for k, v in km.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')}
    assert all(e2.values()), ('E2: 133 の NB を腕の文字列だけ替えても 135 の NB にならない', e2)
    res = dict(base_p130g=str(p130g), base_p130g_sha=LM.B130_SHA,
               kernels={'c': dict(arm='C_a', kernel_id=km['id'], out=str(outd / NBN), out_sha=LM.sha_b(txt.encode()), manifest_sha=ds['manifest_sha'],
                                  theta=ds['theta'], n_trees=ds['n_trees'], replaced_code=hit, changed_vs_p130g=chg,
                                  diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
                                  E1_revert_eq_p130g=True, dataset_sources=srcs, enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])},
               E2_a_to_c_eq=e2['a'], E2_d_to_c_eq=e2['d'], pins=PIN)
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p135 make_nb]', res['kernels']['c']['out_sha'][:12], chg, 'E2', e2)


if __name__ == '__main__':
    main()
