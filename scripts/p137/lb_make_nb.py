"""PROP-137 段 2 の 2-4: NB casmi26-p137-src (NP_full+守り) を scripts/p133/lb_make_nb.py の器で作る (push はしない)。scripts/p135/lb_make_nb.py の型。

p130g (sha 19cb8a76) の写しに腕の文字列だけを置換する (lb_make_nb.rules を Dataset 名 casmi26-p137-c・prop PROP-137 に替えた物)。
確かめ (I5): (i) E1 = 置換を逆に戻すと p130g と byte 一致 (ii) E2 型 2 本 = 133a の NB (LB 0.370 の相手) と 135 の NB (LB に出した C_a+守り) を、
pins.json (smoke の前に固定した sha) で照らしてから腕の文字列だけ 137 に替えると 137 の NB と byte 一致 (iii) 古い Dataset 名・θ・重みの名前・MANIFEST が
残らない (iv) kernel-metadata の dataset_sources は p130g の写しの casmi26-p130-c を casmi26-p137-c に替えただけ・internet off・GPU off (置くだけのノートブック)
出力: data/processed/kaggle_push/casmi26-p137-src/{casmi26-p137.ipynb,kernel-metadata.json}、experiments/evidence/p137-smoke/make_nb.json・nb_diff_n.txt
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p137/lb_make_nb.py
"""
import difflib, json, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import lb_make_nb as LM  # noqa: E402

WT = Path(ROOT)
EV = WT / 'experiments/evidence/p137-smoke'
PINS = json.load(open(EV / 'pins.json'))
NAME, KID, NBN = 'casmi26-p137-c', 'casmi26-p137-src', 'casmi26-p137.ipynb'


def rules_for(ds, name, prop):
    """LM.rules (133 の名前) を Dataset 名 name・prop に替えた物"""
    r = LM.rules(dict(ds, x='__X__'))
    return {h: [(a, b.replace('casmi26-p133__X__-c', name).replace("P128 = dict(prop='PROP-133',", f"P128 = dict(prop='{prop}',"), n)
                for a, b, n in reps] for h, reps in r.items()}


def to137(t, r_src, rs, name_src):
    pairs = sorted({(b1, b2) for h in r_src for (_, b1, _), (_, b2, _) in zip(r_src[h], rs[h]) if b1 != b2}, key=lambda q: -len(q[0]))
    for b1, b2 in pairs:
        t = t.replace(b1, b2)
    return t.replace(name_src, NAME)


def main():
    mk = json.load(open(LM.MK130))
    p130g = Path(mk['out']); raw = p130g.read_bytes()
    assert LM.sha_b(raw) == mk['out_sha'] == LM.B130_SHA
    base = json.loads(raw)
    assert LM.dump(base) == raw.decode()
    km0 = json.load(open(p130g.parent / 'kernel-metadata.json'))
    assert km0['enable_gpu'] is False and km0['enable_internet'] is False and km0['is_private'] is True
    ds = json.load(open(EV / 'dataset.json'))[0]
    assert ds['name'] == NAME and ds['arm'] == 'NP_full'
    rs = rules_for(ds, NAME, 'PROP-137')
    nb, hit = LM.apply(base, rs)
    allc = '\n'.join(LM.S(c) for c in LM.cells(nb))
    for bad in ('casmi26-p130-c', LM.TH130, "f'delta_J_s{", LM.MAN130, "'delta_J'", 'casmi26-p133', 'casmi26-p135', "prop='PROP-133'", "prop='PROP-135'"):
        assert bad not in allc, ('古い文字列が残った', bad)
    txt = LM.dump(nb)
    back, _ = LM.apply(json.loads(txt), rs, rev=True)
    assert LM.dump(back) == raw.decode(), 'E1: 戻すと p130g と一致しない'
    outd = LM.KP / KID; outd.mkdir(parents=True, exist_ok=True)
    (outd / NBN).write_text(txt)
    srcs = [s.replace('casmi26-p130-c', NAME) for s in km0['dataset_sources']]
    assert srcs.count(f'kanekotakafumi/{NAME}') == 1 and not any('p130-c' in s or 'p133' in s or 'p135' in s for s in srcs), srcs
    km = dict(km0, id=f'kanekotakafumi/{KID}', title=KID, code_file=NBN, dataset_sources=srcs)
    json.dump(km, open(outd / 'kernel-metadata.json', 'w'), indent=1)
    a_ = [LM.S(c) for c in LM.cells(base)]; b_ = [LM.S(c) for c in LM.cells(nb)]
    chg = [k for k in range(LM.N_CODE) if a_[k] != b_[k]]
    assert chg == sorted(hit.values()), (chg, hit)
    diff = '\n'.join(difflib.unified_diff('\n'.join(f'### code {k}\n' + s for k, s in enumerate(a_)).split('\n'),
                                          '\n'.join(f'### code {k}\n' + s for k, s in enumerate(b_)).split('\n'), 'p130g (19cb8a76)', KID, lineterm='', n=0))
    (EV / 'nb_diff_n.txt').write_text(diff + '\n')
    # E2 型 2 本: 133a の NB・135 の NB (pins.json の sha) → 137
    DS133 = {d['x']: d for d in json.load(open(WT / 'experiments/evidence/p133-smoke/dataset.json'))}
    M133 = json.load(open(WT / 'experiments/evidence/p133-smoke/make_nb.json'))['kernels']
    DS135 = json.load(open(WT / 'experiments/evidence/p135-smoke/dataset.json'))[0]
    M135 = json.load(open(WT / 'experiments/evidence/p135-smoke/make_nb.json'))['kernels']['c']
    src = {'p133a': (Path(M133['a']['out']), PINS['p133a_nb_sha'], LM.rules(DS133['a']), 'casmi26-p133a-c'),
           'p135': (Path(M135['out']), PINS['p135_nb_sha'], rules_for(DS135, 'casmi26-p135-c', 'PROP-135'), 'casmi26-p135-c')}
    e2 = {}
    for x, (p, pin, r_src, nm) in src.items():
        t = p.read_text()
        assert LM.sha_b(t.encode()) == pin, (x, 'NB が pins.json の固定した版と違う')
        e2[x] = to137(t, r_src, rs, nm) == txt
        kms = json.load(open(p.parent / 'kernel-metadata.json'))
        assert [s.replace(nm, NAME) for s in kms['dataset_sources']] == srcs, (x, 'metadata の dataset_sources の差が名前だけでない')
        assert {k: v for k, v in kms.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')} == \
               {k: v for k, v in km.items() if k not in ('id', 'title', 'code_file', 'dataset_sources')}
    assert all(e2.values()), ('E2: 相手の NB を腕の文字列だけ替えても 137 の NB にならない', e2)
    res = dict(base_p130g=str(p130g), base_p130g_sha=LM.B130_SHA,
               kernels={'n': dict(arm='NP_full', kernel_id=km['id'], out=str(outd / NBN), out_sha=LM.sha_b(txt.encode()), manifest_sha=ds['manifest_sha'],
                                  theta=ds['theta'], n_trees=ds['n_trees'], replaced_code=hit, changed_vs_p130g=chg,
                                  diff_plus_lines=sum(1 for l in diff.split('\n') if l.startswith('+') and not l.startswith('+++')),
                                  E1_revert_eq_p130g=True, dataset_sources=srcs, enable_internet=km['enable_internet'], enable_gpu=km['enable_gpu'])},
               E2_p133a_to_n_eq=e2['p133a'], E2_p135_to_n_eq=e2['p135'], pins=PINS)
    json.dump(res, open(EV / 'make_nb.json', 'w'), indent=1, ensure_ascii=False)
    print('[p137 make_nb]', res['kernels']['n']['out_sha'][:12], chg, 'E2', e2)


if __name__ == '__main__':
    main()
