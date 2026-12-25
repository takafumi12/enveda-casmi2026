"""infra-patchnb: 見出しで探す形に直した p131_patch_nb.patch_nb と p131_t0・p131_smoke_t の確かめ (CPU だけ、NB は動かさない)。

  identity : p128g・p128d の NB に当てた出力が、直す前の出力 (PROP-131 の casmi26-p131{g,d}-src の NB、make_nb.json の out_sha) とバイト一致
             p131_t0 (cells・t_terms・forecast) と p131_smoke_t (t_smoke) を今の保存物から計算し直し、evidence の JSON と一致
  陽性     : PROP-129 の NB (code 48) に当てて落ちない。差したセル以外は 2 行目の P131_AT の 1 行だけが増える (diff で数える)、
             129 の 3 セルも同じ。H の必須の名前が 129 の序数 (見出しから引いた値) になる
  陽性対照 : 見出しを 1 つ消す・2 つにする・code の数を許す集合の外にする NB で assert が落ちる
出力: experiments/evidence/infra-patchnb/check.json
usage (worktree): scripts/run_limited.sh --cores 1 .venv/bin/python scripts/patchnb_check.py
"""
import difflib, hashlib, json, sys, tempfile
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WT / 'scripts'))
import p131_patch_nb as pn  # noqa: E402
import p131_t0 as t0  # noqa: E402
import p131_smoke_t as st  # noqa: E402

KP = (WT / 'data').resolve() / 'processed/kaggle_push'
EV = WT / 'experiments/evidence/infra-patchnb'
P129_HEADS = ('# [PROP-129] 束の重み・RELX・守りの Dataset', '# [PROP-129] 束のまとめた C と守り', '# [PROP-129] 束と守りの健全性')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(nb):
    return (json.dumps(nb, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def same_json(obj, path):
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str)) == json.load(open(path))


def identity():
    mk = json.load(open(WT / 'experiments/evidence/p131-smoke/make_nb.json'))
    out = {}
    for kn, want in (('g', '6c7e9d30'), ('d', '2f1f86be')):
        k = mk['kernels'][kn]
        base = KP / f'casmi26-p128{kn}-src/casmi26-p128{kn}.ipynb'
        raw = base.read_bytes()
        assert sha(raw) == k['base_sha'], ('p128 の NB が make_nb.json の base と違う', kn)
        nb2, info, _, _ = pn.patch_nb(json.loads(raw))
        b = dump(nb2)
        ref = (KP / f'casmi26-p131{kn}-src/casmi26-p131{kn}.ipynb').read_bytes()
        out[kn] = dict(base_sha=sha(raw)[:8], out_sha=sha(b)[:8], ref_sha=sha(ref)[:8], want=want,
                       byte_equal=b == ref and sha(b) == k['out_sha'] and sha(b).startswith(want),
                       info_same=(info['changed_code'] == k['changed_code'] and info['modified'] == k['modified'] and info['n_code'] == k['n_code']),
                       at=info['at'], names=info['names'])
    # t0・smoke_t: 今の保存物から計算し直して evidence と比べる (EV は書かない)
    C = t0.cells()
    T = t0.t_terms(C)
    F = t0.forecast(T, t0.jl(t0.EV / 'bench.json'))
    tz = {}
    with tempfile.TemporaryDirectory() as td:
        st.EV = Path(td)
        st.main()
        tz['t_smoke'] = json.load(open(Path(td) / 't_smoke.json')) == json.load(open(WT / 'experiments/evidence/p131-smoke/t_smoke.json'))
    out['t0_smoke_t'] = dict(cells=same_json(C, t0.EV / 'cells.json'), t_terms=same_json(T, t0.EV / 't_terms.json'),
                             forecast=same_json(F, t0.EV / 'forecast.json'), **tz)
    return out


def positive():
    p = KP / 'casmi26-p129-src/casmi26-p129.ipynb'
    raw = p.read_bytes()
    nb = json.loads(raw)
    nb2, info, old, new = pn.patch_nb(nb)
    code_at = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    at, nm = info['at'], info['names']
    per = {}
    for k in range(len(old)):
        if k in info['modified'] or old[k] == new[k]:
            continue
        d = [x for x in difflib.ndiff(old[k].splitlines(), new[k].splitlines()) if x[:2] in ('- ', '+ ')]
        per[k] = d
    one_line = all(len(d) == 1 and d[0].startswith("+ globals().get('P131_AT', lambda _c: None)('nb") for d in per.values())
    i129 = [pn.find_code(old, h) for h in P129_HEADS]
    c129 = {k: dict(head=old[k].split('\n', 1)[0][:40], diff=per.get(k), same_as_label=new[k] == pn.label(old[k], f'nb{code_at[k]}')) for k in i129}
    hsrc = new[at['h']]
    need = f"_NEED131 = {{'score_key': ('{nm['e1']}', '{nm['m35']}', '{nm['m37']}'), 'canonicalize_smiles_to_ik14': ('{nm['m35']}', '{nm['add']}')}}"
    # 名前が指すセルの見出しが正しいこと (全セルの序数 nbNN → そのセルの 1 行目)
    heads_ok = all(''.join(nb['cells'][int(nm[k][2:])]['source']).startswith(pn.HEAD[k]) for k in nm)
    return dict(nb_sha=sha(raw)[:8], out_sha=sha(dump(nb2))[:8], n_code=info['n_code'], at=at, names=nm, modified=info['modified'],
                n_changed=len(info['changed_code']), n_label_only=len(per), label_only_one_line=one_line,
                p129_cells=c129, p129_cells_ok=all(v['same_as_label'] and v['diff'] and len(v['diff']) == 1 for v in c129.values()),
                h_need_line=need in hsrc, h_nb37_hit=f"get('{nm['m37']}', {{}})" in hsrc, heads_ok=heads_ok,
                m1_at=f"P131_AT('{nm['m1']}')" in new[at['m1']])


def neg_controls():
    nb = json.load(open(KP / 'casmi26-p128g-src/casmi26-p128g.ipynb'))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    res = {}

    def run(name, mut):
        x = json.loads(json.dumps(nb))
        mut([c for c in x['cells'] if c['cell_type'] == 'code'], x)
        try:
            pn.patch_nb(x)
            res[name] = dict(raised=False)
        except AssertionError as e:
            res[name] = dict(raised=True, msg=str(e)[:160])

    for k in pn.ORDER:   # 見出しを 1 つ消す (1 行目の先頭を別の注釈に)
        h = pn.HEAD[k]
        i = next(j for j, c in enumerate(code) if ''.join(c['source']).startswith(h))

        def mut(cs, x, i=i):
            s = ''.join(cs[i]['source'])
            cs[i]['source'] = ['# (見出しを消した)' + s[1:]]
        run(f'drop_{k}', mut)

    def dup(cs, x):   # e1 の見出しを別のセルにも付ける (2 つ)
        cs[16]['source'] = [pn.HEAD['e1'] + ' (複製)\n' + ''.join(cs[16]['source'])]
    run('dup_e1', dup)

    def extra(cs, x):   # code を 1 つ足す (46 = 許す集合の外)
        x['cells'].append(dict(cell_type='code', metadata={}, outputs=[], execution_count=None, source=['# 足したセル\n', 'pass\n']))
    run('n_code_46', extra)
    return res


def main():
    EV.mkdir(parents=True, exist_ok=True)
    I = identity()
    P = positive()
    N = neg_controls()
    ok = (all(I[k]['byte_equal'] and I[k]['info_same'] for k in ('g', 'd')) and all(I['t0_smoke_t'].values())
          and P['label_only_one_line'] and P['p129_cells_ok'] and P['h_need_line'] and P['h_nb37_hit'] and P['heads_ok'] and P['m1_at']
          and all(v['raised'] for v in N.values()))
    res = dict(ok=ok, identity=I, positive_p129=P, neg_controls=N, patch_nb_sha=sha((WT / 'scripts/p131_patch_nb.py').read_bytes())[:8])
    json.dump(res, open(EV / 'check.json', 'w'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(dict(ok=ok, identity={k: (v.get('byte_equal'), v.get('info_same')) if k != 't0_smoke_t' else v for k, v in I.items()},
                          p129=dict((k, P[k]) for k in ('n_code', 'names', 'modified', 'n_label_only', 'label_only_one_line', 'p129_cells_ok', 'h_need_line', 'heads_ok')),
                          neg={k: v['raised'] for k, v in N.items()}), ensure_ascii=False))
    assert ok, '確かめが通らない'


if __name__ == '__main__':
    main()
