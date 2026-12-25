"""PROP-134 段 2: e1 の注入の特徴 (p128_h の器) を、上流の部品を選んで回す包み (.venv_fwd、GPU)。

p128_h.main をそのまま呼び、部品の差し替え (hj_parts・hj_check) と出力の置き場だけを束縛し直す:
  --parts up1 : Q 4 本 = p134/q_up1/fp_{single,merged}_all_q_up1_s{7,17}_last.pt、own D = p134/dft_up1/own_d_s11/dft_ema.pt、
                fragnet = p134/fn_up1/tables/jh/res/fragnet (NB の cell 9 の _FRAG102S を置換)。sha は evidence p134-up/up1_outputs.json と照合
  --parts old : p128 の H・J の器と同じ部品 (p096 all_q・dft_v1) + fragnet は Dataset casmi26-p103-own の jh の実体 (中身は NB と同じ)。K4 (a) 用
  --parts nb  : 差し替えなし (lane は NB の qfull のまま = p128 の lane と同じ)。K4 (a) の lane の対照
up1・old は lane の set にも部品を当てる (p128_h.PARTS_IN_LANE)。出力は data/processed/p134/hfeat/<set>_<parts>[_tag]/c<k>of<n>.pkl (p128 の dir は触らない)
usage:
  P128_MODE=set CUDA_VISIBLE_DEVICES=$(scripts/gpu_pick.sh) CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p134/hfeat.py \
     --parts up1 --set h --chunk 0/2 [--qids file] [--tag t]
"""
import hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import p128_h as H  # noqa: E402

PR = H.PR
UP1_SHA = json.load(open(os.path.join(ROOT, 'experiments/evidence/p134-up/up1_outputs.json')))
FRAG_LINE = "_FRAG102S = os.path.join(P102S_DS, 'fragnet')"
NB_QNETS = ("QNETS = {7: ('fp_single_all_qfull_s7_last.pt', 'fp_merged_all_qfull_s7_last.pt'), "
            "17: ('fp_single_all_qfull_s17_last.pt', 'fp_merged_all_qfull_s17_last.pt')}")


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def parts_of(name):
    if name == 'up1':
        qdir = os.path.join(PR, 'p134/q_up1'); stem = 'all_q_up1'
        q = {f'fp_{v}_{stem}_s{s}_last.pt': UP1_SHA[f'p134/q_up1/fp_{v}_{stem}_s{s}_last.pt'] for s in (7, 17) for v in ('single', 'merged')}
        d = os.path.join(PR, 'p134/dft_up1/own_d_s11/dft_ema.pt'); dsha = UP1_SHA['p134/dft_up1/own_d_s11/dft_ema.pt']
        fr = os.path.join(PR, 'p134/fn_up1/tables/jh/res/fragnet')
        frsha = UP1_SHA['p134/fn_up1/tables/jh/res/fragnet/stageB.txt']
    elif name == 'old':
        qdir, stem, q = H.HJ_QDIR, 'all_q', dict(H.HJ_Q_SHA)
        d, dsha = H.HJ_OWN_D, H.HJ_OWN_D_SHA
        fr = os.path.realpath(os.path.join(PR, 'kaggle_assets/casmi26-p103-own/fragnet'))
        frsha = sha256(os.path.join(fr, 'stageB.txt'))
    else:
        raise ValueError(name)
    return dict(name=name, q_dir=qdir, stem=stem, q=q, own_d=d, own_d_sha=dsha, frag=fr, frag_stageB_sha=frsha)


def make_hj_parts(P):
    def hj_parts(cells):
        def sub(s, old, new):
            assert s.count(old) == 1, (old[:80], s.count(old))
            return s.replace(old, new)
        c4, c9 = cells[4], cells[9]
        m = re.search(r"^P096_Q_SHA = \{[^\n]*\}$", c4, re.M)
        assert m and 'qfull' in m.group(0), 'cell 4 の P096_Q_SHA'
        c4 = sub(c4, m.group(0), 'P096_Q_SHA = ' + repr(P['q']) + f"   # [p134 {P['name']}]")
        c4 = sub(c4, "P096_Q_DIR = os.path.dirname(find('fp_single_all_qfull_s7_last.pt'))", f"P096_Q_DIR = {P['q_dir']!r}   # [p134 {P['name']}]")
        st = P['stem']
        c9 = sub(c9, NB_QNETS, f"QNETS = {{7: ('fp_single_{st}_s7_last.pt', 'fp_merged_{st}_s7_last.pt'), "
                               f"17: ('fp_single_{st}_s17_last.pt', 'fp_merged_{st}_s17_last.pt')}}   # [p134 {P['name']}]")
        c9 = sub(c9, "_FE102 = [os.path.join(P102S_DS, 'p103_own_d_full.pt')]", f"_FE102 = [{P['own_d']!r}]   # [p134 {P['name']}]")
        c9 = sub(c9, f"assert sha256(_FE102[0]) == '{H.NB_OWN_D_SHA}'", f"assert sha256(_FE102[0]) == '{P['own_d_sha']}'")
        c9 = sub(c9, FRAG_LINE, f"_FRAG102S = {P['frag']!r}   # [p134 {P['name']}]")
        out = list(cells); out[4], out[9] = c4, c9
        return out
    return hj_parts


def make_hj_check(P):
    def hj_check(ns):
        assert ns['P096_Q_DIR'] == P['q_dir'], ns['P096_Q_DIR']
        names = [x for pr in ns['QNETS'].values() for x in pr]
        assert sorted(names) == sorted(P['q']) and all(sha256(os.path.join(P['q_dir'], f)) == P['q'][f] for f in names), names
        assert ns['_FE102'] == [P['own_d']] and sha256(P['own_d']) == P['own_d_sha'], ns['_FE102']
        assert ns['_FRAG102S'] == P['frag'] and ns['_fn102s'].RES == P['frag'], (ns['_FRAG102S'], ns['_fn102s'].RES)
        assert sha256(os.path.join(P['frag'], 'stageB.txt')) == P['frag_stageB_sha'], P['frag']
        return {k: v for k, v in P.items() if k != 'stem'}
    return hj_check


def main():
    argv = sys.argv[1:]
    assert '--parts' in argv, '--parts up1|old|nb'
    i = argv.index('--parts'); name = argv[i + 1]; del argv[i:i + 2]
    assert name in ('up1', 'old', 'nb'), name
    H.OUT = os.path.join(PR, 'p134/hfeat')
    if '--tag' in argv:
        j = argv.index('--tag'); argv[j + 1] = name + '_' + argv[j + 1]
    else:
        argv += ['--tag', name]
    if name != 'nb':
        P = parts_of(name)
        H.hj_parts, H.hj_check = make_hj_parts(P), make_hj_check(P)
        H.PARTS_IN_LANE = True
    else:
        H.PARTS_IN_LANE = False
        def _no_parts(cells):
            raise AssertionError('--parts nb は H・J の set に使わない (p128 の H・J は old の部品)')
        H.hj_parts = _no_parts
    sys.argv = [sys.argv[0]] + argv
    H.main()


if __name__ == '__main__':
    main()
