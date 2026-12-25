"""PROP-136 段 0 の検査 3 (α_d(P)) と段 2 の土台の腕 (α_d(R_s)) の NB が読む engine 1 の Dataset 2 本の upload する木を作る。

  casmi26-p136-p  : P = Ahmed の重み 5 本 (fpnet_full1・fe_A・fe_B・fe_D・ranker_v4b) と学習で決まる表 3 つ (fragnet の stageA.npz・stageB.txt、
                    derivation の prior_tables.pkl) + derivation の parity_fixture.pkl (self_test 用)。**元の Dataset (data/external/pub420/ds) から取る**
                    (casmi26-p103-assets の同名の表は PROP-102・103 の自前の物、`p136-p-assets`)。測りだけの版 (prize_eligible=false、司令 11-11)
  casmi26-p136-rs : R_s = 自前の学び直し (PROP-136 段 1) の bank fpnet_s_full・view s_a・s_b・D d_s・ranker_s と tab_s の表 3 つ

ファイル名は役の接頭辞つき (P_*・Rs_*) にする: α_d の cell 3 の「第三者の重みが名前で 0 本」の assert (PROP-104 c1027-C) を変えずに通すため。
候補 DB の行に揃った表 (fragnet の rec_*・frag2・analog_struct の pool_*) は入れない (NB が casmi26-p103-own・-assets の pool_v1 の物を使う)。
ファイルは hardlink (同じ filesystem)。MANIFEST.json = {role: 相対 path}・{相対 path: sha256}・出どころ。sha256 は evidence に凍結する。
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p136/e1_datasets.py
"""
import hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
EXT = os.path.join(MAIN, 'external/pub420/ds')
V4B = os.path.join(EXT, 'casmi26-v4b-models')
P136 = os.path.join(MAIN, 'processed/p136')
KA = os.path.join(MAIN, 'processed/kaggle_assets')
EV = os.path.join(ROOT, 'experiments/evidence/p136-s0')

ARMS = {
    'p': dict(slug='casmi26-p136-p', title='casmi26-p136-p', files={
        'bank': ('P_fpnet_full1.pt', os.path.join(EXT, 'casmi26-fpnet-full1/fpnet_full1.pt')),
        'view_a': ('P_fe_A.pt', os.path.join(V4B, 'fe_A.pt')),
        'view_b': ('P_fe_B.pt', os.path.join(V4B, 'fe_B.pt')),
        'view_d': ('P_fe_D.pt', os.path.join(V4B, 'fe_D.pt')),
        'ranker': ('P_ranker_v4b.pkl', os.path.join(V4B, 'ranker_v4b.pkl')),
        'fragnet_stageA': ('fragnet/stageA.npz', os.path.join(V4B, 'code/fe_v4/res/fragnet/stageA.npz')),
        'fragnet_stageB': ('fragnet/stageB.txt', os.path.join(V4B, 'code/fe_v4/res/fragnet/stageB.txt')),
        'deriv_tables': ('derivation/prior_tables.pkl', os.path.join(V4B, 'code/fe_v4/res/derivation/prior_tables.pkl')),
        'deriv_parity': ('derivation/parity_fixture.pkl', os.path.join(V4B, 'code/fe_v4/res/derivation/parity_fixture.pkl')),
        'notice': ('LICENSE-NOTICE.txt', os.path.join(V4B, 'LICENSE-NOTICE.txt')),
    }, note='Ahmed Berat Ozer の casmi26-v4b-models・casmi26-fpnet-full1 (Kaggle 表記 other、host 745841 で train 学習の再配布の重みは可) の写し。'
            'PROP-136 段 0 の測りの LB 1 本だけに使う (最終の候補にしない、prize_eligible=false)'),
    'rs': dict(slug='casmi26-p136-rs', title='casmi26-p136-rs', files={
        'bank': ('Rs_fpnet_full.pt', os.path.join(P136, 'fpnet/fpnet_s_full.pt')),
        'view_a': ('Rs_fe_A.pt', os.path.join(P136, 'fpnet/fpnet_s_a.pt')),
        'view_b': ('Rs_fe_B.pt', os.path.join(P136, 'fpnet/fpnet_s_b.pt')),
        'view_d': ('Rs_fe_D.pt', os.path.join(P136, 'dreams/dreams_d_s.pt')),
        'ranker': ('Rs_ranker.pkl', os.path.join(P136, 'ranker/ranker_s.pkl')),
        'fragnet_stageA': ('fragnet/stageA.npz', os.path.join(P136, 'tab_s/work/analysis/fe_v4/res/fragnet/stageA.npz')),
        'fragnet_stageB': ('fragnet/stageB.txt', os.path.join(P136, 'tab_s/work/analysis/fe_v4/res/fragnet/stageB.txt')),
        'deriv_tables': ('derivation/prior_tables.pkl', os.path.join(P136, 'tab_s/work/analysis/fe_v4/res/derivation/prior_tables.pkl')),
    }, note='PROP-136 段 1 で Ahmed の公開の学習コード (MIT、ahmedberatozer/casmi26-training-code) を写して train・pool_v1・DreaMS の公開の重みから学び直した engine 1 (R_s)'),
}
WEIGHT_ROLES = ('bank', 'view_a', 'view_b', 'view_d', 'ranker')
TABLE_ROLES = ('fragnet_stageA', 'fragnet_stageB', 'deriv_tables')


def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def build(name):
    a = ARMS[name]
    top = os.path.join(KA, a['slug'])
    tree = os.path.join(top, a['slug'])
    if os.path.exists(top):
        shutil.rmtree(top)
    os.makedirs(tree)
    man = dict(dataset=a['slug'], arm={'p': 'P', 'rs': 'Rs'}[name], note=a['note'], role={}, sha256={}, size={}, source={})
    for role, (rel, src) in a['files'].items():
        assert os.path.isfile(src), (role, src)
        dst = os.path.join(tree, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.link(src, dst)
        man['role'][role] = rel
        man['sha256'][rel] = fsha(dst)
        man['size'][rel] = os.path.getsize(dst)
        man['source'][rel] = os.path.relpath(os.path.realpath(src), MAIN)
    for r in WEIGHT_ROLES + TABLE_ROLES:
        assert r in man['role'], (name, r)
    json.dump(man, open(os.path.join(tree, 'MANIFEST.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(dict(title=a['title'], id=f'kanekotakafumi/{a["slug"]}', licenses=[dict(name='other')], isPrivate=True),
              open(os.path.join(top, 'dataset-metadata.json'), 'w'), indent=1)
    msha = fsha(os.path.join(tree, 'MANIFEST.json'))
    return dict(tree=tree, manifest_sha=msha, sha256=man['sha256'], role=man['role'], size_gb=round(sum(man['size'].values()) / 1e9, 3))


def main():
    os.makedirs(EV, exist_ok=True)
    out = {n: build(n) for n in ARMS}
    # P の表 3 つは casmi26-p103-assets (自前) と違い、元の Dataset と同じ (`p136-p-assets`)。R_s の表は P と違う (学び直し)
    for r in TABLE_ROLES:
        rel = ARMS['p']['files'][r][0]
        assert out['p']['sha256'][rel] != out['rs']['sha256'][rel], ('P と R_s の表が同じ', r)
    for r in WEIGHT_ROLES:
        assert out['p']['sha256'][ARMS['p']['files'][r][0]] != out['rs']['sha256'][ARMS['rs']['files'][r][0]], ('P と R_s の重みが同じ', r)
    json.dump(out, open(os.path.join(EV, 'e1_datasets.json'), 'w'), indent=1)
    for n, o in out.items():
        print(n, o['tree'], 'MANIFEST', o['manifest_sha'][:16], o['size_gb'], 'GB')
        for rel, h in o['sha256'].items():
            print('  ', rel, h[:16])


if __name__ == '__main__':
    main()
