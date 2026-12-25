"""PROP-096 段 2: 攻めの本線 casmi26-p097-src v2 (LB 0.463) の PubChem 経路の枠の z を AB → AB + Q にした提出 NB を作る (push はしない)。

変えるもの (他のセルは無改変で sha256 を記録。規則は ledger `p096-prereg0`・`submission-p096-rule`):
  ① cell 8 (code 4、PubChem-only channel): Q の 4 net (seed 7・17 × single/merged、private Dataset casmi26-p096-q) の sha256 を assert し、
     `pubfp` のコード (src/casmi/channels/pubfp.py、sha256 を assert) を /kaggle/working/pubfp_q.py に書き、pc_runner の文字列を実行時に置き換える:
       z = 0.5·z_AB + 0.5·c·z_Q (c = 0.975471)、z_Q = 0.5·(Q_s7 + Q_s17)、Q_s = pubfp.pair_logits の分子の spectrum 平均
       (spectrum は分子ごとの先頭 16 行、256 分子ずつの batch = scripts/p096_qlogits.py・p096_rmeter.py と同じ式と順)。
       Q の z が空 (全ゼロ・非有限) の分子は AB だけに落として数える → 健全性で 1% を超えたら止める。
       /kaggle/working/p096_q_meta.json (数え) と p096_qz.npz (Q の z、T4 と手元の比較用) を書く
  ② 昇格の閾値: cell 3 (code 1) の REL_TH 600 → τ′_600 609.5675、cell 23-25 (code 14-16) の rel 150 → τ′_150 146.4936
     (scripts/p096_replay.py の q_cells と同じ置き換え)
  ③ cell 33 ([p097] 健全性) の後に [p096] の健全性セル: Q の meta・空の分子の割合・c・τ′ が実際に走った値かを記録してから assert
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_make_nb.py --out data/processed/kaggle_push/casmi26-p096-src --slug casmi26-p096-src
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.path.realpath(os.path.join(ROOT, 'data'))
sys.path.insert(0, HERE)
from p026_make_nb import code_cell  # noqa: E402

BASE = os.path.join(MAIN, 'processed/kaggle_push/casmi26-p097-src')
PUBFP = os.path.join(ROOT, 'src/casmi/channels/pubfp.py')
Q_DS = 'kanekotakafumi/casmi26-p096-q'
C = 0.975471
TAU150, TAU600 = 146.4936, 609.5675
Q_SHA = {'fp_single_all_q_s7_last.pt': '651a3b17a37da93a93f5ee3c6cf7d68d7cb8f96598401dbbeb84a56920aaa2d0',
         'fp_merged_all_q_s7_last.pt': 'e206c458eb981586624121df63b4d41e7de25abce0ff764b657627716af41642',
         'fp_single_all_q_s17_last.pt': 'd6c9cfa02f78707dcf376239b74a87c6d251836df4fccb38976203a019d84774',
         'fp_merged_all_q_s17_last.pt': '0eb332577bd92cb7f95e5f691a7fcf0efb35a6280c2dc16209b61b4da4376c69'}
TAG = '# [PROP-096 追加]'

# pc_runner の文字列の置き換え (実行時に cell 8 の中で。元の RUNNER の文字列はそのまま残す)
R_LOAD_OLD = "    bank = fpnet.ModelBank(models, device=dev)\n"
R_LOAD_NEW = (R_LOAD_OLD +
              "    import pubfp_q as _pq   # [PROP-096] Q (自前 FPNet、Ahmed の 10,226 bit、J・H 抜き) の 4 net\n"
              "    _QD, _QC = os.environ['P096_Q_DIR'], float(os.environ['P096_C'])\n"
              "    _qnets = [_pq.load_pair(os.path.join(_QD, f'fp_single_all_q_s{_s}_last.pt'), os.path.join(_QD, f'fp_merged_all_q_s{_s}_last.pt'),\n"
              "                            device=dev, nbits=10226) for _s in (7, 17)]\n")
R_GRP_OLD = "    if MAXM:\n        groups = groups[:MAXM]\n"
R_GRP_NEW = (R_GRP_OLD +
             "    # [PROP-096] Q の z を先に (p096_qlogits と同じ: 分子ごとの先頭 16 行、256 分子ずつ、seed ごとに spectrum 平均 → 2 seed の平均)\n"
             "    _TQ = time.time(); _QZ, _QEMPTY, _QMIX, _QST = {}, [], 0, []\n"
             "    _qg = [(str(_m), _sub.iloc[:16].reset_index(drop=True)) for _m, _sub in groups]\n"
             "    for _s0 in range(0, len(_qg), 256):\n"
             "        _g = [_x[1] for _x in _qg[_s0:_s0 + 256]]\n"
             "        _off = np.cumsum([0] + [len(_x) for _x in _g])\n"
             "        _zs = []\n"
             "        for _nets in _qnets:\n"
             "            _o, _st = _pq.pair_logits(_g, _nets, device=dev, nbits=10226)\n"
             "            _QST.append(_st)\n"
             "            _zz = np.zeros((len(_g), 10226), np.float32)\n"
             "            for _i in range(len(_g)):\n"
             "                _zz[_i] = _o[_off[_i]:_off[_i + 1]].mean(0)\n"
             "            _zs.append(_zz)\n"
             "        for _i in range(len(_g)):\n"
             "            _QZ[_qg[_s0 + _i][0]] = (0.5 * (_zs[0][_i] + _zs[1][_i])).astype(np.float32)\n"
             "    _TQ = time.time() - _TQ\n"
             "    print(f'[p096] Q logits {len(_QZ)} molecules {_TQ:.0f}s', flush=True)\n")
R_MIX_OLD = "        if z is None:\n            continue\n"
R_MIX_NEW = (R_MIX_OLD +
             "        _q = _QZ.get(str(mid))   # [PROP-096] z = 0.5·z_AB + 0.5·c·z_Q。Q が空なら AB だけ (数えて健全性で止める)\n"
             "        if _q is None or not (np.isfinite(_q).all() and np.abs(_q).sum() > 0):\n"
             "            _QEMPTY.append(str(mid))\n"
             "        else:\n"
             "            z = (0.5 * z + 0.5 * _QC * _q).astype(np.float32); _QMIX += 1\n")
R_OUT_OLD = "    json.dump(res, open(OUT, 'w'))\n"
R_OUT_NEW = (R_OUT_OLD +
             "    json.dump(dict(n_groups=len(groups), n_tasks=len(tasks), n_q=len(_QZ), n_mix=_QMIX, q_empty=_QEMPTY, c=_QC, nbits=10226,\n"
             "                   secs_q=round(_TQ, 1), q_stats=_QST, dev=dev),\n"
             "              open(os.path.join(os.path.dirname(OUT), 'p096_q_meta.json'), 'w'))\n"
             "    np.savez_compressed(os.path.join(os.path.dirname(OUT), 'p096_qz.npz'), molecule_id=np.asarray(list(_QZ)),\n"
             "                        z=np.stack(list(_QZ.values())) if _QZ else np.zeros((0, 10226), np.float32))\n")
C8_ANCHOR = "open('/kaggle/working/pc_runner.py', 'w').write(RUNNER)\n"


def c8_pre(pubfp_src):
    reps = [(R_LOAD_OLD, R_LOAD_NEW), (R_GRP_OLD, R_GRP_NEW), (R_MIX_OLD, R_MIX_NEW), (R_OUT_OLD, R_OUT_NEW)]
    s = (f"{TAG} PubChem 経路の枠の z = 0.5·z_AB + 0.5·c·z_Q (Q = 自前 FPNet、Ahmed の 10,226 bit、J・H 抜き、seed 7・17 × single/merged)。\n"
         "# c はラベルを見ずに固定した尺度の揃え (ledger p096-prereg0)。Q の重みは private Dataset casmi26-p096-q (sha256 を assert)\n"
         f"P096_C = {C!r}\n"
         f"P096_Q_SHA = {Q_SHA!r}\n"
         "P096_Q_DIR = os.path.dirname(find('fp_single_all_q_s7_last.pt'))\n"
         "_qbad96 = [f for f, h in P096_Q_SHA.items() if not os.path.exists(os.path.join(P096_Q_DIR, f)) or sha256(os.path.join(P096_Q_DIR, f)) != h]\n"
         "assert not _qbad96, f'Q の重みが無いか sha256 が違う: {_qbad96}'\n"
         f"P096_PUBFP = {pubfp_src!r}\n"
         f"assert hashlib.sha256(P096_PUBFP.encode()).hexdigest() == {hashlib.sha256(pubfp_src.encode()).hexdigest()!r}\n"
         "open('/kaggle/working/pubfp_q.py', 'w').write(P096_PUBFP)\n"
         "os.environ['P096_Q_DIR'], os.environ['P096_C'] = P096_Q_DIR, repr(P096_C)\n"
         f"for _o96, _n96 in {reps!r}:\n"
         "    assert RUNNER.count(_o96) == 1, _o96\n"
         "    RUNNER = RUNNER.replace(_o96, _n96)\n"
         "print('[p096] Q', P096_Q_DIR, 'c', P096_C, '| runner patched', 'P096_Q_DIR' in RUNNER, flush=True)\n")
    return s


HEALTH = (f"{TAG} Q の健全性 — 記録してから assert (落ちるときは submission.csv を消す)。0 は配線切れと区別できないので数で見る\n"
          "_bad96 = []\n"
          "_qf96 = '/kaggle/working/p096_q_meta.json'\n"
          "_qm96 = json.load(open(_qf96)) if os.path.exists(_qf96) else None\n"
          f"P96 = dict(mode='hidden' if IS_RERUN else 'commit', c=P096_C, rel_th=REL_TH, rel70_new=globals().get('_REL70_NEW'), n_pc=len(PC),\n"
          "           pc_with_list=sum(1 for v in PC.values() if v.get('pc')))\n"
          "if _qm96 is None:\n"
          "    _bad96.append('Q の meta (p096_q_meta.json) が無い = pc_runner が Q を通っていない')\n"
          "else:\n"
          "    P96.update({k: _qm96[k] for k in ('n_groups', 'n_tasks', 'n_q', 'n_mix', 'c', 'nbits', 'secs_q', 'dev')}, n_q_empty=len(_qm96['q_empty']),\n"
          "               q_empty=_qm96['q_empty'][:20])\n"
          "    if len(_qm96['q_empty']) > 0.01 * max(_qm96['n_tasks'], 1):\n"
          "        _bad96.append(f\"Q の z が空の分子 {len(_qm96['q_empty'])} が 1% を超える (n_tasks {_qm96['n_tasks']})\")\n"
          "    if _qm96['n_mix'] + len(_qm96['q_empty']) != _qm96['n_tasks'] or _qm96['n_mix'] == 0:\n"
          "        _bad96.append(f\"混ぜた分子の会計が合わない (mix {_qm96['n_mix']} + 空 {len(_qm96['q_empty'])} vs {_qm96['n_tasks']})\")\n"
          f"    if abs(float(_qm96['c']) - {C!r}) > 1e-9 or int(_qm96['nbits']) != 10226:\n"
          "        _bad96.append(f\"c・nbits が固定値と違う ({_qm96['c']}, {_qm96['nbits']})\")\n"
          f"if REL_TH != {TAU600!r} or P96['rel70_new'] != {TAU150!r}:\n"
          f"    _bad96.append(f\"τ′ が走っていない (REL_TH {{REL_TH}}, cell 25 の閾値 {{P96['rel70_new']}})\")\n"
          "json.dump(P96, open('p096_health.json', 'w'), indent=1, default=str)\n"
          "print('[p096] HEALTH', json.dumps(P96, default=str), flush=True)\n"
          "print('[p096] HEALTH_FAIL' if _bad96 else '[p096] HEALTH_OK', _bad96, flush=True)\n"
          "if _bad96 and os.path.exists('submission.csv'):\n"
          "    os.remove('submission.csv')\n"
          "assert not _bad96, _bad96\n")


def src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def build_cells(srcs, kinds):
    def one(head):
        i = [k for k, s in enumerate(srcs) if kinds[k] == 'code' and s.startswith(head)]
        assert len(i) == 1, (head, i)
        return i[0]
    i3, i8 = one('# CASMI26 v4n'), one('V17_PATCH = ')
    i23, i24, i25 = one('# [PROP-033 置換 A+p4'), one('# [PROP-033 追加] arm A+p4'), one('# [PROP-070 追加] 昇格の条件 rel > 150 の健全性')
    i97 = one('# [PROP-097 追加] N1 challenger の健全性')
    pubfp_src = open(PUBFP).read()
    new = {}
    s3 = srcs[i3]
    assert s3.count('LIB_TAU, REL_TH = 0.9, 600.0\n') == 1
    new[i3] = s3.replace('LIB_TAU, REL_TH = 0.9, 600.0\n',
                         f'LIB_TAU, REL_TH = 0.9, {TAU600!r}   # [PROP-096 置換] REL_TH 600 → τ′_600 (AB + Q の z の分布で p095-prereg の規則)\n')
    s8 = srcs[i8]
    assert s8.count(C8_ANCHOR) == 1
    new[i8] = s8.replace(C8_ANCHOR, c8_pre(pubfp_src) + C8_ANCHOR)
    # 昇格の閾値 150 → τ′_150 (scripts/p096_replay.py の q_cells と同じ 3 種の置き換え)
    for i, n_exp in ((i23, 1), (i24, 3), (i25, 1)):
        s = srcs[i]
        k = s.count('(rel > 150.0)') + s.count('_rel > 150.0') + s.count('_REL70_NEW, _REL70_OLD = 150.0')
        assert k == n_exp, (i, k, n_exp)
        s = s.replace('(rel > 150.0)', f'(rel > {TAU150})').replace('_rel > 150.0', f'_rel > {TAU150}') \
             .replace('_REL70_NEW, _REL70_OLD = 150.0', f'_REL70_NEW, _REL70_OLD = {TAU150}')
        new[i] = s + f'\n# [PROP-096 置換] 昇格の閾値 rel > 150.0 → τ′_150 {TAU150} (AB + Q の z の分布で p095-prereg の規則、ledger submission-p096-rule)\n'
    for i, s in list(new.items()) + [(-1, HEALTH)]:
        compile(s, f'cell{i}', 'exec')
    out = []
    for i in range(len(srcs)):
        out.append((new.get(i, srcs[i]), kinds[i], i))
        if i == i97:
            out.append((HEALTH, 'code', None))
    info = dict(changed={f'cell{i}': sha(s) for i, s in new.items()}, added=dict(health96=sha(HEALTH)), pubfp_sha256=sha(pubfp_src),
                q_sha256=Q_SHA, c=C, tau150=TAU150, tau600=TAU600, pos=dict(c3=i3, c8=i8, c23=i23, c24=i24, c25=i25, health_after=i97))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--slug', required=True)
    a = ap.parse_args()
    assert os.path.realpath(a.out) != os.path.realpath(BASE), '土台の dir に書かない'
    nb = json.load(open(os.path.join(BASE, 'casmi26-p097.ipynb')))
    md = json.load(open(os.path.join(BASE, 'kernel-metadata.json')))
    cells = nb['cells']
    srcs = [src(c) for c in cells]
    assert len(cells) == 43, len(cells)
    out, info = build_cells(srcs, [c['cell_type'] for c in cells])
    new_cells = [cells[i] if (i is not None and s == srcs[i]) else code_cell(s) for s, k, i in out]
    unchanged = [1 for s, k, i in out if i is not None and s == srcs[i]]
    assert len(unchanged) == 43 - 5 and len(new_cells) == 44, (len(unchanged), len(new_cells))
    nb['cells'] = new_cells
    os.makedirs(a.out, exist_ok=True)
    name = 'casmi26-p096.ipynb'
    json.dump(nb, open(os.path.join(a.out, name), 'w'), indent=1, ensure_ascii=False)
    ds = list(md['dataset_sources'])
    assert Q_DS not in ds
    md.update(id=f'kanekotakafumi/{a.slug}', title=a.slug, code_file=name, enable_gpu=False, dataset_sources=ds + [Q_DS])   # src 方式: CPU のみで置く
    json.dump(md, open(os.path.join(a.out, 'kernel-metadata.json'), 'w'), indent=1)
    info.update(arm='本線 p097 v2 + PubChem 経路の枠 AB + Q・τ′', slug=a.slug, base='casmi26-p097-src v2',
                base_nb_sha256=hashlib.sha256(open(os.path.join(BASE, 'casmi26-p097.ipynb'), 'rb').read()).hexdigest(),
                base_cells_sha={str(i): sha(s) for i, s in enumerate(srcs)}, n_cells_out=len(new_cells),
                dataset_sources=md['dataset_sources'], docker_image=md.get('docker_image'))
    json.dump(info, open(os.path.join(a.out, 'nb_build.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != 'base_cells_sha'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
