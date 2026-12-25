"""PROP-134 段 2 K4 (a): 包み scripts/p134/hfeat.py の出力を p128 の保存済みの特徴と比べる (.venv、CPU、秒)。

規則 (値の前に固定、§3.1 K4 (a)):
  h_old    : --parts old の H 33 問い (p128 hfeat/h_hjswap の qid) が p128/hfeat/h の rec と、qid・key の並び・ok が同じで M の 211 列が全部一致
             (NaN は NaN どうしで一致、float32 の値はビット一致)。parts の own_d_sha = d958e250
  mb32_nb  : --parts nb の lane:mb32 が p128/hfeat/lane_mb32 (NB の loop と 211 列一致を確かめた p128 の H1) と 211 列全部一致
  mb32_old : --parts old の lane:mb32 (lane に部品を当てる経路の検査) は、p128_h の H・J の差し替えで変わった Q・D 由来の列だけが変わり
             (p128-k の h1_mb32_hjswap の 65 列の型)、他の列は一致。変わった列の一覧を記録 (線は「Q・D・fragnet 由来でない列が 0 本変わる」)
  h_up1    : --parts up1 の H 33 問いが失敗 0・analog_leak 0 で回り、key の並びが p128 と同じ。変わった列の数を記録 (記述)
出力: experiments/evidence/p134-feat/k4a.json
usage: scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/k4a.py
"""
import glob, json, os, pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PR = os.path.join(os.path.realpath(os.path.join(ROOT, 'data')), 'processed')
EV = os.path.join(ROOT, 'experiments/evidence/p134-feat')
QD_COLS_HINT = ('fz', 'fp_', 'model_views', 'agree_', '_vs_lead', 'lib_x_fz', 'fragnet', 'frag')


def load(d):
    fs = sorted(glob.glob(os.path.join(PR, d, 'c*of*.pkl')))
    assert fs, d
    rec, meta = {}, []
    for f in fs:
        x = pickle.load(open(f, 'rb'))
        rec.update(x['rec']); meta.append(x['meta'])
    cols = meta[0]['cols']
    assert all(m['cols'] == cols for m in meta)
    return rec, cols, meta


def eq(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))


def cmp(new, ref, qids=None):
    rn, cn, mn = load(new); rr, cr, _ = load(ref)
    assert cn == cr, '列の並びが違う'
    qs = sorted(qids if qids is not None else rn)
    miss = [q for q in qs if q not in rn or q not in rr]
    assert not miss, ('問いが無い', miss[:5])
    diff = np.zeros(len(cn), np.int64); nrow = 0; keyok = okok = 0
    for q in qs:
        a, b = rn[q], rr[q]
        keyok += int(list(a['key']) == list(b['key'])); okok += int(np.array_equal(np.asarray(a['ok']), np.asarray(b['ok'])))
        if a['M'].shape != b['M'].shape:
            diff += 1; continue
        diff += (~eq(a['M'], b['M'])).sum(0); nrow += a['M'].shape[0]
    ch = [c for c, d in zip(cn, diff) if d]
    return dict(n_q=len(qs), rows=int(nrow), key_same=keyok, ok_same=okok, cols=len(cn), cols_same=int(len(cn) - len(ch)),
                changed=ch, changed_not_qd=[c for c in ch if not any(h in c for h in QD_COLS_HINT)],
                cnt=[m['cnt'] for m in mn], parts=mn[0]['parts'])


def main():
    os.makedirs(EV, exist_ok=True)
    qids = open(os.path.join(PR, 'p134/hfeat/k4a_qids.txt')).read().split()
    out = {}
    out['h_old'] = r = cmp('p134/hfeat/h_old_k4a', 'p128/hfeat/h', qids)
    r['pass'] = r['cols_same'] == r['cols'] and r['key_same'] == r['ok_same'] == r['n_q'] and r['parts']['own_d_sha'].startswith('d958e250')
    out['mb32_nb'] = r = cmp('p134/hfeat/lane_mb32_nb_k4a', 'p128/hfeat/lane_mb32')
    r['pass'] = r['cols_same'] == r['cols'] and r['key_same'] == r['ok_same'] == r['n_q']
    out['mb32_old'] = r = cmp('p134/hfeat/lane_mb32_old_k4a', 'p128/hfeat/lane_mb32')
    r['pass'] = r['key_same'] == r['n_q'] and not r['changed_not_qd'] and len(r['changed']) > 0
    out['h_up1'] = r = cmp('p134/hfeat/h_up1_k4a', 'p128/hfeat/h', qids)
    r['pass'] = all(c['errors'] == 0 and c['analog_leak'] == 0 for c in r['cnt']) and r['key_same'] == r['n_q']
    out['pass'] = all(out[k]['pass'] for k in ('h_old', 'mb32_nb', 'mb32_old', 'h_up1'))
    json.dump(out, open(os.path.join(EV, 'k4a.json'), 'w'), indent=1, ensure_ascii=False)
    for k in ('h_old', 'mb32_nb', 'mb32_old', 'h_up1'):
        print(k, 'pass', out[k]['pass'], 'cols_same', out[k]['cols_same'], '/', out[k]['cols'], 'changed', len(out[k]['changed']),
              'not_qd', out[k]['changed_not_qd'][:10])
    print('K4a pass', out['pass'])


if __name__ == '__main__':
    main()
