"""PROP-131 段 1 の I1 を司令の条件 (11-05) で読む: pass_v2 に加えて、答えの file の strict (byte の hash) が全 lane で 1 つも違わないこと。

答えの file = submission*.csv・eng_lists*.json・pc_lists*.json・p125/ の本体 (gl_add・ice_add の *.meta.json 以外)・p128/・p085_inj.pkl・p086_*.json・p096_qz.npz
strict で違う答えでない file は名指しで「何が違うか」と旧 − 旧 (p128 の visible_d vs visible_g・p125/p127 の同じ lane の smoke) でも違うかを残す。
  base_keys.pkl (hidden の jnp_c1・e180_400 で増えた 7 つ目): 読み込んだ値 (dict の順・list の順も) が同じか、旧どうしの byte、
  pickle の memo 参照 (BINGET) の数と重複した key 文字列の数 (M1 の memo が同じ str の object を返すと pickle が参照で書く)
出力: experiments/evidence/p131-smoke/i1.json に cond_commander を足す (p131_i1.py の後に回す)
usage: scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p131_i1_cond.py
"""
import collections, fnmatch, hashlib, json, pickle, pickletools
from pathlib import Path

WT = Path(__file__).resolve().parent.parent
P = (WT / 'data').resolve() / 'processed'
EV = WT / 'experiments/evidence/p131-smoke'
ANS = ['submission*.csv', 'eng_lists*.json', 'pc_lists*.json', 'p125/*', 'p128/*', 'p085_inj.pkl', 'p086_*.json', 'p096_qz.npz']
NOT_ANS_P125 = ['p125/gl_add/*.meta.json', 'p125/ice_add/*.meta.json']
OLDOLD_SRC = {'visible_d': ['p128/smoke/visible_g', 'p127/smoke/visible', 'p125/smoke/visible'],
              'visible_g': ['p128/smoke/visible_d', 'p127/smoke/visible', 'p125/smoke/visible']}


def is_ans(f):
    if any(fnmatch.fnmatch(f, p) for p in NOT_ANS_P125):
        return False
    return any(fnmatch.fnmatch(f, p) for p in ANS)


def pk_info(p):
    b = open(p, 'rb').read()
    c = collections.Counter(op.name for op, _, _ in pickletools.genops(b))
    o = pickle.loads(b)
    keys = [x for v in o.values() for x in v]
    return b, o, dict(sha=hashlib.sha256(b).hexdigest()[:12], bytes=len(b), memo_get=c.get('BINGET', 0) + c.get('LONG_BINGET', 0),
                      n_keys=len(keys), n_dup_key_str=len(keys) - len(set(keys)), n_none=sum(x is None for x in keys))


def main():
    d = json.load(open(EV / 'i1.json'))
    res = {}
    for L, v in d['lanes'].items():
        wo = P / 'p128/smoke' / L / 'kroot/kaggle/working'
        # 答えの file の数 (両方にあるもの) と strict で違う答えの file
        diff = v['diff']
        ans_diff = [x['f'] for x in diff if is_ans(x['f'])]
        n_ans = sum(1 for f in (str(p.relative_to(wo)) for p in wo.rglob('*') if p.is_file()) if is_ans(f)
                    and any(fnmatch.fnmatch(f, pat) for pat in ['eng_lists*.json', 'pc_lists*.json', 'p125/**', 'p128/**', 'submission*.csv',
                                                                 'p085_inj.pkl', 'p086_*.json', 'p096_qz.npz']))
        r = dict(n_answer_files=n_ans, answer_strict_diff=ans_diff, answer_strict_all_same=len(ans_diff) == 0,
                 non_answer_strict_diff=[x['f'] for x in diff if not is_ans(x['f'])], pass_v2=v['pass_v2'])
        if any(x['f'] == 'p121/base_keys.pkl' for x in diff):
            bo, oo, io = pk_info(wo / 'p121/base_keys.pkl')
            bn, on, inn = pk_info(P / 'p131/smoke' / L / 'kroot/kaggle/working/p121/base_keys.pkl')
            same_vals = list(oo) == list(on) and all(oo[m] == on[m] for m in oo)
            oldold = {}
            for src in ('p127', 'p125'):
                q = P / src / 'smoke' / L / 'kroot/kaggle/working/p121/base_keys.pkl'
                if q.exists():
                    oldold[src] = hashlib.sha256(q.read_bytes()).hexdigest()[:12] == io['sha']
            assert same_vals, ('base_keys.pkl の値が違う = 配線の誤り', L)
            r['base_keys_pkl'] = dict(
                old=io, new=inn, values_same_incl_dict_and_list_order=same_vals, oldold_bytes_same_as_p128=oldold,
                why=('値 (分子の順・key の list の順も) は全部同じ。byte の差は pickle の memo 参照だけ: 新は重複した key 文字列が全部 1 つの object '
                     '(memo_get = n_dup_key_str、M1 の memo が同じ SMILES に同じ str の object を返す)、旧は一部が別の object。'
                     '旧どうし (p125・p127・p128) は byte も同じ = この差は M1 が作る。答えの経路は pickle.load した値だけを使う (A の子の base_keys)'))
        res[L] = r
    d['cond_commander'] = dict(
        rule='司令の判断 (11-05): pass_v2 に加えて答えの file の strict のバイト一致が全 lane で 1 つも違わない (1 つでも違えば v2 に関わらず不通過)',
        answer_patterns=ANS, answer_excluded=NOT_ANS_P125, lanes=res,
        pass_=all(r['answer_strict_all_same'] and r['pass_v2'] for r in res.values()),
        named_6th_visible=('p121/lists_c12.pkl: 旧どうし (p128 visible_d vs g) は byte が同じ、新 − 旧は読み込むと PC の dict の分子の順が 2 か所入れ替わるだけで'
                           '値は全部同じ (並列の完了順、rules_amend2)'))
    json.dump(d, open(EV / 'i1.json', 'w'), indent=1, ensure_ascii=False)
    for L, r in res.items():
        print(L, 'n_ans', r['n_answer_files'], 'ans_diff', r['answer_strict_diff'], 'non_ans', r['non_answer_strict_diff'], r.get('base_keys_pkl', {}).get('oldold_bytes_same_as_p128'))
    print('cond pass', d['cond_commander']['pass_'])


if __name__ == '__main__':
    main()
