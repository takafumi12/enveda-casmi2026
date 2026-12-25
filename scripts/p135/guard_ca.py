"""PROP-135 段 1 の守り (.venv、CPU): scripts/p133/judge_arms.stage_guard の写しを腕の一覧を引数にして動かす。

写しは inspect で stage_guard の source を取り、次の 7 か所だけを文字列で置換して exec する (差は guard_diff.txt に残す):
  (1) 関数名 stage_guard → stage_guard_p135  (2) 腕の一覧 (関数の中に固定) → 引数の ARMS_P135
  (3) res の prop・stage の文字列  (4) 守りの前後の対に C_a・D_r3 を足し、守りなしの腕 − A′ の対 (I2 用) を足す  (5)(6) 分子ごとの RR (EV1・守り 3 つ) を guard_per.pkl に残す
出力先は env P133J_EV (= experiments/evidence/p135-s1) の guard.json。OUT は env P133F_OUT (= data/processed/p135/fit)。

usage: CASMI_MAX_WORKERS=16 P133F_OUT=data/processed/p135/fit P133F_EV=experiments/evidence/p135-s1 P133J_EV=experiments/evidence/p135-s1 \
       scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p135/guard_ca.py A_prime,D_r3,C_a
"""
import difflib, inspect, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for k in ('P133F_OUT', 'P133F_EV', 'P133J_EV'):
    assert os.environ.get(k), f'{k} が無い (133 の既定の出力先へ書かない)'
    assert 'p133' not in os.path.realpath(os.environ[k]), (k, os.environ[k], '133 の dir を指している')
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import judge_arms as JA  # noqa: E402

REPL = [
    ("def stage_guard():", "def stage_guard_p135():"),
    ("arms = [a for a in ('A_prime', 'X', 'C', 'D', 'D_T', 'C_minus', 'D_minus', 'C_c1', 'D_T_minus_c1', 'D_r3')",
     "arms = [a for a in ARMS_P135"),
    ("res = dict(prop='PROP-133', stage='段 2 守り (腕ごとに θ を選び直す)'",
     "res = dict(prop='PROP-135', stage='段 1 守り (judge_arms.stage_guard の写し、腕の一覧を引数に)'"),
    ("res['pairs'].update({f'{a}+g-{a}': pair(E, PP, f'{a}+g', a) for a in ('X', 'A_prime') if a in PER0})",
     "res['pairs'].update({f'{a}+g-{a}': pair(E, PP, f'{a}+g', a) for a in ('X', 'A_prime', 'C_a', 'D_r3') if a in PER0})\n"
     "    res['pairs'].update({f'{a}-A_prime': pair(E, PP, a, 'A_prime') for a in PER0 if a != 'A_prime'})"),
    ("    PERg, PER0 = {}, {}", "    PERg, PER0, PG3 = {}, {}, {}"),
    ("        g0 = mat(gkeys, 0); g1 = mat(gkeys, 1)", "        g0 = mat(gkeys, 0); g1 = mat(gkeys, 1); PG3[a] = (g0, g1)"),
    ("    log('guard.json を書いた')",
     "    log('guard.json を書いた')\n"
     "    pickle.dump(dict(PERg=PERg, PER0=PER0, mol=ke, PG3=PG3, gkeys=gkeys, gl=list(G.lane)), open(os.path.join(OUT, 'guard_per.pkl'), 'wb'))   # p135: 源・前駆体の層の記録用"),
]


def main(arms):
    src = inspect.getsource(JA.stage_guard)
    new = src
    for a, b in REPL:
        assert new.count(a) == 1, ('置換の元が 1 か所でない', a)
        new = new.replace(a, b)
    ev = os.environ['P133J_EV']
    os.makedirs(ev, exist_ok=True)
    with open(os.path.join(ev, 'guard_diff.txt'), 'w') as f:
        f.write(f'# judge_arms.stage_guard ({inspect.getsourcefile(JA.stage_guard)}) との差。腕の一覧 = {arms}\n')
        f.writelines(difflib.unified_diff(src.splitlines(True), new.splitlines(True), 'stage_guard', 'stage_guard_p135'))
    JA.ARMS_P135 = tuple(arms)
    exec(compile(new, 'stage_guard_p135', 'exec'), JA.__dict__)
    assert JA.OUT == os.environ['P133F_OUT'] and JA.EV == os.environ['P133F_EV']
    JA.stage_guard_p135()


if __name__ == '__main__':
    main(sys.argv[1].split(','))
