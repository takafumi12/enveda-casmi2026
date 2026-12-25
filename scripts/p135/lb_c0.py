"""PROP-135 段 2 の前半 (.venv、CPU): scripts/p133/lb_c0.main の写しを腕 C_a・A_prime・D_r3 で動かす (I4)。

写しは inspect で main の source を取り、prop の文字列・θ の印 (q50 固定 → guard.json の theta_sel)・features.json の source の path だけを置換して exec する
(差は lb_c0_diff.txt)。module の大域 ARMS・EV・OUT は p135 の値に差し替える。読む guard.json は env P133F_EV (= p135-s1) の物。
出力: experiments/evidence/p135-s1/c0/c0.json、data/processed/p135/lb/c0/{<腕>/models, <腕>/features.json, ev1_agg.parquet} (git 外)

usage: CASMI_MAX_WORKERS=16 P133F_OUT=<abs>/data/processed/p135/fit P133F_EV=<abs>/experiments/evidence/p135-s1 \
       scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p135/lb_c0.py
"""
import difflib, inspect, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
for k in ('P133F_OUT', 'P133F_EV'):
    assert os.environ.get(k) and 'p135' in os.environ[k], (k, '135 の dir を指していない')
sys.path.insert(0, os.path.join(ROOT, 'scripts/p133'))
import lb_c0 as LC  # noqa: E402

REPL = [
    ("def main():", "def main_p135():"),
    ("assert Gd['arms'][a]['theta_sel'] == 'q50', (a, Gd['arms'][a]['theta_sel'])",
     "assert Gd['arms'][a]['theta_sel'] not in ('0', 'inf'), (a, Gd['arms'][a]['theta_sel'])"),
    ("res = dict(prop='PROP-133', stage='段 ④ の前半 (LB の腕の重み・θ・特徴の版の確かめ、まとめた C の EV1)'",
     "res = dict(prop='PROP-135', stage='段 2 の前半 (lb_c0 の写し: LB の腕 C_a の重み・θ・特徴の版の確かめ、まとめた C の EV1)'"),
    ("fj = dict(F130, prop='PROP-133', arm=a, n_trees=NT, theta=th, theta_label='q50',",
     "fj = dict(F130, prop='PROP-135', arm=a, n_trees=NT, theta=th, theta_label=Gd['arms'][a]['theta_sel'],"),
    ("source=f'data/processed/p133/fit/arms/{a}/models (scripts/p133/fit_arms.py --stage arm --arm {a})')",
     "source=f'data/processed/p135/fit/arms/{a}/models (scripts/p133/fit_arms.py --stage arm --arm {a}; A_prime and D_r3 are links to PROP-133)')"),
]


def main():
    LC.ARMS = ('C_a', 'A_prime', 'D_r3')
    LC.EV = os.path.join(ROOT, 'experiments/evidence/p135-s1/c0')
    LC.OUT = os.path.join(ROOT, 'data/processed/p135/lb/c0')
    assert LC.JA.EV == os.environ['P133F_EV'] and LC.FA.OUT == os.environ['P133F_OUT']
    src = inspect.getsource(LC.main)
    new = src
    for a, b in REPL:
        assert new.count(a) == 1, ('置換の元が 1 か所でない', a)
        new = new.replace(a, b)
    os.makedirs(LC.EV, exist_ok=True)
    with open(os.path.join(LC.EV, 'lb_c0_diff.txt'), 'w') as f:
        f.write(f'# lb_c0.main ({inspect.getsourcefile(LC.main)}) との差。ARMS={LC.ARMS} EV={LC.EV} OUT={LC.OUT}\n')
        f.writelines(difflib.unified_diff(src.splitlines(True), new.splitlines(True), 'main', 'main_p135'))
    exec(compile(new, 'lb_c0_main_p135', 'exec'), LC.__dict__)
    LC.main_p135()


if __name__ == '__main__':
    main()
