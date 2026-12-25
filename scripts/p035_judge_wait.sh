cd "$(cd "$(dirname "$0")/.." && pwd)"
t0=$(date +%s)
until ls experiments/evidence/p035-s1-lb/b0/lb_*.csv experiments/evidence/p035-s1-lb/c2/lb_*.csv >/dev/null 2>&1; do
  ls experiments/evidence/p035-s1-lb/b0/lb_error.csv experiments/evidence/p035-s1-lb/c2/lb_error.csv >/dev/null 2>&1 && { echo "提出が ERROR"; exit 4; }
  [ $(( $(date +%s) - t0 )) -gt 72000 ] && exit 3; sleep 60; done
scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p035_s1_judge.py
