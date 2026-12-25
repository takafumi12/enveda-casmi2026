#!/usr/bin/env bash
# PROP-067 §6.9: ユーザーの提出 (説明文 "PROP-067 wiring check") を待って LB を取る (p067_lb_wait.sh の写し、出力先は p067w-lb)。
# 判定 (submission-p067-wire-rule: ERROR → a 配線の失敗 / |LB − 0.425| ≤ 0.001 → b 配線を否定 / ≥ 0.002 → c 想定外) は記録してから手で当てる。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
DESC='PROP-067 wiring check'; AFTER=57309448      # PROP-074 の提出 (10-17 11:33 UTC) の ref
OUTD=experiments/evidence/p067w-lb; mkdir -p "$OUTD"
t0=$(date +%s)
while true; do
  rows=$(scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null)
  row=$(printf '%s\n' "$rows" | awk -F, -v a="$AFTER" 'NR>1 && $1+0 > a+0' | grep -F -- "$DESC" | head -1)
  echo "$(date +%H:%M:%S) ${row:-(未提出 / 取得失敗)}"
  case "$row" in
    *COMPLETE*) ref=${row%%,*}; echo "$row" > "$OUTD/lb_${ref}.csv"; lb=$(echo "$row" | awk -F, '{print $(NF-1)}')
      echo "LB $lb ref $ref (読み: |LB − 0.425| ≤ 0.001 → b、≥ 0.002 → c)"; exit 0;;
    *ERROR*|*FAIL*) echo "$row" > "$OUTD/lb_error.csv"; echo "提出が ERROR → 規則 a の候補 (Web で Exception か Timeout かを確かめる)"; exit 4;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 48 * 3600 )) ] && { echo "48h で LB が出ない"; exit 3; }
  sleep 900
done
