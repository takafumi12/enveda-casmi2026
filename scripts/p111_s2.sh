#!/usr/bin/env bash
# PROP-111 段 2 の CPU の続き: B 行 → S1b → identity (b) → identity (c) (jnp_c1 の capture を待つ) → 床 5 組
set -uo pipefail
cd "$(dirname "$0")/.."
R="scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p111_train.py --stage"
export CASMI_MAX_WORKERS=16
for st in rows s1b idt_b; do $R $st || { echo "CHAIN_FAILED $st"; exit 1; }; done
for t in $(seq 1 60); do [ -f data/processed/p111/e1/dprime/jnp_c1/run.json ] && break; sleep 30; done
$R idt_c || echo "idt_c 失敗 (記録して続ける)"
$R floor || { echo "CHAIN_FAILED floor"; exit 1; }
echo "p111 s2 DONE $(date '+%F %T')"
