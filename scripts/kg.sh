#!/usr/bin/env bash
# kaggle CLI wrapper。本プロジェクトの .venv に kaggle があればそれを、無ければ orbit_wars の venv を使う。
# 提出 (competitions submit) は permissions で deny — 提出はユーザーが Notebook から行う。
here="$(cd "$(dirname "$0")/.." && pwd)"
for k in "$here/.venv/bin/kaggle" ; do
  [ -x "$k" ] || continue
  # auth login は対話なので stdout を通さない。他は「新版あり」の警告行を stdout からも除く
  # (2.2.5 公開で stdout に出て CSV の列名を壊した、2026-11-04〜05 の daily_digest KeyError)
  [ "${1:-}" = auth ] && exec "$k" "$@"
  exec "$k" "$@" 2> >(grep -v "outdated" >&2) > >(grep --line-buffered -v "^Warning: Looks like you're using an outdated")
done
echo "kaggle CLI が見つからない" >&2; exit 127
