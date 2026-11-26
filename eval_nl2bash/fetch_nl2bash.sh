#!/usr/bin/env bash
# Fetch TellinaTool/nl2bash (GPL-3.0) at a pinned commit into an EXTERNAL
# directory (never inside this repository). Only its bashlint parser and
# eval.tree_dist are used, at runtime; no code is copied into our tree.
#   bash eval_nl2bash/fetch_nl2bash.sh ../nl2bash_ext
set -euo pipefail
DEST="${1:?usage: fetch_nl2bash.sh <dest-dir outside the repo>}"
COMMIT="d6b9f5bdff45621d190134e31ab63b7bf7002190"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
case "$(cd "$(dirname "$DEST")" && pwd)/$(basename "$DEST")" in
  "$REPO_ROOT"/*) echo "Refusing to place GPL code inside the repository" >&2; exit 1;;
esac
mkdir -p "$DEST"
cd "$DEST"
[ -d .git ] || git init -q
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/TellinaTool/nl2bash.git
git fetch -q --depth 1 origin "$COMMIT"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$COMMIT"
echo "nl2bash at $(git rev-parse HEAD) in $DEST"
