"""Runtime bridge to NL2Bash's bashlint (GPL-3.0, external checkout; no code copied).

Fetch it with `bash eval_nl2bash/fetch_nl2bash.sh <dir outside the repo>` and
pass that directory (or set $NL2BASH_ROOT). Template accuracy is
`eval.tree_dist.one_match(gold_asts, pred_ast, ignore_arg_value=True)`:
utilities and flags must match one gold (bash or bash2) after bashlint
normalization; argument values are ignored. bashlint only parses; it never
executes a command.
"""
from __future__ import annotations

import collections
import collections.abc
import os
import subprocess
import sys
from pathlib import Path

NL2BASH_COMMIT = "d6b9f5bdff45621d190134e31ab63b7bf7002190"
_SHIM_NAMES = ("MutableSet", "Mapping", "MutableMapping", "Sequence", "Iterable", "Callable")


class Bashlint:
    def __init__(self, root: str | Path | None = None):
        root = Path(root or os.environ.get("NL2BASH_ROOT", "")).resolve()
        if not (root / "bashlint" / "data_tools.py").exists():
            raise SystemExit(f"NL2Bash checkout not found at {root} (see fetch_nl2bash.sh)")
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        if commit != NL2BASH_COMMIT:
            raise SystemExit(f"NL2Bash checkout at {commit or '?'}, expected {NL2BASH_COMMIT}")
        # Python >= 3.10 removed these aliases; bashlint still uses them.
        for name in _SHIM_NAMES:
            if not hasattr(collections, name):
                setattr(collections, name, getattr(collections.abc, name))
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from bashlint import data_tools  # noqa: E402
        from eval import tree_dist  # noqa: E402  (NL2Bash's package, not the builtin)

        self.data_tools, self.tree_dist = data_tools, tree_dist
        self.root, self.commit = str(root), commit

    def parse(self, cmd: str):
        """bashlint AST, or None when bashlint cannot parse the command."""
        if not cmd.strip():
            return None
        try:
            return self.data_tools.bash_parser(cmd)
        except Exception:  # noqa: BLE001 - any parser failure means "no AST"
            return None

    def utilities(self, ast) -> set[str]:
        try:
            return set(self.data_tools.get_utilities(ast)) if ast is not None else set()
        except Exception:  # noqa: BLE001
            return set()

    def template_match(self, gold_asts: list, pred_ast) -> bool:
        golds = [a for a in gold_asts if a is not None]
        if pred_ast is None or not golds:
            return False
        try:
            return bool(self.tree_dist.one_match(golds, pred_ast, ignore_arg_value=True))
        except Exception:  # noqa: BLE001
            return False

    def string_match(self, gold_asts: list, pred_ast) -> bool:
        """Same comparison with argument values kept (diagnostic only)."""
        golds = [a for a in gold_asts if a is not None]
        if pred_ast is None or not golds:
            return False
        try:
            return bool(self.tree_dist.one_match(golds, pred_ast, ignore_arg_value=False))
        except Exception:  # noqa: BLE001
            return False
