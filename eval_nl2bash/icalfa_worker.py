"""Score ONE command with the unmodified `icalfa.submit_command`, in a child process.

Protocol: the parent writes one JSON object {"index", "command", "eval_mode",
"eval_param"} to stdin. This process calls `submit_command` exactly as a user
of the icalfa package would, then prints one line
`__ICALFA_RESULT__ {"score": 0|1}` to stdout. Everything icalfa itself prints
(e.g. its "Benchmark Error: ..." message) goes to the same stdout, before the
result line, so the parent can tell benchmark errors from wrong answers.

A separate process is used because icalfa's command timeout relies on SIGALRM
(main thread only) and because the gold command and the Ollama request have no
timeout at all: the parent enforces a hard wall-clock watchdog by killing this
process. Nothing here changes how icalfa computes the score.
"""
from __future__ import annotations

import json
import sys

RESULT_MARKER = "__ICALFA_RESULT__ "


def main() -> int:
    task = json.loads(sys.stdin.read())
    from icalfa import submit_command

    kwargs = {"eval_mode": task["eval_mode"]}
    if task.get("eval_param") is not None:  # tfidf ignores eval_param: keep icalfa's default
        kwargs["eval_param"] = task["eval_param"]
    score = submit_command(int(task["index"]), task["command"], **kwargs)
    sys.stdout.flush()
    print(RESULT_MARKER + json.dumps({"score": int(score)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
