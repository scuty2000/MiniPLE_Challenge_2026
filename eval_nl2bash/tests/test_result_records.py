"""The committed result records agree with the evaluation artefacts they summarise."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_nl2bash import update_result_records as urr  # noqa: E402


class ResultRecords(unittest.TestCase):
    def test_records_are_up_to_date(self):
        for arm in urr.ARMS:
            path, rec = urr.updated(arm)
            self.assertEqual(path.read_text(encoding="utf-8"), urr.dump(rec), f"{path.name} is stale; "
                             "run python -m eval_nl2bash.update_result_records")

    def test_update_is_idempotent(self):
        for arm in urr.ARMS:
            _, rec = urr.updated(arm)
            self.assertEqual(len([i for i in rec["limitations"] if i.startswith("IFEval prompts")]), 1)
            self.assertEqual(urr.limitations(rec["limitations"], arm, urr.load(urr.PROXY), urr.load(urr.SEEDS),
                                             urr.load(urr.CALIBRATION)), rec["limitations"])

    def test_primary_embed_matches_proxy(self):
        proxy = json.loads(urr.PROXY.read_text(encoding="utf-8"))
        for arm in urr.ARMS:
            rec = json.loads((urr.EVAL_DOCS / f"result_{arm}.json").read_text(encoding="utf-8"))
            icalfa = rec["evaluation"]["metrics"]["icalfa"]
            self.assertEqual(icalfa["embed"]["superseded_by"], "embed_proxy")
            self.assertEqual(icalfa["embed_proxy"]["excluding_errors"], proxy["models"][arm]["excluding_errors"])


if __name__ == "__main__":
    unittest.main()
