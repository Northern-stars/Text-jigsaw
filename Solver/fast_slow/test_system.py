import unittest
from copy import copy
from unittest.mock import Mock

import numpy as np

from .core import ACTIONS, STOP, Config, State, run
from .experiment import oracle, summarize

FAST = {"order": [1, 2, 3, 4], "tokens": 10, "seconds": .1, "valid": True}
OCR = ("", "keys", "keys missing", "")
RESPONSE = {"log_odds": -10., "tokens": 2, "seconds": .01}


class SchedulerTests(unittest.TestCase):
    def test_stop_and_budget_zero_are_lazy(self):
        model = Mock()
        model.choose.return_value = STOP
        query = Mock(side_effect=AssertionError("Unpurchased observation"))
        for budget in (0, 2):
            pred = run(FAST, OCR, query, Config(), "policy", budget, model)
            self.assertEqual(tuple(FAST["order"]), pred["order"])
            self.assertEqual(pred["queries"], 0)

    def test_repeated_evidence_is_one_factor(self):
        state = State(FAST["order"], OCR, Config())
        state.update(0, RESPONSE)
        self.assertEqual(state.order, (2,1,3,4))
        child = copy(state)
        child.update(1, RESPONSE)
        np.testing.assert_equal(state.scores, child.scores)
        self.assertEqual(state.used, {0})
        with self.assertRaises(ValueError):
            child.update(1, RESPONSE)

    def test_precommitted_second_query_cannot_see_first_answer(self):
        class Adaptive:
            def choose(self, state, remaining):
                if not state.used:
                    return 0
                return 2 if state.evidence else 1
        for mode, expected in (("policy",[0,2]),("policy-fixed",[0,1])):
            pred = run(FAST, OCR, lambda _: RESPONSE, Config(),mode,2,Adaptive())
            self.assertEqual([r["action"] for r in pred["trace"]],expected)

    def test_oracle_and_metrics(self):
        row = {"puzzle_id":"p", "fast":FAST, "ocr":OCR, "queries":[RESPONSE]*len(ACTIONS)}
        target = (2,1,3,4)
        cfg = Config()
        one,two = oracle(row,target,cfg)
        self.assertAlmostEqual(one,1/6-.04)
        self.assertGreaterEqual(two,one)
        policy = Mock()
        policy.choose.return_value = 0
        pred = run(FAST,OCR,lambda _: RESPONSE,cfg,"policy",1,policy)
        pred.update(puzzle_id="p",seconds=.12)
        metrics = summarize([pred],{"p":target})
        self.assertEqual(metrics["wrong_to_right"],1)
        self.assertEqual(metrics["pairwise_accuracy"],1)
