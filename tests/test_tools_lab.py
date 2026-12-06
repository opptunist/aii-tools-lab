"""Offline verification tests for aii_tools_lab (zero external deps)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from aii_tools_lab import (  # noqa: E402
    ROUTER_PROMPT_TMPL,
    TOOL_CARDS,
    build_holdout_items,
    build_v3_items,
    call_tool,
    match,
    parse_json,
    run_eval,
)


class TestSuiteIntegrity(unittest.TestCase):
    def test_zero_overlap_between_shots_v3_and_holdout(self):
        v3, H = build_v3_items()
        ho = build_holdout_items(H)
        self.assertEqual(len(v3), 40)
        self.assertEqual(len(ho), 24)
        shots = {q for card in TOOL_CARDS.values() for q, _ in card["shots"]}
        self.assertEqual(len(shots & {x["q"] for x in v3}), 0)
        self.assertEqual(len(shots & {x["q"] for x in ho}), 0)
        self.assertEqual(len({x["q"] for x in v3} & {x["q"] for x in ho}), 0)
        self.assertNotIn("ROUTING EXAMPLES", ROUTER_PROMPT_TMPL)

    def test_all_card_shots_execute_cleanly(self):
        for tool_name, card in TOOL_CARDS.items():
            for q, js in card["shots"]:
                args = parse_json(js)
                val, err = call_tool({"tool": tool_name, "args": args}, q)
                self.assertIsNone(err, f"{tool_name} shot failed: {q} -> {err}")
                self.assertIsNotNone(val)


class TestGroundingAndMockedRepair(unittest.TestCase):
    def test_grounding_gate_blocks_all_observed_failure_classes(self):
        self.assertIn("wrong tool", call_tool({"tool": "date_op", "args": {"op": "add_days", "a": "2022-05-01", "n": 72}}, "72 degrees Fahrenheit in Celsius")[1])
        self.assertIn("wrong tool", call_tool({"tool": "check", "args": {"kind": "iso", "value": "2024-02-29"}}, "days between 2024-02-29 and 2027-11-15")[1])
        self.assertIn("wrong tool", call_tool({"tool": "base_op", "args": {"op": "modpow", "a": 2, "b": 100, "m": 1000000007}}, "2 to the power of 100")[1])
        self.assertIn("wrong tool", call_tool({"tool": "finance", "args": {"kind": "compound_minus_simple", "principal": 9.05, "rate_pct": 8, "years": 2}}, "9 stone 5 pounds in kilograms using 0.45359237 kg per pound")[1])
        self.assertIn("wrong tool", call_tool({"tool": "calc", "args": {"expr": "0.45359237 kg per pound"}}, "9 stone 5 pounds in kilograms using 0.45359237 kg per pound")[1])
        self.assertIn("ungrounded", call_tool({"tool": "finance", "args": {"kind": "percent_change", "old_value": 480, "new_value": 132}}, "percent change from 480 to 612")[1])
        self.assertIn("ungrounded", call_tool({"tool": "prec", "args": {"op": "sum_repeat", "vals": [9007199254740993], "count": 1000000000000000}}, "the integer 9007199254740993 represented as a double")[1])

    def test_three_attempt_blind_repair_recovers_stone_pounds(self):
        class MockLLM:
            metadata = {}

            def __call__(self, prompt, **kw):
                if "Choose exactly ONE tool" in prompt:
                    if "'calc'" in prompt and "'finance'" in prompt:
                        return {"choices": [{"text": '{"tool":"convert"}'}]}
                    if "'finance'" in prompt:
                        return {"choices": [{"text": '{"tool":"calc"}'}]}
                    return {"choices": [{"text": '{"tool":"finance"}'}]}
                if "TOOL: finance" in prompt:
                    return {"choices": [{"text": '{"kind":"compound_minus_simple","principal":9.05,"rate_pct":8,"years":2}'}]}
                if "TOOL: calc" in prompt:
                    return {"choices": [{"text": '{"expr":"0.45359237 kg per pound"}'}]}
                if "TOOL: convert" in prompt:
                    return {"choices": [{"text": '{"value":9,"from_unit":"stone","to_unit":"kg","pounds":5}'}]}
                return {"choices": [{"text": "{}"}]}

        _, H = build_v3_items()
        item = {"cat": "units", "q": "9 stone 5 pounds in kilograms using 0.45359237 kg per pound", "truth": (9 * 14 + 5) * 0.45359237, "kind": "num", "hint": H["H_U"]}
        summary, rows = run_eval(MockLLM(), [item], "mock")
        self.assertEqual(summary["blind_repair_total"], "1/1")
        self.assertEqual(rows[0]["attempts"], 3)
        self.assertTrue(match(item, float(rows[0]["val"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
