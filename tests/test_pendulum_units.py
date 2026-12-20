"""Regression tests for the distinction between N as a count and N as a unit."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agents.base import AgentContext, DummyTrace
from app.agents.calculator import Calculator
from app.llm.provider import LLMResult


class PendulumUnitTests(unittest.TestCase):
    def fit(self, data, question="формула T = k", work="1.3", x="N", y="t"):
        state = dict(work=work, question=question, mode="fit", x_column=x, y_column=y)
        with patch("app.llm.provider.get_provider") as provider, patch(
            "app.agents.calculator.m.plot_fit", return_value=Path("test.png")
        ) as plot:
            if isinstance(data, str):
                state["table_text"] = data
            else:
                state["image"] = b"test"
                provider.return_value.chat.return_value = LLMResult(text=json.dumps(data))
            result = Calculator(AgentContext(DummyTrace())).process(state)
        self.assertFalse(result.get("refused"), result["answer"])
        return result["payload"], plot.call_args.kwargs["x_label"]

    def test_bad_vision_unit_with_or_without_header(self):
        for unit, header in [("N", {}), ("Н", {"N": "N"}), ("H", {}), ("", {}), (None, {})]:
            with self.subTest(unit=unit, header=header):
                data = {"columns": {"N": [5, 10, 15, 20, 25], "t": [10.04, 20.01, 30.13, 40.09, 50.16]},
                        "units": {"N": unit, "t": "s"}, "headers": header}
                payload, label = self.fit(data)
                self.assertEqual(label, "Число колебаний N")
                self.assertEqual(payload["fit"]["x_unit"], "")
                self.assertEqual(payload["fit"]["slope_unit"], "с")
                self.assertEqual(payload["indirect"]["unit"], "с")
                self.assertAlmostEqual(payload["indirect"]["value"], 2.0064)

    def test_acceleration_from_slope(self):
        payload, label = self.fit("N; t, s\n5; 10.04\n10; 20.01\n15; 30.13\n20; 40.09\n25; 50.16",
                                  "формула g = 4*pi**2*L/k**2\nL = 1 м")
        self.assertEqual(label, "Число колебаний N")
        self.assertEqual(payload["indirect"]["unit"], "м/с²")
        self.assertAlmostEqual(payload["indirect"]["value"], 9.807, places=3)

    def test_force_column_keeps_newtons(self):
        for symbol in ("N", "F"):
            data = {"columns": {symbol: [1, 2, 3], "t": [2, 4, 6]},
                    "units": {symbol: "N", "t": "s"}, "headers": {symbol: symbol + ", N"}}
            payload, label = self.fit(data, x=symbol, question="формула z = k")
            self.assertEqual(label, symbol + ", Н")
            self.assertEqual(payload["fit"]["slope_unit"], "с/Н")

    def test_other_experiment_and_explicit_text(self):
        data = {"columns": {"N": [1, 2, 3], "t": [2, 4, 6]}, "units": {"N": "Н", "t": "s"}}
        self.assertEqual(self.fit(data, work="2.1", question="формула z = k")[1], "N, Н")
        self.assertEqual(self.fit("N, Н; t, с\n1; 2\n2; 4\n3; 6", question="формула z = k")[1], "N, Н")
