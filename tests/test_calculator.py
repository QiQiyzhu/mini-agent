import unittest
from decimal import localcontext
from unittest.mock import patch

from mini_agent.calculator import calculate


class CalculatorTests(unittest.TestCase):
    def test_numbers(self):
        for expr, result in [("17*23", "391"), ("0.1+0.2", "0.3"), ("-(3+5)/2", "-4")]:
            with self.subTest(expr=expr):
                self.assertEqual(calculate(expr), result)

    def test_no_float_rounding_or_process_context_leakage(self):
        with localcontext() as ctx:
            ctx.prec = 2
            self.assertEqual(calculate("100.10+0.02"), "100.12")
            self.assertEqual(calculate("9007199254740993.1-9007199254740993"), "0.1")
        with self.assertRaisesRegex(ValueError, "过大"):
            calculate("1000000000000000000000000000001")

    @patch("ast.get_source_segment", return_value=None)
    def test_missing_literal_fails_closed(self, _segment):
        with self.assertRaisesRegex(ValueError, "数值原文"):
            calculate("2")

    def test_rejects_unsafe_or_excessive_expressions(self):
        for expr in (
            "1/0",
            "2**300",
            "7//2",
            "abs(1)",
            "()",
            "3+",
            "9" * 32,
            "1+" * 35 + "1",
            "1" * 121,
            "1e6",
            "True",
            "1.__class__",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                calculate(expr)
