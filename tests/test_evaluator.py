"""Verify public gates against the reference before a candidate exists."""

import unittest
from unittest.mock import patch

import evaluate
from trancheforge import reference


class GateHarnessTests(unittest.TestCase):
    def test_probability_gate_accepts_reference(self):
        with patch.object(evaluate,"candidate",reference):
            result = evaluate.pmf_gate(1709)
        self.assertEqual(result["compared_pmfs"],45)

    def test_quote_gate_accepts_reference(self):
        with patch.object(evaluate,"candidate",reference):
            result = evaluate.price_gate(1709)
        self.assertEqual(result["tranches"],5)
        self.assertGreater(result["whole_protection"],0)

    def test_roots_gate_requires_multiple_crossings(self):
        with patch.object(evaluate,"candidate",reference):
            result = evaluate.roots_gate(1709)
        self.assertEqual(result["roots_per_case"],[1,0,2])

    def test_risk_gate_checks_all_parameters(self):
        with patch.object(evaluate,"candidate",reference):
            result = evaluate.sensitivity_gate(1709)
        self.assertEqual(result["derivatives"],45)
