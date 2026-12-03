from dataclasses import replace
import json
import unittest

from case_report import market_report,roots_report
from trancheforge.diagnostics import monte_carlo_price,paired_upfront_change,path_cashflows,turning_points
from trancheforge.fixtures import generate,stack,two_name
from trancheforge.io import encode_case,parse_case
from trancheforge.model import Settings,Tranche
from trancheforge.reference import price


class DiagnosticsTests(unittest.TestCase):
    def test_direct_path_cashflows(self):
        tranche = Tranche("A",2,5,0.1)
        protection,annuity,upfront = path_cashflows((1,2),(0.9,0.8),tranche,(3,7))
        self.assertAlmostEqual(protection,2.5)
        self.assertAlmostEqual(annuity,3.05)
        self.assertAlmostEqual(upfront,(2.5-0.305)/3)
        with self.assertRaisesRegex(ValueError,"backwards"):
            path_cashflows((1,2),(0.9,0.8),tranche,(7,3))

    def test_monte_carlo_upfront_reconciles(self):
        market = two_name()
        settings = Settings(0.53,17)
        tranches = stack(market)
        control = price(market,tranches,settings)
        values = monte_carlo_price(market,tranches,settings,8000,10)
        for row,quote in zip(values,control,strict=True):
            self.assertLessEqual(abs(row["upfront"]-quote.upfront),5*row["upfront_se"]+1e-3)

    def test_no_change_has_zero_paired_sampling_variance(self):
        market = generate(7,6,3)
        settings = Settings(0.45,9)
        actual = paired_upfront_change(market,stack(market),settings,settings,500,81)
        self.assertTrue(all(row["mean_change"]==0 and row["standard_error"]==0 for row in actual))
        with self.assertRaises(ValueError):
            paired_upfront_change(market,stack(market),settings,replace(settings,nodes=11),200,81)

    def test_case_roundtrip_and_report_reproducibility(self):
        market = generate(21,6,3)
        ensemble = market,stack(market),Settings(0.34,9)
        replay = parse_case(encode_case(*ensemble))
        self.assertEqual(ensemble,replay)
        self.assertEqual(market_report(*ensemble,300,71),market_report(*replay,300,71))

    def test_schema_must_be_versioned(self):
        market = two_name()
        payload = json.loads(encode_case(market,stack(market),Settings(0.42)))
        payload["schema_version"] = False
        with self.assertRaisesRegex(ValueError,"schema"):
            parse_case(json.dumps(payload))

    def test_root_slopes_have_opposite_signs(self):
        report = roots_report()
        self.assertEqual(len(report["roots"]),2)
        self.assertGreater(len(report["turns"]),0)
        a,b = report["conditioning"]
        self.assertLess(a["upfront_slope"]*b["upfront_slope"],0)

    def test_turning_point_for_nonuniform_scan(self):
        result, = turning_points(((0.0,1.0),(0.2,2.0),(0.65,1.1)))
        self.assertAlmostEqual(result["left_slope"],5.0)
        self.assertAlmostEqual(result["right_slope"],-2.0)

