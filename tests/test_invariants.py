from dataclasses import replace
from itertools import permutations
import math
import unittest

from trancheforge.fixtures import generate,stack,two_name
from trancheforge.model import Credit,Market,Settings,Tranche
from trancheforge.reference import calibrate,distribution,price,sensitivities


class InvariantTests(unittest.TestCase):
    def test_name_permutations_preserve_prices(self):
        market = generate(83,3,3)
        settings = Settings(0.65,13)
        tranches = stack(market)
        expected = price(market,tranches,settings)
        for names in permutations(market.names):
            actual = price(replace(market,names=names),tranches,settings)
            for left,right in zip(actual,expected,strict=True):
                self.assertAlmostEqual(left.upfront,right.upfront,places=13)

    def test_zero_severity_and_default_can_collide(self):
        market = Market((1,2),(0.96,0.9),(
            Credit("A",11,0,0,(0.3,0.5),1,0,1),
            Credit("B",1,0,0,(1000,1000),1,0,0),
        ))
        rows = distribution(market,Settings(0.96,29),7)
        for row in rows:
            self.assertAlmostEqual(row[0],1,places=14)
            self.assertEqual(row[1:],(0.0,)*7)

    def test_expected_loss_is_nondecreasing(self):
        market = generate(72,13,7)
        for row in price(market,stack(market),Settings(0.88,27)):
            self.assertTrue(all(b>=a-1e-12 for a,b in zip(row.losses,row.losses[1:])))

    def test_stacks_add_to_portfolio_loss(self):
        market = generate(5,7,4)
        settings = Settings(0.81,19)
        rows = distribution(market,settings)
        quotes = price(market,stack(market),settings)
        for date,row in enumerate(rows):
            whole = math.fsum(i*p for i,p in enumerate(row))
            pieces = math.fsum(quote.losses[date] for quote in quotes)
            self.assertAlmostEqual(whole,pieces,places=12)

    def test_boundary_rho_rejects_central_risk(self):
        market = two_name()
        with self.assertRaisesRegex(ValueError,"interior"):
            sensitivities(market,stack(market),Settings(0))

    def test_zero_hazard_price_and_risk(self):
        market = two_name()
        market = replace(market,names=tuple(replace(name,hazards=(0,)) for name in market.names))
        tranche = Tranche("eq",0,4,0.05)
        settings = Settings(0.5,9)
        quote, = price(market,(tranche,),settings)
        risk, = sensitivities(market,(tranche,),settings)
        self.assertEqual(quote.losses,(0.0,))
        self.assertAlmostEqual(quote.upfront,-0.0485)
        self.assertAlmostEqual(risk.rho,0)
        self.assertAlmostEqual(risk.log_hazard,0)
        self.assertAlmostEqual(risk.recovery_shift,0)

    def test_sampled_root_records_degenerate_bracket(self):
        market = two_name()
        tranche = Tranche("x",0,4,0.05)
        settings = Settings(0.6,11)
        target = price(market,(tranche,),settings)[0].upfront
        roots = calibrate(market,tranche,settings,target,(0,0.3,0.6,0.9))
        self.assertTrue(any(row.lower_scan==row.upper_scan==0.6 for row in roots))

    def test_invalid_correlation_scan_rejected(self):
        market = two_name()
        tranche = Tranche("x",0,4,0.05)
        for scan in ((0.2,0.1),(0.1,0.1),(0.4,0.99)):
            with self.subTest(scan=scan), self.assertRaises(ValueError):
                calibrate(market,tranche,Settings(0.2,7),0,scan)

    def test_cap_above_support_preserves_explicit_zero_padding(self):
        market = two_name()
        settings = Settings(0.43,9)
        baseline, = distribution(market,settings)
        expanded, = distribution(market,settings,20)
        self.assertEqual(len(expanded),21)
        self.assertEqual(expanded[:len(baseline)],baseline)
        self.assertTrue(all(value==0 for value in expanded[len(baseline):]))
