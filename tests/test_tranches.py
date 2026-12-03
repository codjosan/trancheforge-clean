from dataclasses import replace
import math
import unittest

from trancheforge.factors import conditional,grid
from trancheforge.fixtures import generate,multiple_roots,stack,two_name
from trancheforge.model import Credit,Market,Settings,Tranche
from trancheforge.reference import calibrate,distribution,price,sensitivities
from trancheforge.research import audit_distribution
from trancheforge.validation import enumerate_losses,mc_report,sample_losses


class StructuredCreditTests(unittest.TestCase):
    def test_one_name_hand_calculation(self):
        hazard = -math.log(0.75)
        market = Market((1,),(0.96,),(
            Credit("A",10,2,6,(hazard,),0,0,0),
        ))
        tranche = Tranche("tranche",1,4,0.05)
        quote, = price(market,(tranche,),Settings(0.81,9))
        self.assertAlmostEqual(quote.losses[0],0.5)
        self.assertAlmostEqual(quote.protection,0.48)
        self.assertAlmostEqual(quote.annuity,2.64)
        self.assertAlmostEqual(quote.upfront,(0.48-0.05*2.64)/3)

    def test_discrete_marginals_exact_at_extreme_rho(self):
        factors = grid(11)
        for beta in (0,0.4,0.98):
            for target in (0,1e-8,0.013,0.5,0.97,1-1e-8,1):
                values = conditional(target,beta,factors)
                self.assertAlmostEqual(math.fsum(values)/len(values),target,places=14)

    def test_convolution_matches_independent_state_enumeration(self):
        market = two_name()
        for rho in (0,0.4,0.91):
            settings = Settings(rho,13)
            row, = distribution(market,settings)
            expected, = enumerate_losses(market,settings)
            for left,right in zip(row,expected,strict=True):
                self.assertAlmostEqual(left,right,places=14)
            folded, = distribution(market,settings,3)
            self.assertAlmostEqual(folded[3],math.fsum(row[3:]),places=14)

    def test_multiple_implied_correlations_and_no_fit(self):
        tape,tranche,settings,target,scan = multiple_roots()
        fit = calibrate(tape,tranche,settings,target,scan)
        self.assertGreaterEqual(len(fit),2)
        self.assertEqual(calibrate(tape,tranche,settings,2,scan),())
        for root in fit:
            actual, = price(tape,(tranche,),replace(settings,rho=root.rho))
            self.assertAlmostEqual(actual.upfront,target,places=9)

    def test_factor_and_convolution_moments_agree(self):
        report = audit_distribution(generate(4,11,5),Settings(0.74,17))
        for row in report:
            self.assertAlmostEqual(row["convolution"]["mass"],1,places=12)
            self.assertAlmostEqual(row["direct"]["variance"],row["convolution"]["variance"],places=10)
            self.assertAlmostEqual(row["direct"]["mean"],row["convolution"]["mean"],places=10)

    def test_monte_carlo_has_monotone_and_reproducible_paths(self):
        market = generate(71,6,4)
        settings = Settings(0.47,15)
        paths = sample_losses(market,settings,99,2)
        self.assertEqual(paths,sample_losses(market,settings,99,2))
        self.assertTrue(all(tuple(sorted(path))==path for path in paths))

    def test_monte_carlo_reconciles_within_sampling_error(self):
        market = generate(32,7,4)
        tranches = stack(market)
        settings = Settings(0.42,13)
        control = price(market,tranches,settings)
        report = mc_report(market,tranches,settings,6000,809)
        for tranche,expected in zip(tranches,control,strict=True):
            for actual,loss in zip(report[tranche.name],expected.losses,strict=True):
                self.assertLessEqual(abs(actual["mean_loss"]-loss),5*actual["se"]+0.02)

    def test_sensitivities_stable_at_different_central_steps(self):
        market = generate(32,5,3)
        tranches = stack(market)
        settings = Settings(0.62,13)
        left = sensitivities(market,tranches,settings,step=1e-5)
        right = sensitivities(market,tranches,settings,step=5e-6)
        for a,b in zip(left,right,strict=True):
            for field in ("rho","log_hazard","recovery_shift"):
                self.assertAlmostEqual(getattr(a,field),getattr(b,field),places=7)
