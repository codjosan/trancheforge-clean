"""Independent enumeration and pathwise Monte Carlo cross-checks."""

from itertools import product
import math
from random import Random
from statistics import fmean,stdev

from trancheforge.factors import conditional,grid,marginal,severity


def parameters(market,settings):
    factors = grid(settings.nodes)
    output = []
    for name in market.names:
        beta = name.loading * math.sqrt(settings.rho)
        term = marginal(name,market.times,settings.log_hazard)
        probabilities = tuple(conditional(target,beta,factors) for target in term)
        output.append((probabilities,severity(name,factors,settings.recovery_shift)))
    return tuple(output)


def enumerate_losses(market,settings):
    """Enumerate every state independently of convolution. Tiny portfolios only."""
    if len(market.names)>8:
        raise ValueError("Enumeration supports at most eight names")
    inputs = parameters(market,settings)
    upper = sum(name.high for name in market.names)
    output = []
    for step in range(len(market.times)):
        average = [0.0]*(upper+1)
        for node in range(settings.nodes):
            choices = []
            for name,(term,high) in zip(market.names,inputs,strict=True):
                p,g = term[step][node],high[node]
                choices.append(((0,1-p),(name.low,p*(1-g)),(name.high,p*g)))
            for outcomes in product(*choices):
                loss = sum(item[0] for item in outcomes)
                average[loss] += math.prod(item[1] for item in outcomes)/settings.nodes
        output.append(tuple(average))
    return tuple(output)


def sample_losses(market,settings,count,seed):
    """One persistent factor, default uniform, and severity draw per name and path."""
    if type(count) is not int or count<2:
        raise ValueError("At least two paths are required")
    inputs = parameters(market,settings)
    rng = Random(seed)
    results = []
    for _ in range(count):
        node = rng.randrange(settings.nodes)
        totals = [0] * len(market.times)
        for name,(term,high) in zip(market.names,inputs,strict=True):
            uniform = rng.random()
            severity_draw = rng.random()
            loss = name.high if severity_draw<high[node] else name.low
            for step,row in enumerate(term):
                if uniform < row[node]:
                    totals[step] += loss
        results.append(tuple(totals))
    return tuple(results)


def mc_report(market,tranches,settings,count,seed):
    paths = sample_losses(market,settings,count,seed)
    result = {}
    for tranche in tranches:
        width = tranche.detach-tranche.attach
        by_date = []
        for step in range(len(market.times)):
            loss = tuple(max(0,min(width,path[step]-tranche.attach)) for path in paths)
            by_date.append({"mean_loss":fmean(loss),"se":stdev(loss)/math.sqrt(len(loss))})
        result[tranche.name] = by_date
    return result
