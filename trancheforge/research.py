"""Distribution diagnostics and matched factor/recovery stress research."""

from dataclasses import asdict, replace
import math

from trancheforge.factors import conditional,grid,marginal,severity
from trancheforge.reference import distribution,price


def analytic_moments(market,settings):
    factors = grid(settings.nodes)
    probabilities = []
    for name in market.names:
        beta = name.loading * math.sqrt(settings.rho)
        term = marginal(name,market.times,settings.log_hazard)
        probabilities.append((tuple(conditional(value,beta,factors) for value in term),
                              severity(name,factors,settings.recovery_shift)))
    result = []
    for step in range(len(market.times)):
        conditional_stats = []
        for k in range(len(factors)):
            first = second = 0.0
            for name,(term,high) in zip(market.names,probabilities,strict=True):
                p,g = term[step][k],high[k]
                mean = p*((1-g)*name.low+g*name.high)
                second_moment = p*((1-g)*name.low**2+g*name.high**2)
                first += mean
                second += second_moment-mean**2
            conditional_stats.append((first,second))
        n = len(conditional_stats)
        mean = math.fsum(item[0] for item in conditional_stats)/n
        within = math.fsum(item[1] for item in conditional_stats)/n
        between = math.fsum((item[0]-mean)**2 for item in conditional_stats)/n
        result.append({"mean":mean,"variance":within+between,
                       "within_factor_variance":within,"between_factor_variance":between})
    return result


def pmf_moments(row):
    mean = math.fsum(index*p for index,p in enumerate(row))
    return {"mass":math.fsum(row),"mean":mean,
            "variance":math.fsum(p*(index-mean)**2 for index,p in enumerate(row))}


def convergence_study(market,tranches,settings,nodes):
    tranches = tuple(tranches)
    rows = []
    for size in nodes:
        trial = replace(settings,nodes=size)
        actual = price(market,tranches,trial)
        rows.append({"nodes":size,"quotes":{t.name:asdict(q)
                                            for t,q in zip(tranches,actual,strict=True)}})
    return rows


def stresses(market,tranches,settings):
    tranches = tuple(tranches)
    cases = (
        ("base",settings),
        ("stronger-default-factor",replace(settings,rho=min(0.97,settings.rho+0.18))),
        ("wider-hazards",replace(settings,log_hazard=settings.log_hazard+math.log(1.5))),
        ("greater-loss-severity",replace(settings,recovery_shift=settings.recovery_shift+0.7)),
    )
    baseline = price(market,tranches,settings)
    output = []
    for name,trial in cases:
        changed = price(market,tranches,trial)
        output.append({"case":name,"settings":asdict(trial),
                       "upfront_change":{t.name:a.upfront-b.upfront
                                         for t,a,b in zip(tranches,changed,baseline,strict=True)}})
    return output


def audit_distribution(market,settings):
    marginal = analytic_moments(market,settings)
    rows = distribution(market,settings)
    return [{"time":time,"direct":a,"convolution":pmf_moments(b)}
            for time,a,b in zip(market.times,marginal,rows,strict=True)]
