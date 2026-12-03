from functools import lru_cache
import math
from statistics import NormalDist


NORMAL = NormalDist()
ROOT2 = math.sqrt(2)


def cdf(x):
    return 0.5 * math.erfc(-x/ROOT2)


def sigmoid(x):
    if x < 0:
        y = math.exp(x)
        return y/(1+y)
    return 1/(1+math.exp(-x))


@lru_cache(maxsize=32)
def grid(count):
    return tuple(NORMAL.inv_cdf((j+0.5)/count) for j in range(count))


def marginal(name, times, log_hazard):
    scale = math.exp(log_hazard)
    previous = cumulative = 0.0
    values = []
    for time,hazard in zip(times,name.hazards,strict=True):
        cumulative += hazard*(time-previous)*scale
        values.append(-math.expm1(-cumulative))
        previous = time
    return tuple(values)


def conditional(target, beta, factors):
    if target == 0 or target == 1 or beta == 0:
        return (target,)*len(factors)
    scale = math.sqrt(1-beta*beta)
    initial = NORMAL.inv_cdf(target)*scale
    left = initial + beta*min(factors)
    right = initial + beta*max(factors)
    for _ in range(52):
        middle = (left+right)/2
        implied = math.fsum(cdf((middle-beta*z)/scale) for z in factors)/len(factors)
        if implied < target:
            left = middle
        else:
            right = middle
    threshold = (left+right)/2
    return tuple(cdf((threshold-beta*z)/scale) for z in factors)


def severity(name,factors,shift):
    return tuple(sigmoid(name.intercept+shift-name.recovery_loading*z) for z in factors)
