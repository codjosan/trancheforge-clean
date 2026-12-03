"""Transparent marginal calibration and conditional loss convolution."""

from dataclasses import replace
import math

from trancheforge.factors import conditional, grid, marginal, severity
from trancheforge.model import Quote, Risk, Root


def convolve(row, transitions, cap):
    output = [0.0]*min(cap+1,len(row)+max(loss for loss,_ in transitions))
    for index,p in enumerate(row):
        for loss,q in transitions:
            output[min(cap,index+loss)] += p*q
    return output


def distribution(market, settings, maximum=None):
    upper = sum(name.high for name in market.names) if maximum is None else maximum
    if type(upper) is not int or upper < 0:
        raise ValueError("Invalid loss cap")
    factors = grid(settings.nodes)
    terms = [marginal(name,market.times,settings.log_hazard) for name in market.names]
    recoveries = [severity(name,factors,settings.recovery_shift) for name in market.names]
    output = []
    for step in range(len(market.times)):
        probabilities = [conditional(term[step],name.loading*math.sqrt(settings.rho),factors)
                         for name,term in zip(market.names,terms,strict=True)]
        average = [0.0]*(upper+1)
        for k in range(len(factors)):
            mass = [1.0]
            for name,probs,high in zip(market.names,probabilities,recoveries,strict=True):
                p,g = probs[k],high[k]
                mass = convolve(mass,((0,1-p),(name.low,p*(1-g)),(name.high,p*g)),upper)
            for loss,value in enumerate(mass):
                average[loss] += value/len(factors)
        output.append(tuple(average))
    return tuple(output)


def payoff(loss,tranche):
    return max(0,min(loss-tranche.attach,tranche.detach-tranche.attach))


def legs(market,tranche,losses):
    width = tranche.detach-tranche.attach
    protection, annuity = [],[]
    previous_time = previous_loss = 0.0
    for time,discount,loss in zip(market.times,market.discounts,losses,strict=True):
        protection.append(discount*(loss-previous_loss))
        annuity.append(discount*(time-previous_time)*(width-(loss+previous_loss)/2))
        previous_time,previous_loss = time,loss
    protection,annuity = math.fsum(protection),math.fsum(annuity)
    return Quote(tuple(losses),protection,annuity,protection/annuity if annuity else 0.0,
                 (protection-tranche.coupon*annuity)/width)


def price(market,tranches,settings):
    tranches = tuple(tranches)
    if not tranches:
        return ()
    maximum = max(tranche.detach for tranche in tranches)
    if maximum > sum(name.exposure for name in market.names):
        raise ValueError("Tranche exceeds portfolio notional")
    pmfs = distribution(market,settings,maximum)
    return tuple(legs(market,tranche,tuple(math.fsum(
        payoff(loss,tranche)*p for loss,p in enumerate(row)
    ) for row in pmfs)) for tranche in tranches)


def sensitivities(market,tranches,settings,step=1e-5):
    if not math.isfinite(step) or step <= 0 or not step <= settings.rho < 0.99-step:
        raise ValueError("Central risk requires interior rho and valid step")
    tranches = tuple(tranches)
    columns = []
    for field in ("rho","log_hazard","recovery_shift"):
        center = getattr(settings,field)
        high = price(market,tranches,replace(settings,**{field:center+step}))
        low = price(market,tranches,replace(settings,**{field:center-step}))
        columns.append(tuple((a.upfront-b.upfront)/(2*step) for a,b in zip(high,low,strict=True)))
    return tuple(Risk(*values) for values in zip(*columns,strict=True))


def calibrate(market,tranche,settings,target,scan,tolerance=1e-10):
    scan = tuple(scan)
    if (not math.isfinite(target) or not math.isfinite(tolerance) or tolerance <= 0
            or len(scan)<2 or any(not 0 <= x < 0.99 for x in scan)
            or any(a>=b for a,b in zip(scan,scan[1:]))):
        raise ValueError("Invalid implied correlation inputs")

    def residual(rho):
        return price(market,(tranche,),replace(settings,rho=rho))[0].upfront-target

    sampled = tuple(residual(rho) for rho in scan)
    roots = [Root(rho,error,rho,rho) for rho,error in zip(scan,sampled,strict=True)
             if abs(error)<=tolerance]
    for left,right,lo,hi in zip(scan,scan[1:],sampled,sampled[1:]):
        if abs(lo)<=tolerance or abs(hi)<=tolerance or (lo<0)==(hi<0):
            continue
        bounds = (left,right)
        for _ in range(60):
            mid = (left+right)/2
            error = residual(mid)
            if abs(error)<=tolerance:
                break
            if (error<0)==(lo<0):
                left,lo = mid,error
            else:
                right = mid
        roots.append(Root(mid,error,*bounds))
    return tuple(sorted(roots,key=lambda root:root.rho))
