"""Model-risk checks independent of any candidate derivative implementation."""

from dataclasses import replace
import math
from statistics import fmean, stdev

from trancheforge.reference import price
from trancheforge.validation import sample_losses


def path_cashflows(times, discounts, tranche, path):
    """Compute discounted protection and premium directly from one loss trajectory."""
    if len(times) != len(path) or len(discounts) != len(path):
        raise ValueError("Expected aligned path and market dates")
    width = tranche.detach-tranche.attach
    previous_loss, previous_time = 0, 0.0
    protection = annuity = 0.0
    for time, discount, total in zip(times,discounts,path,strict=True):
        loss = max(0,min(width,total-tranche.attach))
        if loss < previous_loss:
            raise ValueError("Loss path runs backwards")
        protection += discount*(loss-previous_loss)
        annuity += discount*(time-previous_time)*(width-(previous_loss+loss)/2)
        previous_loss, previous_time = loss,time
    return protection,annuity,(protection-tranche.coupon*annuity)/width


def monte_carlo_price(market,tranches,settings,count,seed):
    """Estimate upfront and its sampling error, retaining the protection/annuity covariance."""
    tranches = tuple(tranches)
    paths = sample_losses(market,settings,count,seed)
    result = []
    for tranche in tranches:
        sample = tuple(path_cashflows(market.times,market.discounts,tranche,path)
                       for path in paths)
        protection,annuity,upfront = zip(*sample,strict=True)
        result.append({"name":tranche.name,"protection":fmean(protection),"annuity":fmean(annuity),
                       "upfront":fmean(upfront),"upfront_se":stdev(upfront)/math.sqrt(count)})
    return result


def paired_upfront_change(market,tranches,settings,scenario,count,seed):
    """Change the parameters, preserving factor indices and random draws."""
    if settings.nodes != scenario.nodes:
        raise ValueError("Paired experiment requires fixed factor nodes")
    tranches = tuple(tranches)
    original = sample_losses(market,settings,count,seed)
    altered = sample_losses(market,scenario,count,seed)
    output = []
    for tranche in tranches:
        changes = []
        for before,after in zip(original,altered,strict=True):
            low = path_cashflows(market.times,market.discounts,tranche,before)[-1]
            high = path_cashflows(market.times,market.discounts,tranche,after)[-1]
            changes.append(high-low)
        output.append({"name":tranche.name,"mean_change":fmean(changes),
                       "standard_error":stdev(changes)/math.sqrt(count)})
    return output


def scan_quotes(market,tranche,settings,scan):
    scan = tuple(scan)
    if len(scan)<2 or any(b<=a for a,b in zip(scan,scan[1:])):
        raise ValueError("Need ordered distinct correlation values")
    return tuple((rho,price(market,(tranche,),replace(settings,rho=rho))[0].upfront) for rho in scan)


def turning_points(rows):
    """Locate sampled slope reversals; the actual extremum need not lie on the grid."""
    rows = tuple(rows)
    result = []
    for a,b,c in zip(rows,rows[1:],rows[2:]):
        if not a[0]<b[0]<c[0]:
            raise ValueError("Quote rows must be ordered")
        left = (b[1]-a[1])/(b[0]-a[0])
        right = (c[1]-b[1])/(c[0]-b[0])
        if left*right < 0:
            result.append({"left":a[0],"middle":b[0],"right":c[0],
                           "left_slope":left,"right_slope":right})
    return result


def inverse_conditioning(market,tranche,settings,roots,step=1e-4):
    if not math.isfinite(step) or step<=0:
        raise ValueError("Need positive central step")
    output = []
    for root in roots:
        if not step<=root.rho<0.99-step:
            raise ValueError("Condition estimate needs interior rho")
        high = price(market,(tranche,),replace(settings,rho=root.rho+step))[0].upfront
        low = price(market,(tranche,),replace(settings,rho=root.rho-step))[0].upfront
        slope = (high-low)/(2*step)
        output.append({"rho":root.rho,"upfront_slope":slope,
                       "drho_per_upfront_bp":1e-4/slope if slope else None})
    return output
