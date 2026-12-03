from datetime import timedelta
from random import Random

from curveforge.fixtures import make_fixture
from trancheforge.model import Credit, Market, Tranche


def generate(seed=701,names=16,periods=5):
    if type(names) is not int or type(periods) is not int or min(names,periods)<1:
        raise ValueError("Invalid workload")
    rng = Random(seed)
    curve = make_fixture(seed,"exact","small").truth.ois
    points = tuple(182*(i+1) for i in range(periods))
    times = tuple(x/365 for x in points)
    discounts = tuple(curve.factor(curve.asof+timedelta(days=x)) for x in points)
    credits = []
    for i in range(names):
        exposure = rng.randrange(4,11)
        base = rng.uniform(0.006,0.080)
        hazards = tuple(base*rng.uniform(0.57,1.47) for _ in times)
        credits.append(Credit(f"NAME-{i:04}",exposure,rng.randrange(exposure//4+1),
                              rng.randrange(exposure//2,exposure+1),hazards,
                              rng.uniform(0.62,1),rng.uniform(-1.3,0.8),rng.uniform(0,1.4)))
    return Market(times,discounts,tuple(credits))


def stack(market):
    total = sum(name.exposure for name in market.names)
    nodes = sorted({0,max(1,total//20),max(1,total//10),max(1,total//5),max(1,total//2),total})
    return tuple(Tranche(f"{a}-{b}",a,b,0.05 if not a else 0.015)
                 for a,b in zip(nodes,nodes[1:]))


def two_name():
    return Market((1.0,),(0.97,),(
        Credit("A",4,1,3,(0.20,),0.8,-0.5,0.7),
        Credit("B",5,1,4,(0.33,),0.9,0.2,0.9),
    ))


def multiple_roots():
    """Two simple sign changes around a shallow local maximum."""
    from trancheforge.model import Settings

    return (two_name(),Tranche("multi-root",0,2,0.05),Settings(0.15,15),
            0.27302355145079826,tuple(i/20 for i in range(20)))
