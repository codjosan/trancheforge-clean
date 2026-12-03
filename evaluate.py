"""Candidate verification gates and unchanged-workload benchmark."""

import argparse
from dataclasses import replace
import json
import math
from statistics import median
from time import perf_counter

from trancheforge import candidate,reference
from trancheforge.fixtures import generate,stack,two_name
from trancheforge.model import Settings,Tranche
from trancheforge.validation import enumerate_losses


def check(condition,message):
    if not condition:
        raise AssertionError(message)


def close(actual,expected,atol=2e-10,rtol=2e-9):
    check(math.isclose(actual,expected,abs_tol=atol,rel_tol=rtol),
          f"{actual!r} differs from {expected!r}")


def pmf_gate(seed):
    comparisons = 0
    for market in (two_name(),generate(seed,11,4)):
        for rho in (0.0,0.35,0.88):
            settings = Settings(rho,19)
            oracle = (enumerate_losses(market,settings) if len(market.names)<3
                      else reference.distribution(market,settings))
            for cap in (None,0,3):
                actual = candidate.distribution(market,settings,cap)
                for row,expected in zip(actual,oracle,strict=True):
                    folded = expected if cap is None else expected[:cap]+(math.fsum(expected[cap:]),)
                    for a,b in zip(row,folded,strict=True):
                        close(a,b)
                    close(math.fsum(row),1.0)
                    check(min(row)>=-1e-13,"Negative probability")
                    comparisons += 1
    return {"compared_pmfs":comparisons}


def compare_quotes(actual,expected):
    for a,b in zip(actual,expected,strict=True):
        for key in ("upfront","protection","annuity","par"):
            close(getattr(a,key),getattr(b,key))
        for x,y in zip(a.losses,b.losses,strict=True):
            close(x,y)


def price_gate(seed):
    market = generate(seed,15,5)
    tranches = stack(market)
    settings = Settings(0.43,25,recovery_shift=0.3)
    prices = candidate.price(market,iter(tranches),settings)
    compare_quotes(prices,reference.price(market,tranches,settings))
    full = Tranche("whole",0,sum(name.exposure for name in market.names),0.01)
    aggregate, = candidate.price(market,(full,),settings)
    for actual,combined in zip(aggregate.losses,zip(*(row.losses for row in prices),strict=True),
                               strict=True):
        close(actual,math.fsum(combined))
    return {"tranches":len(prices),"whole_protection":aggregate.protection}


def sensitivity_gate(seed):
    market = generate(seed,12,4)
    tranches = stack(market)
    checked = 0
    for rho in (0.08,0.57,0.87):
        settings = Settings(rho,25,log_hazard=0.17,recovery_shift=-0.23)
        actual = candidate.sensitivities(market,iter(tranches),settings)
        expected = reference.sensitivities(market,tranches,settings)
        for a,b in zip(actual,expected,strict=True):
            for key in ("rho","log_hazard","recovery_shift"):
                close(getattr(a,key),getattr(b,key),atol=3e-7,rtol=4e-6)
                checked += 1
    return {"derivatives":checked}


def roots_gate(seed):
    market = two_name()
    tranche = Tranche("mezz",2,5,0.05)
    settings = Settings(0.42,15)
    scan = tuple(i/20 for i in range(19))
    expected_target = reference.price(market,(tranche,),settings)[0].upfront
    scenarios = [(market,tranche,settings,expected_target,scan,False),
                 (market,tranche,settings,2.0,scan,False)]
    from trancheforge.fixtures import multiple_roots

    scenarios.append((*multiple_roots(),True))
    totals = []
    for tape,note,controls,target,points,multiple in scenarios:
        expected = reference.calibrate(tape,note,controls,target,points)
        if multiple:
            check(len(expected)>=2,"Multi-root fixture must cross twice")
        actual = candidate.calibrate(tape,note,controls,target,iter(points))
        for a,b in zip(actual,expected,strict=True):
            close(a.rho,b.rho,atol=1e-6)
            check((a.lower_scan,a.upper_scan)==(b.lower_scan,b.upper_scan),"Bracket mismatch")
            close(a.error,0,atol=1e-10)
        totals.append(len(actual))
    return {"roots_per_case":totals}


def benchmark(seed,reference_only,names=50,periods=6,nodes=41,repeats=3):
    market = generate(seed,names,periods)
    tranches = stack(market)
    scenarios = (Settings(0.25,nodes),Settings(0.65,nodes,0.12,-0.2))
    timings = []
    check(repeats>0,"Need positive repeats")
    for solver in ((reference.price,) if reference_only else (reference.price,candidate.price)):
        elapsed = []
        for _ in range(repeats):
            start = perf_counter()
            received = tuple(solver(market,tranches,settings) for settings in scenarios)
            elapsed.append(perf_counter()-start)
        if not timings:
            baseline = received
        else:
            for a,b in zip(received,baseline,strict=True):
                compare_quotes(a,b)
        timings.append(median(elapsed))
    result = {"names":names,"periods":periods,"nodes":nodes,"seed":seed,
              "reference_seconds":timings[0]}
    if len(timings)>1:
        result.update(candidate_seconds=timings[1],speedup=timings[0]/timings[1])
    return result


def main():
    gates = {"pmf":pmf_gate,"price":price_gate,"risk":sensitivity_gate,"roots":roots_gate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=701)
    parser.add_argument("--gate",choices=("all",*gates),default="all")
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--reference-only",action="store_true")
    parser.add_argument("--names",type=int,default=50)
    parser.add_argument("--periods",type=int,default=6)
    parser.add_argument("--nodes",type=int,default=41)
    parser.add_argument("--repeats",type=int,default=3)
    args = parser.parse_args()
    if args.benchmark or args.reference_only:
        print(json.dumps(benchmark(args.seed,args.reference_only,args.names,args.periods,
                                   args.nodes,args.repeats),indent=2))
        return
    results = {}
    for name in (tuple(gates) if args.gate=="all" else (args.gate,)):
        try:
            results[name] = {"passed":True,"details":gates[name](args.seed)}
        except (AssertionError,ValueError,NotImplementedError) as error:
            results[name] = {"passed":False,"error":str(error)}
    print(json.dumps(results,indent=2))
    raise SystemExit(int(not all(row["passed"] for row in results.values())))


if __name__=="__main__":
    main()
