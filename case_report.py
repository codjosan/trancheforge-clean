"""Persist/replay a synthetic deal or inspect calibration root conditioning."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from trancheforge.diagnostics import (
    inverse_conditioning,monte_carlo_price,paired_upfront_change,scan_quotes,turning_points,
)
from trancheforge.fixtures import generate,multiple_roots,stack
from trancheforge.io import encode_case,parse_case
from trancheforge.model import Settings
from trancheforge.reference import calibrate,price


def market_report(market,tranches,settings,paths,seed):
    results = price(market,tranches,settings)
    return {
        "seed":seed,
        "quotes":{tranche.name:asdict(result) for tranche,result in zip(tranches,results,strict=True)},
        "mc":monte_carlo_price(market,tranches,settings,paths,seed),
        "paired_recovery_shock":paired_upfront_change(
            market,tranches,settings,replace(settings,recovery_shift=settings.recovery_shift+0.4),
            paths,seed,
        ),
    }


def roots_report():
    market,tranche,settings,target,grid = multiple_roots()
    roots = calibrate(market,tranche,settings,target,grid)
    scan = scan_quotes(market,tranche,settings,grid)
    return {"target":target,"roots":[asdict(root) for root in roots],
            "turns":turning_points(scan),"scan":scan,
            "conditioning":inverse_conditioning(market,tranche,settings,roots)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=701)
    parser.add_argument("--names",type=int,default=9)
    parser.add_argument("--paths",type=int,default=2000)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--roots",action="store_true")
    args = parser.parse_args()
    if args.roots:
        output = roots_report()
    else:
        if args.input is not None:
            market,tranches,settings = parse_case(args.input.read_text(encoding="utf-8-sig"))
        else:
            market = generate(args.seed,args.names,4)
            tranches,settings = stack(market),Settings(0.58,17)
        if args.save is not None:
            args.save.write_text(encode_case(market,tranches,settings)+"\n",encoding="utf-8")
        output = market_report(market,tranches,settings,args.paths,args.seed)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
