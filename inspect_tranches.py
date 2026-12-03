"""Research structured-credit tranche losses using seeded synthetic markets."""

import argparse
from dataclasses import asdict
import json

from trancheforge.fixtures import generate,multiple_roots,stack
from trancheforge.model import Settings
from trancheforge.reference import calibrate
from trancheforge.research import audit_distribution,convergence_study,stresses
from trancheforge.validation import mc_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=701)
    parser.add_argument("--names",type=int,default=12)
    parser.add_argument("--periods",type=int,default=4)
    parser.add_argument("--nodes",type=int,default=19)
    parser.add_argument("--paths",type=int,default=3000)
    args = parser.parse_args()
    market = generate(args.seed,args.names,args.periods)
    tranches = stack(market)
    settings = Settings(0.41,args.nodes)
    tape, tranche, control, target, scan = multiple_roots()
    report = {
        "seed":args.seed,
        "controls":asdict(settings),
        "moments":audit_distribution(market,settings),
        "stresses":stresses(market,tranches,settings),
        "node_grid":convergence_study(market,tranches,settings,(9,19,39)),
        "path_check":mc_report(market,tranches,settings,args.paths,args.seed),
        "multiple_roots":[asdict(root) for root in calibrate(tape,tranche,control,target,scan)],
    }
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
