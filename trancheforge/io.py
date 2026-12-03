"""Versioned synthetic case interchange for independent evaluator fixtures."""

from dataclasses import asdict
import json

from trancheforge.model import Credit, Market, Settings, Tranche


SCHEMA_VERSION = 1


def encode_case(market,tranches,settings):
    payload = {
        "schema_version":SCHEMA_VERSION,
        "market":asdict(market),
        "tranches":[asdict(tranche) for tranche in tranches],
        "settings":asdict(settings),
    }
    return json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)


def _require_fields(value, fields):
    if not isinstance(value,dict) or value.keys()!=set(fields):
        raise ValueError("Unexpected case schema")


def parse_case(content):
    payload = json.loads(content)
    _require_fields(payload,("schema_version","market","tranches","settings"))
    if type(payload["schema_version"]) is not int or payload["schema_version"]!=SCHEMA_VERSION:
        raise ValueError("Unsupported case schema")
    market = payload["market"]
    _require_fields(market,("times","discounts","names"))
    if not all(isinstance(market[key],list) for key in market):
        raise ValueError("Market arrays must be JSON lists")
    names = []
    try:
        for name in market["names"]:
            fields = dict(name)
            fields["hazards"] = tuple(fields["hazards"])
            names.append(Credit(**fields))
        tape = Market(tuple(market["times"]),tuple(market["discounts"]),tuple(names))
        tranches = tuple(Tranche(**row) for row in payload["tranches"])
        settings = Settings(**payload["settings"])
    except (KeyError,TypeError) as error:
        raise ValueError("Malformed market or settings") from error
    if len({tranche.name for tranche in tranches}) != len(tranches):
        raise ValueError("Duplicate tranche names")
    return tape,tranches,settings
