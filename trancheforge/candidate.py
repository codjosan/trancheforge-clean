"""Implement independently from reference.py."""


def distribution(market,settings,maximum=None):
    raise NotImplementedError("Implement calibrated loss convolution")


def price(market,tranches,settings):
    raise NotImplementedError("Implement shared tranche pricing")


def sensitivities(market,tranches,settings):
    raise NotImplementedError("Differentiate calibration and convolution")


def calibrate(market,tranche,settings,target,scan,tolerance=1e-10):
    raise NotImplementedError("Enumerate implied-correlation roots")
