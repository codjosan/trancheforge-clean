from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Credit:
    name: str
    exposure: int
    low: int
    high: int
    hazards: tuple[float, ...]
    loading: float
    intercept: float
    recovery_loading: float

    def __post_init__(self):
        if not self.name or any(type(x) is not int for x in (self.exposure, self.low, self.high)):
            raise ValueError("Invalid name or loss units")
        if not 0 <= self.low <= self.high <= self.exposure or self.exposure < 1:
            raise ValueError("Invalid loss ranges")
        if not self.hazards or any(not math.isfinite(x) or x < 0 for x in self.hazards):
            raise ValueError("Hazards must be finite and nonnegative")
        if not 0 <= self.loading <= 1 or not all(map(math.isfinite, (
            self.intercept, self.recovery_loading
        ))):
            raise ValueError("Invalid factor loadings")


@dataclass(frozen=True)
class Market:
    times: tuple[float, ...]
    discounts: tuple[float, ...]
    names: tuple[Credit, ...]

    def __post_init__(self):
        if not self.times or len(self.times) != len(self.discounts):
            raise ValueError("Invalid payment grid")
        previous = 0.0
        for time, discount in zip(self.times, self.discounts, strict=True):
            if not math.isfinite(time) or time <= previous:
                raise ValueError("Payment times must increase")
            if not math.isfinite(discount) or discount <= 0:
                raise ValueError("Invalid discount")
            previous = time
        if not self.names or len({name.name for name in self.names}) != len(self.names):
            raise ValueError("Expected distinct credit names")
        if any(len(name.hazards) != len(self.times) for name in self.names):
            raise ValueError("Hazard term structures must align")


@dataclass(frozen=True)
class Settings:
    rho: float
    nodes: int = 31
    log_hazard: float = 0.0
    recovery_shift: float = 0.0

    def __post_init__(self):
        if not 0 <= self.rho < 0.99 or type(self.nodes) is not int or not 3 <= self.nodes <= 301:
            raise ValueError("Invalid correlation or factor-grid size")
        if not math.isfinite(self.log_hazard) or abs(self.log_hazard)>20:
            raise ValueError("Invalid hazard shift")
        if not math.isfinite(self.recovery_shift):
            raise ValueError("Invalid recovery shift")


@dataclass(frozen=True)
class Tranche:
    name: str
    attach: int
    detach: int
    coupon: float

    def __post_init__(self):
        if not self.name or any(type(x) is not int for x in (self.attach,self.detach)):
            raise ValueError("Invalid tranche identity or boundaries")
        if not 0 <= self.attach < self.detach or not math.isfinite(self.coupon) or self.coupon < 0:
            raise ValueError("Invalid tranche")


@dataclass(frozen=True)
class Quote:
    losses: tuple[float, ...]
    protection: float
    annuity: float
    par: float
    upfront: float


@dataclass(frozen=True)
class Risk:
    rho: float
    log_hazard: float
    recovery_shift: float


@dataclass(frozen=True)
class Root:
    rho: float
    error: float
    lower_scan: float
    upper_scan: float
