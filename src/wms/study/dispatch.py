"""Single-request counterfactual reviews. No label, scene ID or unbought reply inputs."""
from dataclasses import dataclass

from .physical import Decision, integer


@dataclass(frozen=True)
class Proposal:
    address: int
    risk: float
    support: float

    def __post_init__(self):
        integer(self.address)
        if any(type(v) is not float or not 0 <= v <= 1 for v in (self.risk, self.support)):
            raise ValueError("need two finite scores in [0,1]")


@dataclass(frozen=True)
class Measurement:
    address: int
    hits: int
    refuted: bool
    prefix_mask: int = 0

    def __post_init__(self):
        integer(self.address)
        integer(self.hits)
        integer(self.prefix_mask)
        if type(self.refuted) is not bool or (self.hits and self.refuted):
            raise ValueError("inconsistent tile result")


def gate(proposal: Proposal, *, risk: bool, support: bool):
    if type(risk) is not bool or type(support) is not bool:
        raise ValueError("two independent boolean switches required")
    return (risk and proposal.risk >= .5) or (support and proposal.support >= .5)


def update_existing(base: Decision, observations: tuple[Measurement, ...]) -> Decision:
    """C5 archival contract. Negative local evidence never grants passage.

    The scene model guarantees these measured hits still apply at arrival.
    A PASS inherited from V3 is a fallible archived decision.
    """
    if base not in ("PASS", "REJECT", "UNKNOWN"):
        raise ValueError("bad initial decision")
    if len({x.address for x in observations}) != len(observations):
        raise ValueError("duplicate address")
    return "REJECT" if any(x.hits for x in observations) else base


def review(base, first, buy, *, budget, after_miss=None):
    """Caller supplies a physical read and a second-stage policy only on paid misses."""
    integer(budget)
    history = ()
    if first is not None:
        integer(first)
    if base != "REJECT" and first is not None and budget >= 1:
        measurement = buy(first)
        if not isinstance(measurement, Measurement) or measurement.address != first:
            raise ValueError("mismatched physical response")
        history = (measurement,)
        if not measurement.hits and budget >= 2 and after_miss is not None:
            choice = after_miss(measurement)
            if choice is not None:
                integer(choice)
                if choice == first:
                    raise ValueError("second request must be new")
                second = buy(choice)
                if not isinstance(second, Measurement) or second.address != choice:
                    raise ValueError("mismatched second response")
                history += (second,)
    return update_existing(base, history), history
