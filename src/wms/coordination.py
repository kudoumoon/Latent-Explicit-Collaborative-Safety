"""Request-scoped coordination. Advice changes measurements only."""
from dataclasses import dataclass
from math import isfinite

from .v4 import Proof


@dataclass(frozen=True)
class Decision:
    state: str
    action: str
    contact: bool = False
    until: float | None = None


def decide(request, proof, *, timely, warning=False):
    """An unknown can have a shorter certificate. Never promote it to full PASS."""
    if not isinstance(proof, Proof) or proof.request != request:
        raise ValueError("unbound proof")
    if type(timely) is not bool or type(warning) is not bool:
        raise ValueError("unverified receipt")
    if not timely:
        return Decision("UNKNOWN", "STOP")
    if proof.state == "PASS":
        return Decision("PASS", "COMPLETE", proof.contact)
    if proof.state == "REJECT":
        return Decision("REJECT", "STOP")
    if warning:
        return Decision("UNKNOWN", "WARN")
    if proof.wait_until_s is not None:
        return Decision("UNKNOWN", "REVIEW", until=proof.wait_until_s)
    return Decision("UNKNOWN", "STOP")


@dataclass(frozen=True)
class Feedback:
    request: str
    tick: int
    strength: str
    point: tuple | None = None

    def __post_init__(self):
        if self.strength not in ("missing", "possible", "supported"):
            raise ValueError("invalid evidence")
        if (self.point is None) != (self.strength == "missing"):
            raise ValueError("missing source")
        if self.point is not None and (len(self.point) != 3 or not all(map(isfinite, self.point))):
            raise ValueError("invalid source")


def order(request, tick, core, extra, *, alert, previous, revisit, fixed=None):
    """One 32-column base scan and optional 8/32-column extension in one call."""
    if not request or type(tick) is not int or not 1 <= tick <= 17 or type(alert) is not bool:
        raise ValueError("request")
    if previous and (previous.request != request or previous.tick + 1 != tick):
        raise ValueError("stale feedback")
    if revisit is not None and (previous is None or previous.point is None):
        raise ValueError("unobserved revisit")
    if len(core) != 32 or len(extra) != 32 or len(set((*core, *extra))) != 64:
        raise ValueError("order size")
    for c in (*core, *extra, *(() if revisit is None else (revisit,))):
        if type(c) is not int or not 0 <= c < 624:
            raise ValueError("non-native column")
    if fixed is not None and (type(fixed) is not int or fixed not in (32, 40, 64)):
        raise ValueError("budget")
    state = previous.strength if previous else "missing"
    grow = state == "possible" or (state == "missing" and alert)
    limit = fixed if fixed is not None else (64 if grow else 40)
    chosen = list(core)
    if revisit is not None and revisit not in chosen and limit > len(chosen):
        chosen.append(revisit)
    chosen.extend(x for x in extra if x != revisit)
    return chosen[:limit]


def combine(request, tick, geometry, partner, previous, *, alert, mode="conflict"):
    """Preserve both short lists. Duplicate proposals incur no extra charge."""
    if mode not in ("conflict", "possible", "union", "fixed48"):
        raise ValueError("policy")
    if len(geometry) != 64 or len(partner) != 64 or geometry[:32] != partner[:32]:
        raise ValueError("common strip")
    for plan in (geometry, partner):
        order(request, tick, plan[:32], plan[32:], previous=previous,
              revisit=None, alert=alert)
    uncertain = previous is not None and previous.strength == "possible"
    expand = uncertain and (mode == "possible" or (mode == "conflict" and not alert))
    width = 32 if expand or mode == "fixed48" else 8
    cols = list(geometry[:32])
    for a, b in zip(geometry[32:32+width], partner[32:32+width], strict=True):
        for x in (a, b):
            if x not in cols:
                cols.append(x)
    return cols[:48 if mode == "fixed48" else 64]
