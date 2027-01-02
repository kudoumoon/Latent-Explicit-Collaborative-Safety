"""Single-owner Movement transaction. Only a verified execution can advance V4."""
from dataclasses import dataclass
from math import isfinite

from .coordination import decide
from .v4 import Proof


@dataclass(frozen=True)
class Request:
    snapshot: str
    action: str
    serial: int

    def __post_init__(self):
        if (not all(isinstance(s, str) and s.strip() and '/' not in s
                    for s in (self.snapshot, self.action))
                or type(self.serial) is not int or self.serial < 0):
            raise ValueError("unregistered request")

    @property
    def key(self):
        return f"{self.snapshot}/{self.action}/{self.serial}"


class Interaction:
    """One recorded request. No fallback from missing information to permission."""
    def __init__(self, request, *, advisory, limit):
        if (not isinstance(request, Request) or type(advisory) is not bool
                or type(limit) is not int or limit <= 0):
            raise ValueError("invalid contract")
        self.request = request
        self.advisory = advisory
        self.limit = limit
        self.paid = 0
        self.calls = 0
        self.pending = self.result = None
        self.last_time = -1.
        self.committed = False

    def issue(self, when, columns):
        cols = tuple(columns)
        if (self.pending or self.result or not cols or not isfinite(when)
                or when < 0 or when <= self.last_time or len(cols) != len(set(cols))
                or any(type(c) is not int or c < 0 for c in cols)
                or self.paid + len(cols) > self.limit):
            raise ValueError("invalid order")
        self.paid += len(cols)
        self.calls += 1
        self.last_time = when
        self.pending = (self.request, self.calls, when, cols)
        return self.pending

    def settle(self, receipt, proof, *, timely, warning=False, retry=False):
        if self.pending is None or receipt != self.pending:
            raise ValueError("out of scope response")
        if (type(retry) is not bool or (self.advisory and
                (proof.state != 'UNKNOWN' or proof.wait_until_s is not None))
                or (warning and not self.advisory)
                or (retry and (warning or proof.state != 'UNKNOWN'
                               or proof.wait_until_s is not None))):
            raise ValueError("incompatible proof")
        choice = decide(self.request.key, proof, timely=timely, warning=warning)
        self.pending = None
        if not timely or (not retry and choice.until is None):
            self.result = choice
        return choice

    def commit(self, memory, request, executed):
        """Trusted actuator acknowledgement, never a predicted path or a proposal."""
        if (request != self.request or self.committed or self.advisory
                or self.result is None or self.result.action != "COMPLETE"):
            raise ValueError("no outstanding completed Movement")
        record = memory.commit(request.action, executed)
        self.committed = True
        return record
