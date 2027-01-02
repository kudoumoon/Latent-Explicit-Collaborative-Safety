"""Single-owner Movement transaction. Only a verified execution can advance V4."""
from dataclasses import dataclass
from math import isfinite
from uuid import uuid4

from .coordination import decide
from .v4 import SpatialMemoryV4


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


@dataclass(frozen=True)
class ExecutionReceipt:
    """Trusted consumer reports the measured path after completing or stopping."""
    request: Request
    outcome: str
    executed: tuple


class ExecutionStream:
    """Own a single V4 instance. Bind one chosen request before issuing any orders.

    The external consumer must attest the actual path. Replay-only transactions
    cannot be attached retroactively, even when all public identifiers match.
    """
    def __init__(self, episode):
        if not isinstance(episode, str) or not episode.strip() or '/' in episode:
            raise ValueError("invalid episode")
        self._memory = SpatialMemoryV4()
        self._episode = episode
        self._stream_id = uuid4().hex
        self._snapshot = self._selected = None

    def observe(self, obs, heading, **bounds):
        if self._snapshot is not None:
            raise ValueError("missing execution receipt")
        self._memory.observe(obs, heading, **bounds)
        self._snapshot = f"{self._episode}:{obs.tick}:{self._stream_id}"
        return self._snapshot

    def query(self, request, motion, *, decision_s):
        if request.snapshot != self._snapshot:
            raise ValueError("stale frame")
        return self._memory.query(request.key, motion, decision_s=decision_s)

    def begin(self, request, *, limit):
        if self._selected is not None or request.snapshot != self._snapshot:
            raise ValueError("invalid execution frame")
        self._selected = Interaction(request, advisory=False, limit=limit)
        return self._selected

    def commit(self, tx, receipt):
        if (tx is not self._selected or tx is None or not isinstance(receipt, ExecutionReceipt)
                or receipt.request != tx.request or tx.request.snapshot != self._snapshot
                or tx.advisory or tx.committed or tx.result is None
                or receipt.outcome not in ("COMPLETE", "STOP")
                or receipt.outcome != tx.result.action):
            raise ValueError("no matching execution")
        record = self._memory.commit(tx.request.action, receipt.executed)
        tx.committed = True
        self._snapshot = self._selected = None
        return record
