"""C52 adapter for the C47 separated-post proof. No simulator or scoring calls."""
from dataclasses import dataclass

import numpy as np

from wms.safemove import require
from wms.v4 import Proof
from . import bridge, permit, pulse


@dataclass(frozen=True)
class Order:
    token: tuple
    stage: int
    sampled: float
    columns: tuple
    cutoff_ns: int
    brake_at_s: float


class PostBank:
    """Build the authorized prefix and ray masks from pinned C22/C21 observations."""
    def __init__(self, folder, fresh):
        _, plan, self._jobs, self._states = bridge.prepare(folder, fresh)
        self.keys = tuple(map(tuple, plan["rows"].tolist()))
        self._pre = tuple(map(pulse.earlier, self._jobs))

    def begin(self, key, session, seq, *, probe):
        i = self.keys.index(tuple(key))
        return PostReview(self._jobs[i], self._states[i], self._pre[i],
                          session, seq, probe=probe)


class PostReview:
    """One candidate, one authenticated prefix, one outstanding order at a time.

    Only PostBank supplies trusted masks, camera geometry and past samples.
    The external controller owns pre-armed STOP and live deadline enforcement.
    """
    def __init__(self, job, state, early, session, seq, *, probe):
        self.job, self.state, self.early = job, state, early
        self.q = state[0]
        require(type(probe) is bool and (not probe or self.q < .75), "probe window")
        self.stage = 0 if probe else 1
        self.session, self.seq = session, seq
        self.key = f"{session}/{seq}"
        self.lag = 0
        self.pending = None
        self.paid = []
        self._past = [(0., state[3])]
        self._committed = -1
        self.closed = False

    def issue(self, armed_ns, issued_ns):
        require(not self.closed and self.pending is None, "not ready")
        require(type(armed_ns) is type(issued_ns) is int
                and self._committed < armed_ns <= issued_ns, "prearmed clock")
        t, ms, n = permit.slot(self.stage, self.q, self.lag)
        cols = tuple(map(int, self.state[4][:n]))
        require(len(set(cols)) == n, "invalid columns")
        pulse.permit(self.paid, t, t+ms/1000, cols)
        self.paid.append(dict(t=t, q=t+ms/1000, cols=cols))
        token = (self.session, self.seq, self.stage, issued_ns)
        self.pending = Order(token, self.stage, t, cols,
                             issued_ns + ms*permit.NS - permit.MARGIN, self.q)
        return self.pending

    def receive(self, token, sampled, columns, depth, *, committed_ns):
        """Replay recorded completion, including verification, not just arrival."""
        order = self.pending
        require(order is not None and order.token == token and sampled == order.sampled
                and tuple(columns) == order.columns and type(committed_ns) is int
                and token[-1] <= committed_ns, "unmatched receipt")
        self.pending = None
        self.closed = True
        self._committed = committed_ns
        if committed_ns >= order.cutoff_ns:
            return Proof(self.key, "UNKNOWN", "late")
        z = np.asarray(depth, dtype=float)
        require(z.shape == (len(columns),) and np.isfinite(z).all() and (z > .05).all(),
                "invalid post ranges")
        # Stage 0 is a stand-alone proof. Stage 1 starts from the paid departure
        # scan even when a preceding four-column probe was inconclusive.
        ans, nxt = permit.verify(self.early if self.stage == 0 else self.job,
                                 self.state, self._past, np.asarray(columns), z,
                                 self.stage, sampled, self.q)
        permit.validate(token, (token, ans, nxt, z), self.q, len(columns))
        if ans["state"] == "UNKNOWN" and (not self.stage or nxt is not None):
            if nxt is not None:
                self.lag = 10 if nxt == .735 else 25 if self.stage == 1 else self.lag
                self.q = nxt
            self.stage += 1
            self.closed = False
        return Proof(self.key, ans["state"], "post_suffix", bool(ans["contact"]), nxt)
