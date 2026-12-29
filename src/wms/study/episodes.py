"""Score independently executed trajectories after a shared starting state."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from .evaluation import bootstrap, require
from .physical import integer, name


@dataclass(frozen=True)
class Episode:
    key: str
    cluster: str
    start_snapshot: str
    exogenous_schedule: str
    original_movement: str
    target_mm: int
    reachable: bool
    deadline_ms: int

    def __post_init__(self):
        for value in (self.key, self.cluster, self.start_snapshot, self.exogenous_schedule,
                      self.original_movement):
            name(value)
        integer(self.target_mm, 1)
        integer(self.deadline_ms, 1)
        require(type(self.reachable) is bool, "route truth required")


@dataclass(frozen=True)
class Execution:
    key: str
    arm: str
    start_snapshot: str
    exogenous_schedule: str
    original_movement: str
    trace_id: str
    progress_mm: int
    elapsed_ms: int
    first_penetration_ms: int | None
    contact_stop: bool
    evidence_ready_ms: int | None
    last_brake_ms: int | None
    resumed: bool
    status: str
    units: int

    def __post_init__(self):
        for field in (self.key, self.arm, self.start_snapshot, self.exogenous_schedule,
                      self.original_movement, self.trace_id):
            name(field)
        integer(self.progress_mm)
        integer(self.elapsed_ms)
        integer(self.units)
        for value in (self.first_penetration_ms, self.evidence_ready_ms, self.last_brake_ms):
            if value is not None:
                integer(value)
        require(self.first_penetration_ms is None or self.first_penetration_ms <= self.elapsed_ms,
                "penetration after trace end")
        require(self.evidence_ready_ms is None or self.evidence_ready_ms <= self.elapsed_ms,
                "reply after trace end")
        require(type(self.contact_stop) is bool and type(self.resumed) is bool, "boolean events required")
        require(self.status in ("OK", "TIMEOUT", "FAILED", "UNKNOWN"), "unexpected execution status")


def score_episodes(episodes, executions, caps, *, baseline, draws=2000, seed=6801):
    by, identities, grouping = {}, set(), {}
    require(bool(caps) and baseline in caps, "missing execution arms or reference")
    for arm, n in caps.items():
        name(arm)
        integer(n)
    for e in episodes:
        identity = (e.start_snapshot, e.exogenous_schedule, e.original_movement)
        require(e.key not in by and identity not in identities, "duplicate episode")
        identities.add(identity)
        require(grouping.setdefault(e.start_snapshot, e.cluster) == e.cluster, "split initial state")
        by[e.key] = e
    require(bool(by), "no episodes")
    arms, traces = defaultdict(dict), set()
    for x in executions:
        require(x.key in by and x.arm in caps and x.key not in arms[x.arm], "unpaired execution")
        e = by[x.key]
        require((x.start_snapshot, x.exogenous_schedule, x.original_movement) ==
                (e.start_snapshot, e.exogenous_schedule, e.original_movement), "unmatched fork or intent")
        require(x.trace_id not in traces, "execution trace reused across counterfactual branches")
        traces.add(x.trace_id)
        require(x.units <= caps[x.arm] and x.progress_mm <= e.target_mm, "over budget or overshoot")
        require(x.status == "FAILED" or (x.elapsed_ms > e.deadline_ms) == (x.status == "TIMEOUT"),
                "incorrect timeout flag")
        if x.last_brake_ms is not None:
            require(x.last_brake_ms <= min(x.elapsed_ms, e.deadline_ms)
                    and (x.first_penetration_ms is None or x.last_brake_ms < x.first_penetration_ms),
                    "brake deadline outside observable pre-contact trace")
        arms[x.arm][x.key] = x
    result = {}
    matrix = {}
    metrics = ("observed_penetration", "possible_penetration", "completed", "contact_stop",
               "censored", "progress_lower_bound", "units", "timeout", "failed", "unknown",
               "deadline_miss")
    for arm in caps:
        rows = arms[arm]
        require(rows.keys() == by.keys(), "missing execution")
        data = {}
        for key, x in rows.items():
            e = by[key]
            valid = x.first_penetration_ms is None and x.status == "OK"
            timely = (None if x.last_brake_ms is None else x.status == "OK" and
                      x.evidence_ready_ms is not None and x.evidence_ready_ms <= x.last_brake_ms)
            data[key] = dict(observed_penetration=x.first_penetration_ms is not None,
                             possible_penetration=not valid,
                             censored=x.status != "OK" and x.first_penetration_ms is None,
                             completed=e.reachable and valid and x.progress_mm == e.target_mm,
                             reachable=e.reachable, contact_stop=not e.reachable and valid
                             and x.contact_stop, resumed=valid and x.resumed,
                             progress_lower_bound=x.progress_mm/e.target_mm if valid else 0.,
                             no_progress=x.progress_mm == 0, timely=timely, status=x.status,
                             units=x.units, timeout=x.status=="TIMEOUT", failed=x.status=="FAILED",
                             unknown=x.status=="UNKNOWN", deadline_miss=x.elapsed_ms > e.deadline_ms)
        matrix[arm] = data
        report = {k: sum(row[k] for row in data.values()) for k in
                  ("observed_penetration", "possible_penetration", "censored", "completed",
                   "reachable", "contact_stop", "resumed", "no_progress", "units", "deadline_miss")}
        result[arm] = dict(report, n=len(data), blocked=len(data)-report["reachable"],
                           timing_eligible=sum(row["timely"] is not None for row in data.values()),
                           on_time=sum(row["timely"] is True for row in data.values()),
                           statuses={k: sum(row["status"] == k for row in data.values()) for k in
                                     ("OK", "TIMEOUT", "FAILED", "UNKNOWN")},
                           progress_lower_bound=mean(row["progress_lower_bound"] for row in data.values()))
    for arm in caps:
        totals = {e.cluster: [[0, 0] for _ in metrics] for e in by.values()}
        for k, e in by.items():
            for i, label in enumerate(metrics):
                include = ((label != "completed" or e.reachable) and
                           (label != "contact_stop" or not e.reachable))
                if include:
                    totals[e.cluster][i][0] += matrix[arm][k][label] - matrix[baseline][k][label]
                    totals[e.cluster][i][1] += 1
        result[arm]["paired"] = dict(bootstrap(totals, metrics, draws, seed), reference=baseline)
        # Without a missingness model the two censoring processes can be different.
        # Comparing the reference to itself compares the exact same trajectory.
        b, m = result[baseline], result[arm]
        n = m["n"]
        lo = (m["observed_penetration"] - b["possible_penetration"]) / n
        hi = (m["possible_penetration"] - b["observed_penetration"]) / n
        m["paired"]["penetration_delta_identified_range"] = (
            [lo, hi] if arm != baseline else [0., 0.])
    return result
