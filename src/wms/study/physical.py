"""Conservative, exact-arithmetic certificates for horizontal swept capsules.

Distances in mm, clocks in ms, speeds in mm/s. All intervals are closed.
A single range hit is never expanded into an empty volume here.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import Literal

Point = tuple[int, int, int]
Interval = tuple[Q, Q]
Decision = Literal["PASS", "REJECT", "UNKNOWN"]


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"integer >= {minimum} required")


def point(xyz):
    if type(xyz) is not tuple or len(xyz) != 3 or any(type(n) is not int for n in xyz):
        raise ValueError("immutable xyz in integer mm required")


def name(key):
    if type(key) is not str or not key.strip() or len(key.encode()) > 128:
        raise ValueError("source must be a short, nonempty identifier")


@dataclass(frozen=True)
class Body:
    radius: int = 200
    half_axis: int = 300
    tolerance: int = 1

    def __post_init__(self):
        integer(self.radius, 1)
        integer(self.half_axis)
        integer(self.tolerance)
        if self.radius <= self.tolerance:
            raise ValueError("nonpositive penetration radius")

    @property
    def inner(self):
        return self.radius - self.tolerance


@dataclass(frozen=True)
class Knot:
    t: int
    xyz: Point

    def __post_init__(self):
        integer(self.t)
        point(self.xyz)


@dataclass(frozen=True)
class Movement:
    knots: tuple[Knot, ...]

    def __post_init__(self):
        if (type(self.knots) is not tuple or len(self.knots) < 2
                or not all(isinstance(k, Knot) for k in self.knots)):
            raise ValueError("two or more ordered knots required")
        for a, b in self.segments():
            if a.t >= b.t or a.xyz[2] != b.xyz[2]:
                raise ValueError("positive durations and fixed axis height required")

    def segments(self):
        return zip(self.knots, self.knots[1:])


@dataclass(frozen=True, kw_only=True)
class Observation:
    key: str
    measured: int
    available: int
    expires: int
    speed: int | None
    error: int = 0

    def __post_init__(self):
        name(self.key)
        integer(self.measured)
        integer(self.available, self.measured)
        integer(self.expires, self.measured)
        if self.speed is not None:
            integer(self.speed)
        integer(self.error)

    def margin(self, t):
        if t < self.measured or self.speed is None:
            raise ValueError("cannot propagate the observation")
        return self.error + (t - self.measured) * Q(self.speed, 1000)


@dataclass(frozen=True, kw_only=True)
class Surface(Observation):
    xyz: Point
    persistent: bool

    def __post_init__(self):
        super().__post_init__()
        point(self.xyz)
        if type(self.persistent) is not bool:
            raise ValueError("missing persistence contract")


@dataclass(frozen=True, kw_only=True)
class ClearBox(Observation):
    lower: Point
    upper: Point
    no_birth: bool

    def __post_init__(self):
        super().__post_init__()
        point(self.lower)
        point(self.upper)
        if (any(l >= h for l, h in zip(self.lower, self.upper))
                or type(self.no_birth) is not bool):
            raise ValueError("invalid empty-region contract")


Evidence = Surface | ClearBox


def applicable(obs, now):
    if not isinstance(obs, (Surface, ClearBox)):
        raise TypeError("only explicit physical evidence can certify")
    if obs.available > now:
        raise ValueError("unavailable observation in a decision prefix")
    if obs.expires < now:
        return "expired"
    if obs.speed is None:
        return "unknown_speed"
    if isinstance(obs, Surface) and not obs.persistent:
        return "persistence_unverified"
    if isinstance(obs, ClearBox) and not obs.no_birth:
        return "entry_unbounded"
    return "active"


def _at(record, t):
    """An instantaneous measurement is usable for conflict checks at capture."""
    if t == record.measured:
        return Q(record.error)
    if record.measured < t <= record.expires and record.speed is not None:
        if (record.persistent if isinstance(record, Surface) else record.no_birth):
            return record.margin(t)
    return None


def incompatible(surface: Surface, free: ClearBox):
    """Sufficient exclusion test. A non-contradiction is not validation."""
    t = max(surface.measured, free.measured)
    occupied, empty = _at(surface, t), _at(free, t)
    if occupied is None or empty is None:
        return False
    margin = occupied + empty
    return all(lo + margin < x < hi - margin
               for lo, x, hi in zip(free.lower, surface.xyz, free.upper))


def _covered_cube(cube, boxes, axis=0):
    """Whether open boxes cover a closed uncertainty cube. Keep face points."""
    if not boxes:
        return False
    if axis == 3:
        return True
    lo, hi = cube[axis]
    cuts = sorted({lo, hi} | {x for box in boxes for x in box[axis] if lo < x < hi})
    samples = cuts + [(l+h)/2 for l, h in zip(cuts, cuts[1:])]
    return all(_covered_cube(cube, [b for b in boxes if b[axis][0] < x < b[axis][1]],
                             axis + 1) for x in samples)


def contradictions(walls, clear):
    """Detect a sufficient subset of contradictions, not general world consistency.

    Each entry names one occupied record followed by the joint set of
    exclusion records. Propagate every box to the same physical time first.
    """
    for wall in walls:
        pairs = [box for box in clear if incompatible(wall, box)]
        if pairs:
            for box in pairs:
                yield (wall.key, box.key)
            continue
        if len(clear) < 2:
            continue
        for t in sorted({max(wall.measured, f.measured) for f in clear}):
            if t > wall.expires:
                break
            r = _at(wall, t)
            if r is None or r == 0:
                continue
            cube = tuple((v-r, v+r) for v in wall.xyz)
            boxes, names = [], []
            for f in clear:
                margin = _at(f, t)
                if margin is None:
                    continue
                box = tuple((l+margin, h-margin) for l, h in zip(f.lower, f.upper))
                if all(l < h and l < b and a < h for (l, h), (a, b) in zip(box, cube)):
                    boxes.append(box)
                    names.append(f.key)
            if len(boxes) > 1 and _covered_cube(cube, boxes):
                yield (wall.key, *names)
                break


def _clip(domain, value, slope):
    """Intersect [lo,hi] with value + slope * elapsed_ms >= 0."""
    lo, hi = domain
    if slope == 0:
        return domain if value >= 0 else None
    crossing = -Q(value) / slope
    if slope > 0:
        lo = max(lo, crossing)
    else:
        hi = min(hi, crossing)
    return (lo, hi) if lo <= hi else None


def _interval(obs, a, b, body, worst_at):
    """Times of sufficient clearance by this one open box on a segment."""
    if a.t > obs.expires:
        return None
    domain = (Q(0), Q(min(b.t, obs.expires) - a.t))
    margin = obs.margin(a.t if worst_at is None else worst_at)
    rate = Q(obs.speed, 1000) if worst_at is None else Q(0)
    for j, (x, y) in enumerate(zip(a.xyz, b.xyz)):
        extent = body.inner + (body.half_axis if j == 2 else 0)
        velocity = Q(y - x, b.t - a.t)
        domain = _clip(domain, x - extent - obs.lower[j] - margin, velocity - rate)
        if domain is None:
            return None
        domain = _clip(domain, obs.upper[j] - x - extent - margin, -velocity - rate)
        if domain is None:
            return None
    return domain[0] + a.t, domain[1] + a.t


def _witness(obs, a, b, body, worst_at):
    """Return one strictly penetrating time, not an estimated time of impact."""
    if a.t > obs.expires:
        return None
    radius = body.inner - obs.margin(a.t if worst_at is None else worst_at)
    if radius <= 0:
        return None
    rate = Q(obs.speed, 1000) if worst_at is None else Q(0)
    limit = Q(min(obs.expires, b.t) - a.t)
    if rate:
        limit = min(limit, radius / rate)
    x, y, z = [u - v for u, v in zip(a.xyz, obs.xyz)]
    z = max(0, abs(z) - body.half_axis)
    dx, dy = (Q(b.xyz[j] - a.xyz[j], b.t - a.t) for j in range(2))
    p = dx*dx + dy*dy - rate*rate
    q = x*dx + y*dy + radius*rate
    c = x*x + y*y + z*z - radius*radius
    candidates = [Q(0), limit]
    if p > 0 and 0 < -q / p < limit:
        candidates.append(-q / p)
    for dt in sorted(candidates):
        if (p*dt + 2*q)*dt + c < 0 and radius > rate*dt:
            return a.t + dt
    return None


def merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if hi < lo:
            raise ValueError("reversed time interval")
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return tuple(out)


@dataclass(frozen=True)
class Proof:
    decision: Decision
    reason: str
    windows: tuple[tuple[str, Q, Q], ...]
    witnesses: tuple[tuple[str, Q], ...]
    covered: tuple[Interval, ...]
    unused: tuple[tuple[str, str], ...]
    conflicts: tuple[tuple[str, ...], ...]


def verify(motion: Movement, records: tuple[Evidence, ...], *, now: int,
           body: Body = Body(), whole_horizon: bool = False) -> Proof:
    """Read a snapshot without executing a candidate or mutating its memory."""
    integer(now)
    if motion.knots[0].t != now:
        raise ValueError("verify from this decision instant, including all waiting")
    if type(whole_horizon) is not bool:
        raise ValueError("non-boolean comparison mode")
    records = tuple(records)
    unused, active, seen = [], [], set()
    for record in records:
        reason = applicable(record, now)
        if record.key in seen:
            raise ValueError("duplicate physical source key")
        seen.add(record.key)
        if reason == "active":
            active.append(record)
        else:
            unused.append((record.key, reason))
    active.sort(key=lambda record: record.key)
    end = motion.knots[-1].t
    worst_at = end if whole_horizon else None
    walls = [r for r in active if isinstance(r, Surface)]
    clear = [r for r in active if isinstance(r, ClearBox)]
    conflict = list(contradictions([r for r in records if isinstance(r, Surface)],
                                   [r for r in records if isinstance(r, ClearBox)]))
    windows, hits = [], []
    for a, b in motion.segments():
        for free in clear:
            interval = _interval(free, a, b, body, worst_at)
            if interval is not None:
                windows.append((free.key, *interval))
        for surface in walls:
            time = _witness(surface, a, b, body, worst_at)
            if time is not None:
                hits.append((surface.key, time))
    covered = merge((lo, hi) for _, lo, hi in windows)
    full = covered == ((now, end),)
    if conflict or (hits and full):
        decision, reason = "UNKNOWN", "conflict"
    elif hits:
        decision, reason = "REJECT", "strict_witness"
    elif full:
        decision, reason = "PASS", "complete_sweep"
    elif not covered or covered[0][0] > now:
        decision, reason = "UNKNOWN", "unproved_start"
    else:
        decision, reason = "UNKNOWN", "incomplete_sweep"
    return Proof(decision, reason, tuple(windows), tuple(hits), covered,
                 tuple(sorted(unused)), tuple(conflict))
