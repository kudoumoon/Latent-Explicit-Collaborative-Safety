"""Bounded C18 observation ledger. Conditional time intervals, no action policy."""
from collections import deque
from dataclasses import dataclass
from math import isfinite, isqrt, ulp

from .spatial import Body, EPS


def _number(value):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError("expected finite nonnegative value")
    return value


def _xyz(values):
    point = tuple(map(float, values))
    if len(point) != 3 or not all(map(isfinite, point)):
        raise ValueError("expected finite world xyz")
    return point


def _tag(value):
    if type(value) is not str or not value.strip() or len(value) > 128:
        raise ValueError("expected short provenance identifier")
    return value


@dataclass(frozen=True)
class Movement:
    start: tuple
    end: tuple
    duration_s: float

    def __post_init__(self):
        object.__setattr__(self, "start", _xyz(self.start))
        object.__setattr__(self, "end", _xyz(self.end))
        object.__setattr__(self, "duration_s", _number(self.duration_s))
        if self.start[2] != self.end[2] or self.duration_s == 0:
            raise ValueError("horizontal linear movement over positive duration required")


@dataclass(frozen=True)
class _Record:
    source: str
    observed_s: float
    xyz: tuple
    speed_mps: float | None
    assumption: bool  # point persists, or no obstacle births for free ball
    error_m: float
    radius_m: float | None  # None denotes an occupied point


@dataclass(frozen=True)
class Retirement:
    key: str
    source: str
    observed_s: float
    retired_s: float
    reason: str
    retired_by: str


@dataclass(frozen=True)
class Support:
    key: str
    source: str
    observed_s: float
    guaranteed: tuple | None = None
    potential: tuple | None = None
    free: tuple | None = None


def _window(x, y, z, dx, dy, r, dr, duration, *, outer=False):
    """Solve norm((x,y,z) + s*(dx,dy,0)) < r + dr*s, 0 <= s <= 1.

    All spatial arguments use identical integer units. Return seconds on a
    grid of ulp(duration). Round inward for proofs and outward for review.
    """
    if max(r, r + dr) <= 0:
        return None
    a = dx*dx + dy*dy - dr*dr
    b = x*dx + y*dy - r*dr
    c = x*x + y*y + z*z - r*r
    tick = ulp(duration)
    n = int(duration / tick)
    lo, hi = 0, n

    def lower(p, q):
        return p // q if outer else -(-p // q)

    def upper(p, q):
        return -lower(-p, q)

    if a == 0:
        if b == 0:
            return (0., duration) if c < 0 else None
        if b*dr >= 0:  # negative half-line is on the negative-radius sheet
            return None
        if b > 0:
            hi = upper(-c*n, 2*b)
        else:
            lo = lower(c*n, -2*b)
    else:
        d = b*b - a*c
        if a > 0 and (d <= 0 or r*a - dr*b <= 0):
            return None  # tangent, miss, or negative radius at vertex
        square = d*n*n
        root = isqrt(square)
        # With a<0 the positive-radius branch is outside the two roots.
        if outer == (a > 0) and root*root < square:
            root += 1
        if a > 0:
            lo = lower(-b*n - root, a)
            hi = upper(-b*n + root, a)
        elif dr > 0:
            lo = lower(b*n + root, -a)
        else:
            hi = upper(b*n - root, -a)
    lo, hi = max(0, lo), min(n, hi)
    return (lo*tick, hi*tick) if lo < hi else None


def _support(key, record, motion, decision):
    origin = key, record.source, record.observed_s
    ball = record.radius_m is not None
    if record.speed_mps is None:
        return Support(*origin, potential=None if ball else (0., motion.duration_s))
    # Binary64 inputs have power-of-two denominators. Multiplication of
    # speeds by times gives units of 1/scale**2. Avoid float cancellation
    # in the discriminant and keep a strict tangency out of the proofs.
    values = (*motion.start, *motion.end[:2], *record.xyz, Body.half,
              Body.radius - EPS, Body.radius + EPS, record.radius_m or 0.,
              record.error_m, record.speed_mps, decision, record.observed_s,
              motion.duration_s)
    ratios = [v.as_integer_ratio() for v in values]
    scale = max(q for _, q in ratios)
    (x, y, z, ex, ey, px, py, pz, half, strict, clear, radius,
     error, speed, now, then, duration) = (p*(scale//q) for p, q in ratios)
    height = abs(z - pz)
    vertical = height + half if ball else max(0, height - half)
    offsets = tuple(v*scale for v in (x-px, y-py, vertical, ex-x, ey-y))
    uncertainty = error*scale + speed*(now-then)
    growth = speed*duration
    inside = None
    if record.assumption:
        size = (radius - clear if ball else strict)*scale - uncertainty
        inside = _window(*offsets, size, -growth, motion.duration_s)
    if ball:
        return Support(*origin, free=inside)
    review = _window(*offsets, strict*scale + uncertainty, growth,
                     motion.duration_s, outer=True)
    return Support(*origin, guaranteed=inside, potential=review)


class Ledger:
    """Real writes only. Omission (missing or occluded) leaves a record unchanged."""

    def __init__(self, capacity, archive):
        if type(capacity) is not int or capacity < 1 or type(archive) is not int or archive < 0:
            raise ValueError("invalid record capacities")
        self._capacity = capacity
        self._retired = deque(maxlen=archive)
        self._live = {}
        self._latest = 0.

    @property
    def retired(self):
        return tuple(self._retired)

    def _time(self, seconds):
        seconds = _number(seconds)
        if seconds < self._latest:
            raise ValueError("ledger contains later observations")
        return seconds

    def _retire(self, key, when, reason, source):
        previous = self._live.pop(key)
        self._retired.append(Retirement(key, previous.source, previous.observed_s,
                                        when, reason, source))

    def invalidate(self, key, *, source, observed_s):
        """Caller must have measured a contradiction, not just lost visibility."""
        when = self._time(observed_s)
        self._retire(_tag(key), when, "contradiction", _tag(source))
        self._latest = when

    def _write(self, key, xyz, source, observed_s, speed, assumption, error, radius):
        key, source = _tag(key), _tag(source)
        when = self._time(observed_s)
        if type(assumption) is not bool:
            raise ValueError("explicit boolean assumption required")
        speed = None if speed is None else _number(speed)
        item = _Record(source, when, _xyz(xyz), speed, assumption, _number(error), radius)
        if key in self._live:
            self._retire(key, when, "remeasured", source)
        elif len(self._live) == self._capacity:
            self._retire(next(iter(self._live)), when, "capacity", source)
        self._live[key] = item
        self._latest = when

    def point(self, key, xyz, *, source, observed_s, speed_mps, persistent, error_m=0.):
        self._write(key, xyz, source, observed_s, speed_mps, persistent, error_m, None)

    def free_ball(self, key, xyz, radius_m, *, source, observed_s, speed_mps, no_birth):
        """Require verified empty volume and a bound covering all possible entrants."""
        radius = _number(radius_m)
        if radius == 0:
            raise ValueError("positive verified radius required")
        self._write(key, xyz, source, observed_s, speed_mps, no_birth, 0., radius)

    def query(self, motion, *, decision_s):
        """One immutable result per live record, including uninformative records."""
        when = self._time(decision_s)
        return tuple(_support(k, r, motion, when) for k, r in self._live.items())
