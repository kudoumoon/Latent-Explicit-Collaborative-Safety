"""LECS V4 research API. Metric world frame, Z up. Proofs never issue commands."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .directed import DirectedMemory
from .evidence_lifetime import Ledger, Movement, Support
from .spatial import Body, EPS


VERSION = "4.0.0-rc1"


@dataclass(frozen=True)
class Proof:
    """Decision on the requested sweep, not an actuator permission.

    PASS without contact can mean only 'non-penetrating'. wait_until_s is a
    certified next brake point, never authorization to finish the request.
    """
    request: str
    state: str
    reason: str
    contact: bool = False
    wait_until_s: float | None = None

    def __post_init__(self):
        if (not isinstance(self.request, str) or not self.request.strip()
                or self.state not in ("PASS", "REJECT", "UNKNOWN")
                or type(self.contact) is not bool or (self.contact and self.state != "PASS")
                or (self.wait_until_s is not None and
                    (self.state != "UNKNOWN" or not isfinite(self.wait_until_s)
                     or self.wait_until_s <= 0))):
            raise ValueError("invalid physical proof")


@dataclass(frozen=True)
class Assessment:
    proof: Proof
    motion: Movement
    decision_s: float
    supports: tuple[Support, ...]
    # Conservative closed gaps in strict empty-space support, relative seconds.
    # A zero-width pair means the join or endpoint is not established.
    gaps: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class _Ball:
    center: tuple
    radius: float
    speed: float | None
    observed: float

    def contains_end(self, xyz, decision, offset):
        # Ledger intervals guarantee their interiors. Check clipped endpoints
        # separately without rounding a tangent into empty space.
        f = Fraction
        age = f(decision) - f(self.observed) + f(offset)
        r = f(self.radius) - f(Body.radius + EPS) - f(self.speed)*age
        x, y, z = [abs(f(a)-f(b)) for a, b in zip(self.center, xyz, strict=True)]
        return r > 0 and x*x + y*y + (z+f(Body.half))**2 < r*r


def _gaps(motion, decision, rows, balls):
    spans = sorted(row.free for row in rows if row.free)
    end = motion.duration_s
    if not spans:
        return ((0., end),)
    gaps = []
    left, right = spans[0]
    if left or not any(balls[s.key].contains_end(motion.start, decision, 0.)
                       for s in rows if s.free and s.free[0] == 0):
        gaps.append((0., left))
    for a, b in spans[1:]:
        if a >= right:
            gaps.append((right, a))
        right = max(right, b)
    if right < end or not any(balls[s.key].contains_end(motion.end, decision, end)
                              for s in rows if s.free and s.free[1] == end):
        gaps.append((right, end))
    return tuple(gaps)


class SpatialMemoryV4:
    """Single-writer memory per world. Bounded surface and volume budgets.

    Supply observations in capture order, with nondecreasing release times.
    Keys identify physical records, not pixels reused across unrelated poses.
    The caller authenticates motion assumptions and any measured contradiction.
    """
    def __init__(self, *, surfaces=256, volumes=256, archive=64):
        self._surface = Ledger(surfaces, archive)
        self._volume = Ledger(volumes, archive)
        self._balls = {}
        self._limits = (surfaces, volumes)
        self._stamps = {}
        self._sampled = self._available = 0.
        self._camera = DirectedMemory("pose")
        self._pending_motion = False
        self._origin = None

    @property
    def retired(self):
        return self._surface.retired + self._volume.retired

    def _clock(self, sampled, available):
        if not (self._sampled <= sampled <= available and self._available <= available
                and isfinite(available)):
            raise ValueError("unordered capture or availability")

    def _remember(self, key, surface, source, sampled, available):
        stamps = self._stamps
        stamps.pop(key, None)
        stamps[key] = (surface, source, sampled)
        self._sampled, self._available = sampled, available
        if sum(s[0] == surface for s in stamps.values()) > self._limits[0 if surface else 1]:
            oldest = next(k for k, stamp in stamps.items() if stamp[0] == surface)
            del stamps[oldest]
            self._balls.pop(oldest, None)

    def _check(self, key, surface, sampled, available):
        self._clock(sampled, available)
        if key in self._stamps:
            kind, _, old = self._stamps[key]
            if surface != kind or sampled <= old:
                raise ValueError("ambiguous replacement")

    def surface(self, key, xyz, *, source, sampled, available, speed, persistent, error):
        """World-space point. Error includes pose, depth and projection uncertainty."""
        self._check(key, True, sampled, available)
        self._surface.point(key, xyz, source=source, observed_s=sampled,
                            speed_mps=speed, persistent=persistent, error_m=error)
        self._remember(key, True, source, sampled, available)

    def free_ball(self, key, xyz, radius, *, source, sampled, available, speed, no_birth):
        """Only independently verified inner balls. Radius already discounts error."""
        self._check(key, False, sampled, available)
        center = tuple(map(float, xyz))
        self._volume.free_ball(key, center, radius, source=source, observed_s=sampled,
                               speed_mps=speed, no_birth=no_birth)
        self._balls[key] = _Ball(center, float(radius), None if speed is None else float(speed),
                                 float(sampled))
        self._remember(key, False, source, sampled, available)

    def refute(self, key, *, previous_source, previous_time, source, sampled, available):
        """Retract exactly one version after observed contradiction, never on a miss."""
        self._clock(sampled, available)
        old = self._stamps.get(key)
        if not old or old[1:] != (previous_source, previous_time) or sampled <= old[2]:
            raise ValueError("stale contradiction")
        ledger = self._surface if old[0] else self._volume
        ledger.invalidate(key, source=source, observed_s=sampled)
        del self._stamps[key]
        self._balls.pop(key, None)
        self._sampled, self._available = sampled, available

    def observe(self, obs, heading, *, available, speed, persistent, world_error):
        """Use V3's directional sampler. Never elevate sampled free cells to balls."""
        self._clock(obs.seconds, available)
        if (not isfinite(world_error) or not 0 <= obs.error_m <= world_error
                or (speed is not None and not (isfinite(speed) and speed >= 0))
                or type(persistent) is not bool or type(obs.source) is not str
                or not obs.source.strip() or len(obs.source) > 128):
            raise ValueError("invalid camera bounds")
        if self._pending_motion:
            raise ValueError("confirm actual motion before next frame")
        # Reserve this namespace; each real observation has its own tick.
        prefix = f"frame/{obs.tick}/"
        if any(key.startswith(prefix) for key in self._stamps):
            raise ValueError("duplicate camera keys")
        event = self._camera.update(obs, heading)
        frame = self._camera.snapshot()
        added = 0
        for row in frame.surface:
            if row["t"] == obs.tick:
                self.surface(prefix + str(row["pixel"]), row["p"], source=obs.source,
                             sampled=obs.seconds, available=available, speed=speed,
                             persistent=persistent, error=world_error)
                added += 1
        self._origin = frame.origin
        self._pending_motion = True
        self._sampled, self._available = obs.seconds, available
        return dict(sampler_payload=event["payload"], added=added)

    def commit(self, action_id, executed):
        """Accept the trajectory that actually occurred, once per camera tick."""
        if not self._pending_motion:
            raise ValueError("no active frame")
        receipt = self._camera.commit(action_id, executed)
        self._origin = tuple(receipt["executed"][-1])
        self._pending_motion = False
        return receipt

    def query(self, request, motion: Movement, *, decision_s):
        """Read-only. A complete free proof must cover the start AND the end."""
        if (not isinstance(motion, Movement) or not isfinite(decision_s)
                or decision_s < self._available
                or (self._origin is not None and motion.start != self._origin)):
            raise ValueError("invalid candidate, origin or decision time")
        surfaces = self._surface.query(motion, decision_s=decision_s)
        volumes = self._volume.query(motion, decision_s=decision_s)
        gaps = _gaps(motion, decision_s, volumes, self._balls)
        hits = [s.guaranteed for s in surfaces if s.guaranteed]
        conflict = any(max(a, v.free[0]) < min(b, v.free[1])
                       for a, b in hits for v in volumes if v.free)
        if conflict:
            state, reason = "UNKNOWN", "contradiction"
        elif hits:
            state, reason = "REJECT", "penetration"
        elif not gaps:
            state, reason = "PASS", "continuous_clearance"
        else:
            state, reason = "UNKNOWN", "incomplete_coverage"
        return Assessment(Proof(request, state, reason), motion, decision_s, surfaces+volumes, gaps)
