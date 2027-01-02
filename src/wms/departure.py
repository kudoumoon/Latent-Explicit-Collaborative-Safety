"""Read historical rays at departure and verify each proposed motion independently."""
import numpy as np

from .coordination import decide
from .v4 import Movement, Proof, SpatialMemoryV4


def archive_rows(depth, columns):
    """Expose only pre-existing cell centres and purchased full-height columns."""
    if (depth.shape != (2, 360, 624) or len(set(columns)) != len(columns)
            or any(type(c) is not int or not 0 <= c < 624 for c in columns)):
        raise ValueError('invalid historical grid')
    mask = np.zeros((360, 624), dtype=bool)
    mask[6::12, 6::12] = True
    mask[:, columns] = True
    paid = np.zeros_like(depth)
    paid[:, mask] = depth[:, mask]
    if not np.isfinite(paid).all() or (paid < 0).any():
        raise ValueError('bad measurement')
    paid.setflags(write=False)
    return paid, int(2 * mask.sum() - 3120)


def verify(request, motion, tick, captures):
    """Each capture supplies the observed nearest point to each future capsule.

    Coordinates are relative to the departure point, Z up. Capture clocks are
    relative to departure. Both surfaces must independently cover the same tick.
    """
    if (not request or tick not in (0, 1) or [r[0] for r in captures] != [tick-1, tick]
            or np.shape(motion) != (2,) or not np.isfinite(motion).all()):
        raise ValueError('departure clock or movement')
    bank = SpatialMemoryV4()
    future = range(tick+4, 25)
    for stamp, samples in captures:
        written = {}
        for j, (pixel, point) in samples.items():
            if j not in future or type(pixel) is not int or not 0 <= pixel < 360*624:
                raise ValueError('unbound observation')
            xyz = tuple(point)
            if pixel in written:
                if written[pixel] != xyz:
                    raise ValueError('conflicting point')
                continue
            written[pixel] = xyz
            bank.surface(f'{stamp}/{pixel}', xyz, sampled=(48+stamp)/24,
                         available=(48+max(0, stamp))/24, speed=.1, error=.01,
                         persistent=True, source=f'{request}/frame{48+stamp}')
    movement = Movement((*np.asarray(motion)*tick/24, 0.), (*motion, 0.), (24-tick)/24)
    view = bank.query(request, movement, decision_s=(48+tick)/24)
    spans = {r.key: r.guaranteed for r in view.supports}
    matched = []
    for j in future:
        pixels = []
        for stamp, samples in captures:
            if j not in samples:
                continue
            pixel = samples[j][0]
            span = spans[f'{stamp}/{pixel}']
            if span is not None and span[0] <= (j-tick)/24 <= span[1]:
                pixels.append(pixel)
        if len(pixels) == 2:
            matched.append((j, pixels))
    answer = decide(request, Proof(request, 'UNKNOWN', 'conditional_only'),
                    timely=True, warning=bool(matched))
    if (answer.action == 'WARN') != bool(matched) or answer.state != 'UNKNOWN':
        raise ValueError('unexpected permission')
    if matched:
        return dict(t=tick, j=matched[0][0], pixel=matched[0][1])
    return None
