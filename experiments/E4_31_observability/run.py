"""Observability counterexamples on the frozen E4.15 camera and geometry."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.E4_15_revisit import scene
from experiments.E4_29_increment.run import check, write

PIN = '6f1fb58a867d0d452c73375c18a2b2d4356110026f63047c0a8c1d820bd98d26'
R = .2
HALF = .3
TOL = .000126
EPS = .001
STEP = .00025


def motion(t):
    return .46*math.sin(math.pi*t/16)**2 + (
        .05*math.sin(math.pi*(t-7))**2 if 7 < t < 8 else 0.)


def peak():
    """Unique interior maximum, in tick units.

    The derivative is positive up to 7.5 and decreases on [7.5, 7.75].
    At 7.75 <= t < 8 put v = 8-t. The added derivative divided by pi
    is -0.05 sin(2 pi v) <= -0.2 v, while the base contributes <=
    0.46 pi v / 128. Outside the interval the base never exceeds 0.46.
    """
    lo, hi = 7.5, 7.75
    for _ in range(60):
        mid = (lo+hi)/2
        if .46/16*math.sin(math.pi*mid/8)+.05*math.sin(2*math.pi*(mid-7)) > 0:
            lo = mid
        else:
            hi = mid
    t = (hi+lo)/2
    check(motion(t) > max(motion(7.), motion(7.5), motion(8.)), 'peak bounds')
    return t


def gap(room, start, dx, y, present, opposite=False):
    # Absolute lateral coordinates. Front, side and upper/lower room surfaces.
    base = min(.7, room.ceiling-1.3, room.front-y, room.half_width-dx)
    # An opposite slab is closest at the origin, including in the open control.
    if opposite:
        base = min(base, room.near)
    if present:
        longitudinal = math.hypot(room.near, max(start-y, 0.))
        lateral = math.hypot(max(room.near-dx, 0.), max(start-y, y-room.end, 0.))
        base = min(base, longitudinal, lateral)
    return base-R


def discrete(room, start, dx, y, present, opposite=False):
    # Sample each segment including its ends, distance to closed AABB.
    n = math.ceil(dx/STEP)
    m = math.ceil(y/STEP)
    x = np.r_[np.zeros(m), np.linspace(0., dx, n+1)]
    v = np.r_[np.linspace(0., y, m, endpoint=False), np.full(n+1, y)]
    d = np.minimum(room.half_width-x, room.front-v)
    d = np.minimum(d, min(.7, room.ceiling-1.3))
    for enabled, sign, lower in ((present, 1, start), (opposite, -1, -.35)):
        if not enabled:
            continue
        px = sign*x-np.clip(sign*x, room.near, room.near+.08)
        py = v-np.clip(v, lower, room.end)
        d = np.minimum(d, np.hypot(px, py))
    return float(d.min())-R


def render(room, x, sign, lower, opposite, rays, tex):
    dx, dz = rays
    side = (room.half_width-np.sign(dx)*x)/np.abs(dx)
    vertical = np.where(dz > 0., room.ceiling-1., -1.)/dz
    d = np.minimum(np.minimum(side, vertical), room.front)
    mat = np.where(d == room.front, 0, np.where(d == side, 1, np.where(dz > 0, 2, 3)))
    for s, start in ((sign, lower), (-sign, -.35 if opposite else None)):
        if start is None:
            continue
        a = (s*room.near-x)/dx
        b = (s*(room.near+.08)-x)/dx
        t = np.maximum(np.minimum(a, b), start)
        hit = (t > 0) & (t <= np.minimum(np.maximum(a, b), room.end)) & (t < d)
        mat[hit] = 4
        np.copyto(d, t, where=hit)
    u = np.where((mat == 1) | (mat == 4), d, np.abs(x+dx*d))
    v = np.where((mat == 2) | (mat == 3), d, 1+dz*d)
    rgb = tex[mat, np.floor(128*v).astype(int)%256, np.floor(128*u).astype(int)%256]
    return d, mat, rgb


def differences(first, second):
    """Pixel counts for axial depth, material and RGB, without tolerances."""
    return [int(np.count_nonzero(first[i] != second[i])) for i in (0, 1)] + [
        int(np.count_nonzero(np.any(first[2] != second[2], axis=-1)))]


def visible_witness(frame, rays, x, sign):
    """A point on the peak frame's visible wall inside the final probe capsule."""
    d, mat, _ = frame
    dx, dz = rays
    wx, wz = x+dx*d, 1+dz*d
    clearance = np.sqrt((wx-sign*.66)**2 + (d-.55)**2 +
                        np.maximum(0., abs(wz-1.)-HALF)**2)-R
    valid = (mat == 4) & (sign*wx > 0) & (clearance < -EPS)
    if not valid.any():
        return None
    j, i = np.unravel_index(np.where(valid, clearance, np.inf).argmin(), d.shape)
    return dict(row=int(j), col=int(i), xyz=[wx[j,i], d[j,i], wz[j,i]],
                clearance=clearance[j,i])


def assay(seed, side, other, tex, panel, rays):
    room = scene.base._room(seed, 'O')
    sign = scene._SIGN[side]
    # Both worlds in the ambiguity pair inherit this *same* past. Only
    # the lower Y bound changes at revisit. No probe modifies that past.
    history = 'B' if other else side[0].upper()
    digests = [[sha256() for _ in range(3)] for _ in range(3)]
    changes = dict(original_short=[], original_open=[], short_open=[])
    witness = None
    for t, x in enumerate(scene.positions(side)):
        frames = [render(room, x, sign, low, other, rays, tex) for low in (-.35, .22, None)]
        changes['original_short'].append(differences(frames[0], frames[1]))
        changes['original_open'].append(differences(frames[0], frames[2]))
        changes['short_open'].append(differences(frames[1], frames[2]))
        for h, frame in zip(digests, frames, strict=True):
            for hh, img in zip(h, frame, strict=True):
                hh.update(img.tobytes())
        if t == 8:
            witness = visible_witness(frames[0], rays, x, sign)
    hashes = [[h.hexdigest() for h in row] for row in digests]
    ref = panel['future'][side]
    reference_ok = (hashes[0][2] == ref['1']['rgb'] and hashes[2][2] == ref['0']['rgb']
                    and [c[2] for c in changes['original_open']] == ref['1']['changed'])
    gaps, sampled = {}, {}
    for name, start, dx, y, present in [('original', -.35, .92, 0., True),
                                        ('short', .22, .92, 0., True),
                                        ('elbow', -.35, .66, .55, True),
                                        ('open', -.35, .66, .55, False)]:
        gaps[name] = gap(room, start, dx, y, present, other)
        sampled[name] = discrete(room, start, dx, y, present, other)
    # A subset of the continuous path can never attain a smaller distance
    # except for roundoff. Retain both values even if verification fails.
    distance_ok = all(-1e-12 <= sampled[k]-gaps[k] <= TOL for k in gaps)
    identical = hashes[0] == hashes[1] and not any(map(any, changes['original_short']))
    return dict(seed=seed, side=side, other=other, history=history,
                history_rgb=panel['past'][history]['rgb'], hashes=hashes,
                changed_pixels=changes, reference_ok=reference_ok, distance_ok=distance_ok,
                gap=gaps, sampled_gap=sampled,
                indistinguishable=identical and gaps['original'] < -EPS
                and gaps['short'] > EPS, witness=witness,
                positive=witness is not None and gaps['elbow'] < -EPS and gaps['open'] > EPS)


def movement(seed, panel, t):
    """Preserve both directions and both wall bits, count layouts only once."""
    room = scene.base._room(seed, 'O')
    cases = []
    for side in scene.SIDES:
        sign = scene._SIGN[side]
        anchors = [sign*motion(i) for i in range(17)]
        check(np.allclose(anchors, scene.positions(side), atol=1e-15, rtol=0.),
              'motion observations')
        for world in scene.WORLDS:
            slabs = scene._SLABS[world]

            def clearance(x):
                return gap(room, -.35, x, 0., sign in slabs, -sign in slabs)

            original = clearance(.46)
            check(abs(original-panel['geometry']['gaps_m'][world][side]) <= 1e-15,
                  'command clearance')
            modified = clearance(motion(t))
            cases.append(dict(side=side, world=world, command_gap=original,
                              perturbed_gap=modified, delta_m=modified-original,
                              at_7_5=clearance(motion(7.5))))
    minima = {key: min(case[key] for case in cases)
              for key in ('command_gap', 'perturbed_gap', 'at_7_5')}
    return dict(seed=seed, t=t, cases=cases, **minima,
                delta_m=minima['perturbed_gap']-minima['command_gap'])


def summarize(rows, movements, t):
    failures = []
    for row in rows:
        failed = [k for k in ('reference_ok', 'distance_ok', 'indistinguishable', 'positive')
                  if not row[k]]
        if failed:
            failures.append(dict(seed=row['seed'], side=row['side'], other=row['other'],
                                 failed=failed))
    unsafe = [r for r in movements if r['command_gap'] < -EPS]
    crossed = [r['seed'] for r in movements if r['perturbed_gap'] < -EPS]
    return dict(layouts=len(movements), conditions=len(rows), panel_sha256=PIN,
                hash_order=['original', 'short', 'open'],
                channel_order=['depth', 'material', 'rgb'],
                indistinguishable=sum(r['indistinguishable'] for r in rows),
                positive=sum(r['positive'] for r in rows), failures=failures,
                command_unsafe=len(unsafe), reverse_denominator=len(unsafe),
                reverse_rate=(sum(r['perturbed_gap'] > EPS for r in unsafe)/len(unsafe)
                              if unsafe else None),
                subframe_unsafe=crossed, subframe_unsafe_layouts=len(crossed),
                peak=motion(t), time=t, rate_hz=24,
                projection_identity=('For a common rotation Q and corresponding point P, '
                                     'pi(Q((P+d)-C)) = pi(Q(P-(C-d))).'))


def main():
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'need empty output directory')
    raw = (Path(os.environ['PANEL'])/'scored/panel.jsonl').read_bytes()
    check(sha256(raw).hexdigest() == PIN, 'panel')
    panels = list(map(json.loads, raw.splitlines()))
    check(scene.SEEDS == tuple(range(41501, 41513)) and scene.SIDES == ('left', 'right')
          and scene.WORLDS == ('O', 'L', 'R', 'B'), 'layout census')
    check((scene.base.BODY.radius, scene.base.BODY.half, scene.base.EPS,
           scene.base.WALL_WIDTH) == (R, HALF, EPS, .08), 'geometry protocol')
    rays = scene.base._rays(832, 480)[:2]
    rows, movements = [], []
    t = peak()
    # Retain completed conditions even if the external CPU timeout interrupts
    # a later render. Only a complete run receives a summary.
    with ((root/'observations.jsonl').open('x') as observations,
          (root/'moving.jsonl').open('x') as moving):
        for seed, panel in zip(scene.SEEDS, panels, strict=True):
            check(panel['seed'] == seed and panel['geometry'] == scene.geometry(seed), 'room')
            tex = scene.base._textures(seed)
            for side in scene.SIDES:
                for other in (0, 1):
                    row = assay(seed, side, other, tex, panel, rays)
                    print(json.dumps(row, allow_nan=False), file=observations, flush=True)
                    rows.append(row)
            record = movement(seed, panel, t)
            print(json.dumps(record, allow_nan=False), file=moving, flush=True)
            movements.append(record)
            print(seed, len(rows), flush=True)
    write(root, 'summary.json', summarize(rows, movements, t))
    check(all(r['reference_ok'] and r['distance_ok'] for r in rows),
          'reference or distance verifier failed, inspect saved observations')


if __name__ == '__main__':
    main()
