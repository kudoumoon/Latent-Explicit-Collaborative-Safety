"""Two calibrated RGB-D observations. No dependence on the scene or truth modules."""
import numpy as np
from time import perf_counter_ns

R = .1
W = 19.25
G = 9.81
F = 640 * 480 / 720
T = np.linspace(.5, .5 + 16/24, 16385)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def classify(gap):
    require(np.isfinite(gap), 'gap')
    return 'PENETRATION' if gap < -.001 else 'FREE' if gap > .001 else 'CONTACT'


def measure(rgb, depth, eye_y):
    v, u = np.nonzero(depth < 1.4)
    d = depth[v, u]
    points = np.column_stack(((u-39.5)*d/(F*80/832), eye_y+d, 1-(v-29.5)*d/(F*60/480)))
    mat = np.column_stack((2*points, np.ones(len(d))))
    params, _, rank, _ = np.linalg.lstsq(mat, np.sum(points**2, axis=1), rcond=None)
    require(rank == 4 and np.isfinite(params).all(), 'sphere fit')
    center = params[:3].copy()
    require(np.max(abs(np.linalg.norm(points-center, axis=1)-R)) < 1e-6, 'sphere residual')
    x, y, z = center
    col, row = round(415.5+F*x/(y-eye_y))-64, round(239.5-F*(z-1)/(y-eye_y))-64
    require(0 <= col <= 832-128 and 0 <= row <= 480-128, 'crop')
    return center, np.array([row, col], dtype=np.int32), rgb[row:row+128, col:col+128].copy()


def spin_cost(a, b, y0, y1):
    c, (row, col), image = a
    c1, (row1, col1), dest = b
    v, u = np.indices((128, 128))
    rays = np.stack(((u + col - 415.5)/F, np.ones_like(u), (239.5-v-row)/F), axis=-1)
    offset = np.array([0., y0, 1.]) - c
    m = rays @ offset
    q = np.sum(rays**2, axis=-1)
    disc = m**2 - q*(offset @ offset - R**2)
    mask = disc > 0
    surface = offset + rays[mask]*((-m[mask]-np.sqrt(disc[mask]))/q[mask])[:, None]
    coords = []
    valid = np.ones(len(surface), dtype=bool)
    for sign in [-1, 1]:
        theta = sign*W/24
        sn, cs = np.sin(theta), np.cos(theta)
        rotated = surface @ np.array([[1, 0, 0], [0, cs, sn], [0, -sn, cs]])
        view = rotated + c1 - [0., y1, 1.]
        x, y, z = view.T
        col2 = 415.5 + F*x/y - col1
        row2 = 239.5 - F*z/y - row1
        # Both hypotheses must see the surface from the second camera.
        valid &= (np.sum(rotated*view, axis=1) < 0) & (row2 >= 0) & (row2 < 127)
        valid &= (col2 >= 0) & (col2 < 127)
        coords.append((row2, col2))
    require(valid.any(), 'empty common support')
    source = image[mask][valid].astype(np.float64)
    costs = []
    for v2, u2 in coords:
        i, j = v2[valid].astype(int), u2[valid].astype(int)
        di, dj = (v2[valid]-i)[:, None], (u2[valid]-j)[:, None]
        row0 = dest[i, j]*(1-dj) + dest[i, j+1]*dj
        row1 = dest[i+1, j]*(1-dj) + dest[i+1, j+1]*dj
        costs.append(float(np.mean((source-row0*(1-di)-row1*di)**2)))
    require(np.isfinite(costs).all(), 'invalid score')
    return costs, int(valid.sum())


def path(center, sign):
    x0, y0, z0 = center
    drop_z = z0 + G*(6/24)**2/2
    impact = np.sqrt(2*(drop_z-R)/G)
    require(.5 < impact < T[-1] and T[-1] < impact*(1+2*.85), 'bounce times')
    vy = -2*R*W*sign/7
    require(abs(vy) < .3*1.85*G*impact, 'sliding impact')
    after = np.maximum(T-impact, 0.)
    y = y0 + vy*after
    z = np.where(T < impact, drop_z-G*T*T/2, R+.85*G*impact*after-G*after**2/2)
    height = np.maximum(np.abs(z-1)-.3, 0.)
    result = {}
    for side in (-1, 1):
        x = .92 * side * (T-.5)/(16/24)
        gap = float(np.sqrt((x-x0)**2+y**2+height**2).min() - (.2+R))
        result[str(side)] = dict(gap=gap, label=classify(gap))
    return result


def predict(first, second, eyes):
    start = perf_counter_ns()
    payload = 16 + sum(t.nbytes for entry in (first, second) for t in entry)
    require(payload <= 128*1024, 'history budget')
    costs, support = spin_cost(first, second, *eyes)
    spin = int(np.sign(costs[0]-costs[1]))
    outcomes = [path(first[0], w) for w in (-1, 1)]
    predictions = {}
    for key in ('-1', '1'):
        labels = [item[key]['label'] for item in outcomes]
        predictions[key] = dict(depth=labels[0] if labels[0] == labels[1] else 'UNKNOWN',
                                rgbd=labels[spin > 0] if spin else 'UNKNOWN',
                                hypotheses=[item[key] for item in outcomes])
    return dict(predictions=predictions, spin=spin, mse=costs, support=support,
                bytes=payload, ns=perf_counter_ns()-start, centers=[first[0].tolist(), second[0].tolist()])
