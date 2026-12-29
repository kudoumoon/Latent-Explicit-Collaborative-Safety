"""C0. Calibrated, visibility-checked two-view correspondences, no HY scores."""
import numpy as np

G = 15 * 26


def centres(index):
    return (np.stack((index % 26, index // 26), -1) + .5) * 32


def score(a, b, h):
    u = np.column_stack((centres(a), np.ones(len(a)))) @ h.T
    if not (u[:, 2] > 0).all():
        raise ValueError('nonpositive homography depth')
    distances = np.linalg.norm(u[:, :2] / u[:, 2:] - centres(b), axis=1)
    cross = np.linalg.norm(u[:, :2] / u[:, 2:] - centres(b[::-1]), axis=1)
    return float(cross.sum() - distances.sum())


def frames(x, edge, ticks):
    """Map HY pixel centres to nearest observed RGB-D samples. No depth filling."""
    k = x['K_rgb'].astype(float)
    yy, xx = np.indices((480, 832))
    uv = np.column_stack((xx.ravel(), yy.ravel()))
    raw = np.floor((uv + .5 - edge[:2, 2]) / edge.diagonal()[:2]).astype(int)
    ray = np.column_stack(((raw-k[:2, 2])/k.diagonal()[:2], np.ones(len(raw))))
    grid = uv[:, 0] // 32 + uv[:, 1] // 32 * 26
    data = {}
    for t in ticks:
        z = x['depth_m'][t, raw[:, 1], raw[:, 0]].astype(float)
        mask = z > 0
        data[t] = (ray[mask]*z[mask, None], grid[mask], raw[mask])
    return data


def project(x, edge, a, b, points, uv):
    """Classify all source samples before cell pooling. Axial depth in metres."""
    T = np.linalg.inv(x['camera_cv'][b].astype(float)) @ x['camera_cv'][a]
    k = x['K_rgb'].astype(float)
    xyz = points @ T[:3, :3].T + T[:3, 3]
    front = xyz[:, 2] > 1e-7
    dest = np.full(len(xyz), -1, dtype=np.int32)
    ids = np.nonzero(front)[0]
    pix = xyz[ids, :2]/xyz[ids, 2:] * k.diagonal()[:2] + k[:2, 2]
    raw = np.floor(pix + .5).astype(int)
    loc = (raw + .5)*edge.diagonal()[:2] + edge[:2, 2]
    inside = ((loc >= 0) & (loc < (832, 480))).all(1)
    ids, raw, loc = ids[inside], raw[inside], loc[inside]
    d = x['depth_m'][b, raw[:, 1], raw[:, 0]].astype(float)
    err = d - xyz[ids, 2]
    tol = np.maximum(.02, .01 * xyz[ids, 2])
    dest[ids] = np.where(d == 0, -2, np.where(err < -tol, -3, -4))
    use = (d > 0) & (abs(err) <= tol)
    ids, raw, loc, d = ids[use], raw[use], loc[use], d[use]
    back = np.column_stack(((raw-k[:2, 2])/k.diagonal()[:2]*d[:, None], d))
    back = (back - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T
    pos = back[:, 2] > 1e-7
    ids, back, loc = ids[pos], back[pos], loc[pos]
    coord = back[:, :2]/back[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    good = np.linalg.norm((coord-uv[ids])*edge.diagonal()[:2], axis=1) <= 2
    c = (loc[good] // 32).astype(int)
    dest[ids[good]] = c[:, 0] + 26*c[:, 1]
    return dest


def action_classes(points, grid, world, move):
    """Offline only. Direct measured support on the added capsule sweep."""
    p = points @ world[:3, :3].T + world[:3, 3]
    axial = np.maximum(abs(p[:, 2])-.30, 0)**2
    start = (p[:, :2]**2).sum(1) + axial
    alpha = np.clip(p[:, :2] @ move / (move @ move), 0, 1)
    dist = ((p[:, :2]-alpha[:, None]*move)**2).sum(1)+axial
    hit = (start > .205**2) & (dist < .195**2)
    edge = (start > .205**2) & (dist >= .195**2) & (dist <= .205**2)
    bins = lambda a: np.bincount(grid[a], minlength=G)
    result = np.full(G, 'near', dtype='<U8')
    result[bins(dist < .30**2) == 0] = 'far'
    result[bins(edge) > 0] = 'boundary'
    result[bins(hit) > 0] = 'sweep'
    result[bins(start > 0) < 512] = 'unknown'
    return result.tolist()


def mapping(grid, target, supported):
    keep = (target >= 0) & supported
    count = np.bincount(grid, minlength=G)
    matrix = np.bincount(grid[keep]*G + target[keep], minlength=G*G).reshape(G, G)
    result = matrix.argmax(1)
    result[(count < 512) | (matrix.max(1)*5 < 3*count)] = -1
    return result


def all_pairs(a, b):
    i, j = np.triu_indices(len(a), 1)
    keep = np.ones(len(i), bool)
    for cells in (a, b):
        u, v = cells[i], cells[j]
        keep &= (abs(u%26-v%26) >= 2) | (abs(u//26-v//26) >= 2)
    eligible = np.flatnonzero(keep)
    return np.column_stack((i[eligible], j[eligible]))


def sample_pairs(a, b, rng):
    pairs = all_pairs(a, b)
    return pairs[rng.choice(len(pairs), min(64, len(pairs)), replace=False)], len(pairs)


def difficulty(a, b, h):
    ix = all_pairs(a, b)
    if not len(ix):
        return 0
    def margins(i, j, H):
        p = np.column_stack((centres(i), np.ones(len(i)))) @ H.T
        if np.any(p[:, 2] <= 0):
            raise ValueError('nonpositive homography depth')
        u, v = (p[:, :2]/p[:, 2:])[ix], centres(j)[ix]
        return (np.linalg.norm(u-v[:, ::-1], axis=2).sum(1)
                - np.linalg.norm(u-v, axis=2).sum(1))
    pos = margins(a, b, np.eye(3))
    rot = margins(a, b, h) + margins(b, a, np.linalg.inv(h))
    return int(((pos <= 0) & (rot <= 0)).sum())


def geometry(x, edge, native, world_move):
    n = len(x['rgb'])
    left = [4, 8, 12]
    right = [n-13+i for i in left]
    data = frames(x, edge, left+right)
    support, actions = {}, {}
    for t, (pts, grid, uv) in data.items():
        support[t] = np.zeros(len(pts), bool)
        for other in range(t-1, t-4, -1):
            pending = ~support[t]
            support[t][pending] = project(x, edge, t, other, pts[pending], uv[pending]) >= 0
        if world_move is not None:
            world, move = world_move
            actions[t] = action_classes(pts, grid, world[t], move)
    rows = []
    for t in left:
        for u in right:
            maps, stat = [], []
            for a, b in [(t, u), (u, t)]:
                pts, grid, uv = data[a]
                dst = project(x, edge, a, b, pts, uv)
                stat.append([len(grid), int(support[a].sum())] +
                            [int((dst == -k).sum()) for k in range(1, 5)] +
                            [int((dst >= 0).sum())])
                maps.append(mapping(grid, dst, support[a]))
            a = np.flatnonzero((maps[0] >= 0) & (maps[1][maps[0]] == np.arange(G)))
            b = maps[0][a]
            rel = np.linalg.inv(x['camera_cv'][u].astype(float)) @ x['camera_cv'][t]
            h = native @ rel[:3, :3] @ np.linalg.inv(native)
            rng = np.random.default_rng([453, t, u])
            choices, total = sample_pairs(a, b, rng)
            pairs = []
            for ix in choices:
                i, j = a[ix], b[ix]
                d_pos = score(i, j, np.eye(3))
                d_rot = score(i, j, h)
                d_rev = score(j, i, np.linalg.inv(h))
                act = [[actions[k][c] for c in cells] for k, cells in
                       ((t, i), (u, j))] if actions else None
                pairs.append([i.tolist(), j.tolist(), d_pos, d_rot, d_rev, act])
            angle = float(np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3])-1)/2, -1, 1))))
            rows.append(dict(t=t, u=u, all_hard=difficulty(a, b, h), stats=stat, matches=len(a), eligible=total,
                             metres=float(np.linalg.norm(rel[:3, 3])), degrees=angle, pairs=pairs))
    return rows
