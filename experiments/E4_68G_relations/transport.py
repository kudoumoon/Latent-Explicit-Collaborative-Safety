"""Frozen local HY correspondence at decision 48. Offline checks live below paired()."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F


TAPS = (0, 24, 36, 44, 48)
REF = (4, 4, 4, 4, 2)
N = 30 * 52
RADIUS = 3
KEEP = 4
TEMPERATURE = .07
NULL_COSINE = .30
LOG_DEPTH_SCALE = .25


def _require(condition, name):
    if not condition:
        raise ValueError(name)


def _neighbors(height, width, device):
    ids = torch.arange(height * width, device=device)
    x, y = ids % width, ids // width
    delta = torch.arange(-RADIUS, RADIUS + 1, device=device)
    dy, dx = torch.meshgrid(delta, delta, indexing='ij')
    u, v = x[:, None] + dx.flatten(), y[:, None] + dy.flatten()
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    # The temporary gather is masked before either normalization.
    return torch.where(inside, v * width + u, 0), inside


def _one_history(h, depth, valid, neighbors, inside):
    """Compute both directions on the same edges, with one null option per endpoint."""
    _, n, channels = h.shape
    h = h.reshape(5, n, 3, channels // 3)
    h = F.normalize(h - h.mean(1, keepdim=True), dim=-1).flatten(2)
    # Dense matrix product avoids copying 49 full HY vectors per query.
    cosine = (h[:4].flatten(0, 1) @ h[4].T).view(4, n, n) / 3
    log_z = torch.where(valid, depth, 1.).log()
    src = torch.arange(n, device=h.device)[:, None]
    backward = torch.arange(neighbors.shape[-1] - 1, -1, -1, device=h.device)
    ok = inside & valid[:4, :, None] & valid[4, neighbors]
    dz = (log_z[:4, :, None] - log_z[4, neighbors]).abs()
    logits = (cosine[:, src, neighbors] - NULL_COSINE) / TEMPERATURE - dz / LOG_DEPTH_SCALE
    odds = logits.masked_fill(~ok, -torch.inf).exp()
    reverse = odds[:, neighbors, backward].masked_fill(~inside, 0.)
    # A weak or ambiguous link loses mass. Never renormalize away abstention.
    forward_p = odds / (1 + odds.sum(-1, keepdim=True))
    reverse_p = reverse / (1 + reverse.sum(-1, keepdim=True))
    weights = forward_p * reverse_p[:, neighbors, backward]
    weights = weights.masked_fill(odds <= 1., 0.)
    reverse_36 = weights[2, neighbors, backward].masked_fill(~inside, 0.)
    weights = torch.cat((weights, reverse_36[None]))
    rank = weights.argsort(dim=-1, descending=True, stable=True)[..., :KEEP]
    weight = weights.gather(-1, rank)
    index = neighbors.expand(5, -1, -1).gather(-1, rank)
    return index.masked_fill(weight == 0, -1).int(), weight


@torch.no_grad()
def build_transport(bank, z, valid):
    """Input as in E4.68-F hidden() and arrays(). Return two [B,5,1560,4] tensors."""
    b = bank.size(0)
    _require(bank.shape == (b, 5, N, 6144) and bank.dtype == torch.float32, 'HY bank')
    _require(z.shape == valid.shape == (b, 49, 30, 52) and valid.dtype == torch.bool
             and z.dtype == torch.float32 and bank.device == z.device == valid.device, 'centres')
    neighbors, inside = _neighbors(30, 52, bank.device)
    mask = valid[:, TAPS].flatten(2)
    depth = z[:, TAPS].flatten(2)
    _require((~mask | (torch.isfinite(depth) & (depth > 0))).all(), 'invalid valid depth')
    pairs = []
    for h, d, m in zip(bank, depth, mask, strict=True):
        _require(torch.isfinite(h).all(), 'nonfinite HY')
        pairs.append(_one_history(h, d, m, neighbors, inside))
    indices, weights = zip(*pairs)
    return torch.stack(indices), torch.stack(weights)


def paired(h, index=None, weight=None):
    """Projected h [B,5,N,C]. No indices reproduces F's unmasked same-address control."""
    b, slots, n, channels = h.shape
    _require(slots == 5 and ((index is None) == (weight is None)), 'pair arguments')
    if index is None:
        ref = h[:, REF]
        return (h + ref) * .5, ref - h, torch.ones_like(h[..., :1])
    _require(index.shape == weight.shape == (b, 5, n, KEEP) and index.dtype == torch.int32
             and weight.dtype == torch.float32, 'transport tensors')
    # Gather only from the reference slot. -1 addresses an extra constant zero,
    # never a real point, even for a fully rejected row.
    ref = h[:, REF].reshape(b * slots, n, channels)
    padded = F.pad(ref, (0, 0, 1, 0))
    addr = index.long().view(b * slots, n * KEEP, 1) + 1
    values = padded.gather(1, addr.expand(-1, -1, channels)).view(b, slots, n, KEEP, channels)
    mass = weight.sum(-1, keepdim=True)
    diff = ((values - h.unsqueeze(-2)) * weight.unsqueeze(-1)).sum(-2)
    return h + .5 * diff, diff, mass


# Everything below this line is offline scoring, with no path back to build_transport.
def _project(slot, index, weight, k, camera, link, active, depth, valid, answer=None):
    """Reproject visible active centre samples and count independently verified target blocks."""
    src, dst = TAPS[slot], TAPS[REF[slot]]
    cy, cx = np.nonzero((active[src] & valid[src])[6::12, 6::12])
    y, x = 12 * cy + 6, 12 * cx + 6
    source = cy * 52 + cx
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
    points = rays * depth[src, y, x, None]
    transform = np.linalg.solve(camera[dst], link[dst]) @ np.linalg.solve(link[src], camera[src])
    p = points @ transform[:3, :3].T + transform[:3, 3]
    uv = p @ k.T
    _require(np.isfinite(uv).all(), 'physical projection')
    u, v = np.rint(uv[:, :2] / np.where(uv[:, 2:] > 0, uv[:, 2:], 1)).astype(int).T
    inside = (p[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < 624) & (v < 360)
    j = np.flatnonzero(inside)
    measured = np.zeros(len(x), bool)
    measured[j] = valid[dst, v[j], u[j]]
    j = np.flatnonzero(measured)
    z = depth[dst, v[j], u[j]]
    obs = np.column_stack((u[j], v[j], np.ones(len(j)))) @ np.linalg.inv(k).T * z[:, None]
    verified = np.zeros(len(x), bool)
    verified[j] = (active[dst, v[j], u[j]] & (np.abs(z - p[j, 2]) <= .005)
                   & (np.linalg.norm(obs - p[j], axis=1) <= .010))
    if answer is not None:
        answer[source[verified]] = v[verified] // 12 * 52 + u[verified] // 12
    same = (u // 12 == cx) & (v // 12 == cy)
    local = np.maximum(np.abs(u // 12 - cx), np.abs(v // 12 - cy)) <= RADIUS
    strata = dict(outside=~inside, missing=inside & ~measured, unverified=measured & ~verified,
                  same=verified & same, moved_local=verified & local & ~same, moved_far=verified & ~local)
    addr, mass = index[source], weight[source]
    hit = (addr == (v // 12 * 52 + u // 12)[:, None]) & (mass > 0)
    counts = {}
    for name, mask in strata.items():
        item = dict(n=int(mask.sum()), rejected=int((mask & (mass[:, 0] == 0)).sum()),
                    retained_mass=float(mass[mask].sum(dtype=np.float64)))
        if name in ('same', 'moved_local', 'moved_far'):
            item.update(same_address=int((mask & same).sum()), top1=int(hit[mask, 0].sum()),
                        top4=int(hit[mask].any(1).sum()),
                        true_mass=float((mass[mask] * hit[mask]).sum(dtype=np.float64)))
        counts[name] = item
    return counts


def _score_file(root, transport, out, *, collect=False):
    from experiments.E4_68F_relations.targets import Pack
    from experiments.E4_68F_relations.learn import sha
    from hashlib import sha256

    # Freeze the same ordering as F.prepare without importing the HY capture stack.
    order = '8ed2ffef422b99c2bc444781fa64a89512279e07f64c64bed3dc87149d6f23bf'
    receipt = json.loads((transport.parent / 'done.json').read_bytes())
    _require(sha(transport) == receipt['transport'], 'transport digest')

    def load(path, key=None):
        with pack.member(path) as stream:
            if key is None:
                return np.load(stream, allow_pickle=False)
            with np.load(stream, allow_pickle=False) as arrays:
                return arrays[key]

    with np.load(transport, allow_pickle=False) as archive:
        index, weight = archive['index'], archive['weight']
    _require(index.shape == weight.shape == (39, 5, N, KEEP) and index.dtype == np.int32
             and weight.dtype == np.float32 and np.isfinite(weight).all()
             and (weight >= 0).all() and (weight.sum(-1) <= 1.000001).all()
             and (np.diff(weight, axis=-1) <= 0).all() and np.array_equal(index == -1, weight == 0)
             and (index >= -1).all() and (index < N).all(), 'transport archive')
    src = np.arange(N)[:, None]
    distance = np.maximum(abs(index // 52 - src // 52), abs(index % 52 - src % 52))
    _require(((distance <= RADIUS) | (index == -1)).all(), 'nonlocal address')
    ordered = np.sort(index, axis=-1)
    _require(((ordered[..., 1:] < 0) | (np.diff(ordered, axis=-1) != 0)).all(), 'duplicate edge')
    pack = Pack(root)
    roster = [(f'Sample_{i:06d}/', row) for i in range(1, 14)
              for row in pack.read(f'Sample_{i:06d}/metadata/lineage.json')['histories']]
    keys = [r['history_key'] for _, r in roster]
    _require(len(roster) == 39 and sha256('\n'.join(keys).encode()).hexdigest() == order, 'history order')
    rows, sums = [], {}
    targets = np.full((39, 5, N), -1, np.int32) if collect else None
    for h, (base, r) in enumerate(roster):
        _require(r['split'] == 'train' and r['family'] == 'F3' and r['query_frame'] == 48, 'scope')
        directory = base + r['observation_path'].rstrip('/') + '/'
        k = np.asarray(pack.read(directory + 'calibration.json')['K_rgb'])
        depth = load(directory + 'depth/frames.npy')
        valid = load(directory + 'valid_mask/frames.npy')
        prefix, suffix = base + 'scoring/', '/' + keys[h] + '.npz'
        camera = load(prefix + 'object_poses' + suffix, 'sensor_world')
        active_id = load(prefix + 'object_poses' + suffix, 'active_id').item()
        link = load(prefix + 'part_poses' + suffix, 'link_world')
        active = load(prefix + 'instance_masks' + suffix, 'instance') == active_id
        _require(active.shape == depth.shape == valid.shape == (49, 360, 624)
                 and valid.dtype == bool and np.isfinite(depth[valid]).all()
                 and (depth[valid] > 0).all(), 'observed depth')
        for slot, frame in enumerate(TAPS):
            counts = _project(slot, index[h, slot], weight[h, slot], k, camera, link, active, depth, valid,
                              None if not collect else targets[h, slot])
            rows.append(dict(history=h, frame=frame, reference=TAPS[REF[slot]], strata=counts))
            for name, stats in counts.items():
                total = sums.setdefault(name, {})
                for label, value in stats.items():
                    total[label] = total.get(label, 0) + value
    with (out / 'rows.json').open('x') as stream:
        json.dump(rows, stream, allow_nan=False)
    result = dict(rows=sha(out / 'rows.json'), transport=sha(transport), histories=39, strata=sums,
                  decisions=int(index[..., 0].size), rejected=int((index[..., 0] == -1).sum()))
    if collect:
        _require((targets >= 0).sum() == 19230, 'G1 verified support')
        with (out / 'truth.npz').open('xb') as fp:
            np.savez(fp, labels=targets)
        result['labels'] = sha(out / 'truth.npz')
    with (out / 'done.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[4] == 'collect':
        _score_file(*map(Path, sys.argv[1:4]), collect=True)
    else:
        _score_file(*map(Path, sys.argv[1:]))
