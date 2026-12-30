"""I1. Offline forensic scorer. No return value from here is an inference input."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68C_future.f3 import fixed_probe, G
from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.score import TAPS, top_four
from experiments.E4_68F_relations.targets import Pack, indexed, dispatch_keys
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68G_relations.surface_risk import G4, TARGETS, REPLIES
from experiments.E4_68H5_update.recount import ACTIONS, rows


def capsule_sq(xyz, end):
    """Squared distance to swept vertical axis for a straight, horizontal action."""
    xy = xyz[:, :2]
    den = float(end @ end)
    t = np.clip(xy @ end / den, 0., 1.) if den > 0 else np.zeros(len(xy))
    return ((xy - t[:, None]*end)**2).sum(1) + np.maximum(abs(xyz[:, 2]-1.)-.3, 0.)**2


def scan(z, ids, active, camera, rays, origin, endpoints, selected, t):
    # Cull only through necessary conditions. A zero depth is never a point.
    available = np.flatnonzero(z.ravel() > 0)
    world = (rays[available]*z.ravel()[available, None] @ camera[:3, :3].T +
             camera[:3, 3]) @ G.T
    world[:, :2] -= origin
    keep = (abs(world[:, 2]-1.) < .5) & (
        (world[:, :2]**2).sum(1) < (np.linalg.norm(endpoints, axis=1).max()+.2)**2)
    world = world[keep]
    pixels = available[keep]
    result = []
    for end, choice in zip(endpoints, selected):
        eligible = ((world[:, :2] >= np.minimum(0., end)-.2) &
                    (world[:, :2] <= np.maximum(0., end)+.2)).all(1)
        d2 = capsule_sq(world[eligible], end)
        hit = pixels[eligible][d2 < .199**2]
        fixed = hit[ids.ravel()[hit] != active]
        y, x = np.divmod(fixed, 624)
        tiles = y//12*52 + x//12
        picked = choice[choice//1560 == TAPS.index(t)] % 1560 if t in TAPS else []
        result.append([len(hit), len(fixed), int(((y % 12 == 6) & (x % 12 == 6)).sum()),
                       int(np.isin(tiles, picked).sum())])
    return result


def roster(judged):
    table = rows(judged/'actions.csv', ACTIONS)
    f.check([(int(r['h']), int(r['a'])) for r in table] == list(np.ndindex(39, 34)), 'order')

    def col(k):
        return np.array([float(r[k]) for r in table]).reshape(39, 34)

    y = col('y') > 0
    stable = y.reshape(13, 3, 34).all(1).repeat(3, axis=0)
    target = stable & (col('kind') == 0) & (col('center') == 0) & (col('hit') == 0)
    focus = target & (col('measured') < .5)
    f.check(target.sum() == 146 and focus.sum() == 143 and
            all(np.array_equal(focus, target & (col(k) < .5)) for k in ('g4', 'free')),
            'H5 membership')
    return focus, col


def extract(pack, name, key=None):
    with pack.member(name) as fp:
        if key is None:
            return np.load(fp, allow_pickle=False)
        with np.load(fp, allow_pickle=False) as archive:
            return {k: archive[k] for k in key}


def history(pack, sample, hist, keys, h, chosen, physical, visibility, events, model):
    key = hist['history_key']
    obs = sample + hist['observation_path'] + '/'
    scoring = sample + 'scoring/'
    arrays = extract(pack, scoring+'object_poses/'+key+'.npz', ('sensor_world', 'active_id'))
    instance = extract(pack, scoring+'instance_masks/'+key+'.npz', ('instance',))['instance']
    k = np.asarray(pack.read(obs+'calibration.json')['K_rgb'])
    depth = extract(pack, obs+'depth/frames.npy')
    valid = extract(pack, obs+'valid_mask/frames.npy')
    f.check(depth.shape == instance.shape == valid.shape == (49, 360, 624)
            and np.array_equal(valid, depth > 0) and np.isfinite(depth).all()
            and (depth >= 0).all() and hist['split'] == 'train', 'pixels')
    pose, active = arrays['sensor_world'], int(arrays['active_id'])
    origin = np.asarray(model['start_xy_m'])
    f.check(model['body']['axis_z_m'] == [.7, 1.3] and model['body']['radius_m'] == .2
            and np.array_equal(model['G_habitat_to_physics'], G), 'capsule frame')
    y, x = np.indices((360, 624))
    rays = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ np.linalg.inv(k).T
    endpoints = np.array([physical[c]['delta_world_xy_m'] for c in keys])
    tape = np.array([scan(depth[t], instance[t], active, pose[t], rays, origin,
                          endpoints, chosen, t) for t in range(49)])
    for j, c in enumerate(keys):
        event, ref = events[c], visibility[c]
        f.check(ref['history_key'] == key and event['candidate_key'] == c and
                ref['representative_only'] and not ref['material_proved'], 'proxy')
        witness = event['fixed_witness']
        point = np.asarray(witness['point_physics_m']) @ G
        normal = np.asarray(witness['normal_to_body_hab'])
        probes = indexed(ref['observations'], 'frame')
        states = Counter(p['state'] for p in probes.values())
        tested = [fixed_probe(probes[t], point, normal, pose[t], k, depth[t],
                              instance[t], active) for t in range(49)]
        errors = [probes[t]['center_abs_dz_mm'] for t, ok in enumerate(tested) if ok is not None]
        f.check(len(tested) == len(probes) == 49 and True not in tested, 'gate')
        all_hit, nonactive, center, retrieved = tape[:, j].T
        yield dict(owner=event['first_touch_owner'], penetrating=event['events']['penetration']['owner'],
                   fixed_upper=physical[c]['fixed_gap_m'][1], active_upper=physical[c]['active_gap_m'][1],
                   projected=len(errors), min_dz_mm=min(errors, default=None),
                   within_depth=int(any(e <= 5 for e in errors)), states=dict(states),
                   support_all=int(all_hit.sum()), support_other=int(nonactive.sum()),
                   other_frames=int((nonactive > 0).sum()), other_end=int(nonactive[-1]),
                   other_center=int(center.sum()), other_taps=int(nonactive[list(TAPS)].sum()),
                   center_taps=int(center[list(TAPS)].sum()), retrieved=int(retrieved.sum()),
                   retrieved_ids=chosen[j].tolist()), tape[:, j]


def main(out, root, public, target, judge, mapped, labels):
    f.check([digest(p) for p in (public, target, mapped/'learned.npz', labels/'replies.npz')]
            == [PUBLIC, TARGETS, G4, REPLIES], 'pins')
    focus, col = roster(judge)
    pack = Pack(root)
    routes = f.requests(root)
    with np.load(mapped/'learned.npz') as model, np.load(labels/'replies.npz') as paid:
        proposals = top_four(model['site'])
        dense = paid['hit'].any(-1)
    output, frames = [], []
    for i in range(13):
        sample = f'Sample_{i+1:06d}/'
        hist = pack.read(sample+'metadata/lineage.json')['histories']
        requests = indexed(pack.read(sample+'actions/request.json')['requests'], 'history_key')

        def data(name):
            return indexed(pack.read(sample+'scoring/'+name+'.json')['rows'], 'candidate_key')

        physical, vis, events = map(data, ('physical_truth', 'fixed_visibility', 'collision'))
        all_keys = [c for req in requests.values() for c in dispatch_keys(req)]
        f.check(len(set(all_keys)) == len(all_keys) == 102 and
                set(all_keys) == set(events) == set(physical), 'candidate identity')
        model = pack.read(sample+'scoring/geometry/model.json')
        for branch, rec in enumerate(hist):
            h = 3*i + branch
            actions = np.flatnonzero(focus[h])
            if not len(actions):
                continue
            dispatch = dispatch_keys(requests[rec['history_key']])
            keys = [dispatch[a] for a in actions]
            f.check(routes[h][0] == (root/sample/rec['observation_path']).resolve(), 'lineage')
            stream = history(pack, sample, rec, keys, h, proposals[h, actions],
                             physical, vis, events, model)
            for a, (case, tape) in zip(actions, stream, strict=True):
                output.append(dict(h=h, a=int(a), all_tiles=int(dense[h, a]), **case,
                                   **{k: float(col(k)[h, a]) for k in ('g4', 'free', 'measured')}))
                frames.append(tape)
            print('finished', h, len(output), flush=True)
    f.check(len(output) == 143, 'examples')
    f.csv_write(out/'audit.csv', output)
    np.save(out/'counts.npy', np.stack(frames), allow_pickle=False)
    stats = Counter()
    for case in output:
        stats.update(case['states'])
    flags = ['projected', 'within_depth', 'all_tiles', 'support_all', 'support_other',
             'other_center', 'other_taps', 'other_frames', 'other_end', 'center_taps', 'retrieved']

    def reduce_set(group):
        return dict(n=len(group), **{k: sum(r[k] > 0 for r in group) for k in flags},
                    fixed_negative=sum(r['fixed_upper'] < -.001 for r in group),
                    active_negative=sum(r['active_upper'] < -.001 for r in group),
                    origin=dict(Counter(r['owner'] for r in group)),
                    penetration=dict(Counter(r['penetrating'] for r in group)))

    seal(out, actions=ACTIONS, files={k: digest(out/k) for k in ('audit.csv', 'counts.npy')},
         trace=reduce_set(output), unique_actions=len({(r['h']//3, r['a']) for r in output}),
         visibility=stats, groups=[reduce_set([r for r in output if r['h']//3 == i]) for i in range(13)],
         cross=dict(Counter(''.join(str(int(r[k] > 0)) for k in
                                    ('projected', 'support_other', 'other_taps', 'all_tiles'))
                            for r in output)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
