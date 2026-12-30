"""I1 follow-up. Audit fixed representative projections, never whole-surface visibility."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68C_future.f3 import G
from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.targets import Pack, indexed, dispatch_keys
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68G_relations.posterior import private_csv
from experiments.E4_68H5_update.recount import ACTIONS, rows

TRACE = '9023ffa9bf036997674ee20dc1afe2294a1babd0767a6d449725d8c459493b8b'


def project(p, k):
    """CV axes. A one-pixel rim is in frame but cannot supply the 3x3 gate."""
    if p[2] <= 0:
        return 'behind', None
    uv = k @ p
    x, y = np.rint(uv[:2]/uv[2]).astype(int).tolist()
    side = 'left' if x < 0 else 'right' if x >= 624 else ''
    vertical = 'above' if y < 0 else 'below' if y >= 360 else ''
    if side or vertical:
        return '+'.join(filter(bool, (side, vertical))), [x, y]
    return ('border' if x in (0, 623) or y in (0, 359) else 'inside'), [x, y]


def reason(tags):
    if set(tags) == {'behind'}:
        return 'never_in_front'
    if set(tags) == {'pass'}:
        return 'pass_only'
    seen = set('+'.join(tags).split('+'))
    return '+'.join(k for k, v in [('behind', {'behind'}), ('horizontal', {'left', 'right'}),
                                    ('vertical', {'above', 'below'}), ('border', {'border'}),
                                    ('pass', {'pass'})] if seen & v)


def audit(event, vis, pose, k, active):
    w = event['fixed_witness']
    point = np.asarray(w['point_physics_m']) @ G
    normal = np.asarray(w['normal_to_body_hab'])
    probes = indexed(vis['observations'], 'frame')
    f.check(set(probes) == set(range(49)) and event['first_touch_owner'] == 'static'
            and vis['representative_only'] and not vis['material_proved'], 'fixed proxy')
    tags = []
    for t, camera in enumerate(pose):
        r = probes[t]
        local = camera[:3, :3].T @ (point-camera[:3, 3])
        face = bool((camera[:3, 3]-point) @ normal > 0)
        tag, xy = project(local, k)
        f.check(face == r['front_facing'] and (tag != 'inside') == (r['state'] == 'outside'),
                'projection mismatch')
        if tag == 'inside':
            z = r['center_depth_m']
            dz = abs(z-local[2])*1000
            d = np.linalg.norm(z*np.linalg.solve(k, [*xy, 1])-local)*1000
            gate = face and r['center_instance'] != active and dz <= 5 and d <= 10
            f.check(r['xy'] == xy and r['state'] == 'pass' and z > 0 and not gate
                    and r['passes_strict_gate'] is False and np.allclose(
                        [dz, d], [r['center_abs_dz_mm'], r['center_distance_mm']],
                        rtol=0., atol=1e-8), 'archived measurement')
            tag = 'pass'
        tags.append(tag)
    return tags


def summary(records):
    def tally(items):
        return dict(n=len(items), danger=sum(r['danger'] for r in items),
                    missed=sum(r['missed'] for r in items), focus=sum(r['focus'] for r in items))

    def split(key):
        return {v: tally([r for r in records if r[key] == v])
                for v in sorted({r[key] for r in records})}

    return dict(total=tally(records), role=split('role'), axis=split('axis'), joint=split('joint'),
                reasons=dict(Counter(r['reason'] for r in records if r['focus'])))


def main(out, root, public, judge, trace):
    from .trace import roster, extract

    f.check(digest(public) == PUBLIC and digest(trace/'done.json') == TRACE, 'pins')
    meta = json.loads((trace/'done.json').read_bytes())
    old = rows(trace/'audit.csv', meta['files']['audit.csv'])
    focus, col = roster(judge)
    f.check([(int(r['h']), int(r['a'])) for r in old] == list(zip(*np.where(focus))),
            'trace membership')
    y, alarm = col('y') > 0, col('measured') >= .5
    with np.load(public, allow_pickle=False) as z:
        actions, k = z['action'], z['k']
    routes, pack = f.requests(root), Pack(root)
    records, frame_counts = [], Counter()
    for i in range(13):
        sample = f'Sample_{i+1:06d}/'
        hist = pack.read(sample+'metadata/lineage.json')['histories']
        requests = indexed(pack.read(sample+'actions/request.json')['requests'], 'history_key')
        scoring = sample+'scoring/'
        events, vis = [indexed(pack.read(scoring+name+'.json')['rows'], 'candidate_key')
                       for name in ('collision', 'fixed_visibility')]
        for j, rec in enumerate(hist):
            h, key = 3*i+j, rec['history_key']
            dispatch = dispatch_keys(requests[key])
            folder, intrinsic, end = routes[h]
            f.check(folder == (root/sample/rec['observation_path']).resolve()
                    and np.array_equal(intrinsic, k[h]) and np.allclose(
                        end, actions[h], rtol=0., atol=1e-9), 'action roster')
            if focus[h].any():
                obj = extract(pack, scoring+'object_poses/'+key+'.npz', ('sensor_world', 'active_id'))
            for a, c in enumerate(dispatch):
                role = 'original' if a == 0 else 'stop' if a == 1 else 'alternative'
                dz = float(actions[h, a, 2])
                axis = 'forward' if dz > 0 else 'backward' if dz < 0 else 'zero'
                tags = []
                if focus[h, a]:
                    f.check(vis[c]['history_key'] == key, 'history')
                    tags = audit(events[c], vis[c], obj['sensor_world'], k[h], obj['active_id'].item())
                    frame_counts.update(tags)
                records.append(dict(h=h, a=a, role=role, axis=axis, joint=role+'_'+axis,
                                    dz=dz, danger=int(y[h, a]), missed=int(y[h, a] and not alarm[h, a]),
                                    focus=int(focus[h, a]), reason=reason(tags) if tags else '',
                                    frames=' '.join(tags)))
    totals = summary(records)
    f.check(totals['total'] == dict(n=1326, danger=345, missed=164, focus=143)
            and sum(frame_counts.values()) == 143*49
            and frame_counts['pass'] == meta['visibility']['pass'], 'accounting')
    private_csv(out/'angles.csv', records)
    seal(out, trace=TRACE, public=PUBLIC, actions=ACTIONS, files={'angles.csv': digest(out/'angles.csv')},
         totals=totals, frames=dict(frame_counts),
         groups=[summary([r for r in records if r['h']//3 == i]) for i in range(13)],
         scope='F3 train, fixed first-touch representatives only. Axis uses the sign of '
               'decision CV command z. Pass is an archived local ray state.',
         execution=None)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
