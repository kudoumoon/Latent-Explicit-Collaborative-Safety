"""D5. Post hoc counterfactual continuations from an identical observation history."""
import csv
import json
from pathlib import Path
import sys

from experiments.E4_67C22_segment import sensor
from .dynamic import digest, dump, EPS, require, save_csv, SCENES, V


PARENT = '5fd22c3fdff2eff63f63af559ea67bd929511fded99d50ca0eb547f8faf70c83'


def branch(i, side, j, before, after, t, q):
    """Trajectory is unchanged through t. No new measurement is assumed."""
    require(0 <= t <= q <= 1-sensor.BRAKE and V == .1, 'clock or speed')
    w, v, body = sensor._action(i, before, side, j)
    _, u, _ = sensor._action(i, after, side, j)
    at = w.centers+t*(v-body)
    prefix = sensor._linear(w.centers, v-body, t, w.radii)
    cruise = min(prefix, sensor._linear(at, u-body, 1-t, w.radii))
    start = at+(q-t)*(u-body)
    brake = sensor.BRAKE
    stop = min(prefix, sensor._linear(at, u-body, q-t, w.radii),
               sensor._braking(start, u-body, body/(2*brake), w.radii),
               sensor._linear(start+brake*(u-body/2), u, 1-q-brake, w.radii))
    return cruise, stop


def audit(row, clock):
    i, s, j = [int(row[k]) for k in ('history', 'side', 'prefix')]
    time, decision = float(row['acquired']), float(row['decision'])
    require(decision-time == .125 and time <= .625, 'actual timing')
    t, q = {'sample': (time, decision), 'decision': (decision, decision),
            'late': (.625, .75)}[clock]
    obs = row['scene']
    gaps, brakes = {}, {}
    for scene in SCENES:
        gaps[scene], brakes[scene] = branch(i, s, j, obs, scene, t, q)
    require(abs(gaps[obs]-sensor.gap(i, obs, s, j)) < 1e-10
            and abs(brakes[obs]-sensor.gap(i, obs, s, j, q)) < 1e-10,
            'reference trajectory')
    require((gaps[obs] < -EPS) == (row['truth'] == 'PENETRATION'), 'truth changed')
    low, high = min(gaps.values()), max(gaps.values())
    return dict(history=i, side=s, prefix=j, before=obs, clock=clock, t=t, q=q,
                old=int(row['old']), nearest_event=row['nearest_event'],
                carry=row['carry'], truth=row['truth'], **gaps,
                **{'brake_'+name: gap for name, gap in brakes.items()},
                ambiguous=int(low < -EPS <= high), brake_min=min(brakes.values()))


def stats(rows):
    return dict(n=len(rows), ambiguous=sum(r['ambiguous'] for r in rows),
                original_danger=sum(r['truth']=='PENETRATION' for r in rows),
                possible_danger=sum(min(r[k] for k in SCENES)<-EPS for r in rows),
                failed_brake=sum(r['brake_min'] < -EPS for r in rows),
                determined_ambiguous=sum(r['carry']!='UNKNOWN' and r['ambiguous'] for r in rows))


def main(out, folder):
    path = folder/'done.json'
    require(digest(path)==PARENT and digest(folder/'reviews.csv')==
            json.loads(path.read_bytes())['files']['reviews.csv'], 'D4 registration')
    with (folder/'reviews.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['mode']=='all416']
    require(len(rows)==567 and len({(r['scene'], r['history'], r['side'], r['prefix'])
                                   for r in rows})==567, 'D4 population')
    results, details = {}, []
    for clock in ('sample', 'decision', 'late'):
        results[clock] = {}
        for scene in SCENES:
            part = [audit(r, clock) for r in rows if r['scene']==scene]
            require(len(part)==189, 'support')
            results[clock][scene] = dict(all=stats(part), old=stats([r for r in part if r['old']]))
            details.extend(part)
    files = {'branches.csv':save_csv(out/'branches.csv',details)}
    print(dump(out/'done.json',dict(script=digest(__file__), sensor=digest(sensor.__file__),
          parent=PARENT, files=files, summary=dump(out/'summary.json',results))))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
