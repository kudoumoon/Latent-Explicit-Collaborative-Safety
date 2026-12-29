"""E4.36 D02, CPU only. Entry via scripts/goal_run.sh, no archived inputs."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import cv2
import numpy as np

from . import observer, scene, truth
from .metrics import summarize


PIN = 'fe46b35d1ada03fc7ff264ded19b6dbb8303d982c29eb8ffb98a1e1ab37105f0'
DESIGN = Path(__file__).with_name('design.md')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(file):
    with file.open('rb') as handle:
        h = sha256()
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
        return h.hexdigest()


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':'), sort_keys=True)


def append(handle, value):
    print(encode(value), file=handle, flush=True)


def write(path, value):
    with path.open('x') as handle:
        append(handle, value)


def read(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def assert_size(root):
    size = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    check(size <= 1 << 30, 'output limit exceeded')
    return size


def fingerprint(frames):
    return [sha256(frame.tobytes()).hexdigest() for frame in frames]


def map_file(root, rgb):
    return root / 'maps' / (rgb + '.npy')


def identify(frames, b):
    hashes = fingerprint(frames)
    rgb = sha256(''.join(hashes).encode('ascii')).hexdigest()
    return hashes, rgb, sha256(encode([rgb, b]).encode('ascii')).hexdigest()


def record_view(root, files, cache, frames, request):
    """Deduplicate only on observed image bytes and supplied calibration."""
    hashes, rgb, key = identify(frames, request['supplied_b'])
    request.update(rgb=rgb, hash_rgb=hashes, prediction=key)
    known, disparity_sha = cache
    timing = {}
    if key not in known:
        file = map_file(root, rgb)
        if rgb not in disparity_sha:
            maps, timing['match'] = observer.stereo(frames)
            with file.open('xb') as output:
                np.save(output, np.stack([maps[m] for m in observer.METHODS]), allow_pickle=False)
            disparity_sha[rgb] = digest(file)
        else:
            check(disparity_sha[rgb] == digest(file), 'disparity file changed')
            maps = dict(zip(observer.METHODS, np.load(file, allow_pickle=False), strict=True))
        pred = dict(key=key, rgb=rgb, supplied_b=request['supplied_b'], map_sha=disparity_sha[rgb])
        for method, qmap in maps.items():
            qmap.flags.writeable = False
            pred[method], timing[method] = observer.measure(qmap, request['supplied_b'])
        check(hashes == fingerprint(frames), 'input changed while evaluating probes')
        # This append precedes the next view, including at the history boundary.
        append(files['predictions'], pred)
        known[key] = sha256(encode(pred).encode('ascii')).hexdigest()
    request['prediction_sha'] = known[key]
    append(files['views'], request)
    return timing


def collect(root):
    (root / 'maps').mkdir()
    cache = ({}, {})
    counts = dict(history=0, revisit=0)
    with ExitStack() as stack:
        files = {name: stack.enter_context((root / (name + '.jsonl')).open('x'))
                 for name in ('predictions', 'views', 'timing')}
        for seed in range(43601, 43625):
            rendered = {}
            histories = [scene.View(seed, state) for state in (0, 1)]
            trials = [(h.state, 'history', h, 0.) for h in histories]
            trials.extend((h.state, *request) for h in histories for request in scene.requests(h))
            seen = set()
            for state, group, view, supplied in trials:
                check((state, group) not in seen, 'duplicate observation')
                seen.add((state, group))
                if group != 'history':
                    check((state, 'history') in seen, 'unsealed history')
                counts['history' if group == 'history' else 'revisit'] += 1
                timing = dict(seed=seed, history=state, group=group)
                if view not in rendered:
                    start = perf_counter()
                    frames = scene.triplet(view)
                    for frame in frames:
                        frame.flags.writeable = False
                    rendered[view] = frames
                    timing['render_s'] = perf_counter() - start
                frames = rendered[view]
                if group == 'hidden_edit':
                    ref = rendered[scene.View(seed, state, hidden=True)]
                    check(all(np.array_equal(a, b) for a, b in zip(ref, frames, strict=True)),
                          f'nonidentical hidden controls {seed}/{state}')
                request = dict(history=state, group=group, view=asdict(view), supplied_b=supplied)
                timing.update(record_view(root, files, cache, frames, request))
                append(files['timing'], timing)
            print('sealed RGB observations', seed, len(seen), len(cache[1]), flush=True)
            assert_size(root)
    check(counts == {'history': 48, 'revisit': 780}, counts)
    seal = dict(utc=timestamp(), counts=counts, maps=len(cache[1]), predictions=len(cache[0]),
                sha256={f: digest(root / f) for f in ('predictions.jsonl', 'views.jsonl', 'timing.jsonl')})
    write(root / 'seal.json', seal)
    return seal


def annotated(view, request, prediction, maps):
    solids = scene.boxes(view)
    hits = truth.first_hits(solids, view.b)
    rows = []
    for lane, s in enumerate(observer.LANES):
        row = dict(s=s, truth=truth.physical(solids, s))
        for method, qmap in maps.items():
            result = prediction[method]['probes'][lane]
            check(result['s'] == s, 'probe key mismatch')
            details = truth.verify(result, qmap, hits, view.b, request['supplied_b'])
            row[method] = dict(label=result['label'], **details)
        rows.append(row)
    return rows


def paired(request, view, original, current):
    family, slot = scene.layout(view.seed)
    for h, r in zip(original, current, strict=True):
        check(h['s'] == r['s'], 'pair lane mismatch')
        row = dict(seed=view.seed, family=family, slot=slot, h=request['history'],
                   group=request['group'], s=h['s'], truth=h['truth']['label'] + r['truth']['label'],
                   gap=[h['truth']['gap'], r['truth']['gap']])
        for method in observer.METHODS:
            row[method] = h[method]['label'] + r[method]['label']
            row[method + '_ok'] = [v[method]['evidence_ok'] for v in (h, r)]
        row['hold'] = row['both'][0] * 2
        yield row


def evaluate(root, seal):
    for name, pin in seal['sha256'].items():
        check(digest(root / name) == pin, 'pre-score seal mismatch')
    predictions = {pred['key']: pred for pred in read(root / 'predictions.jsonl')}
    check(len(predictions) == seal['predictions'], 'prediction count')
    history, order, rows = {}, {}, []
    with (root / 'verification.jsonl').open('x') as checks, (root / 'pairs.jsonl').open('x') as out:
        for req in read(root / 'views.jsonl'):
            view = scene.View(**req['view'])
            state, group = req['history'], req['group']
            key = (view.seed, state, group)
            check(key not in order, 'duplicate view key')
            order[key] = (req['rgb'], req['prediction'])
            pred = predictions[req['prediction']]
            check(sha256(encode(pred).encode('ascii')).hexdigest() == req['prediction_sha']
                  and pred['rgb'] == req['rgb'] and pred['supplied_b'] == req['supplied_b'],
                  'prediction binding')
            if group in ('same', 'dynamic', 'hidden_edit'):
                source = dict(same='history', dynamic='edit', hidden_edit='hidden_same')[group]
                check(order[key] == order[(view.seed, state, source)], 'shared RGB mismatch')
            if group.startswith('corrected_'):
                base = order[(view.seed, state, group.removeprefix('corrected_'))]
                check(req['rgb'] == base[0] and req['prediction'] != base[1], 'pose binding')
            path = map_file(root, req['rgb'])
            check(digest(path) == pred['map_sha'], 'disparity seal mismatch')
            maps = dict(zip(observer.METHODS, np.load(path, allow_pickle=False), strict=True))
            results = annotated(view, req, pred, maps)
            append(checks, dict(seed=view.seed, h=state, group=group,
                                prediction=req['prediction'], probes=results))
            if group == 'history':
                history[(view.seed, state)] = results
            else:
                for row in paired(req, view, history[(view.seed, state)], results):
                    append(out, row)
                    rows.append(row)
    check(len(order) == 828 and len(rows) == 5460, 'incomplete trial ledger')
    return rows


def diagnostics(root):
    """Compact sums over probe footprints. Overlapping pixels are repeated."""
    tables = {}
    for entry in read(root / 'verification.jsonl'):
        group = tables.setdefault(entry['group'], {})
        for method in observer.METHODS:
            table = group.setdefault(method, dict(
                probes=0, pixels=0, foreground=0, target=0, background=0, valid=0,
                missed_interval=0, P_witnesses=0, P_interval_miss=0, P_false_witness=0,
                F_rectangles=0, F_failed_rays=0, F_total_rays=0, worst_witness=None))
            for item in entry['probes']:
                data = item[method]
                table['probes'] += 1
                for key in ('pixels', 'foreground', 'target', 'background', 'valid', 'missed_interval'):
                    table[key] += data[key]
                if 'far' in data:
                    table['F_rectangles'] += 1
                    table['F_failed_rays'] += data['far']['failed']
                    table['F_total_rays'] += data['far']['pixels']
                if 'witness' in data:
                    witness = data['witness']
                    table['P_witnesses'] += 1
                    table['P_interval_miss'] += not witness['true_depth_in_interval']
                    table['P_false_witness'] += not witness['actual_penetration']
                    previous = table['worst_witness']
                    if previous is None or abs(previous['distance_error']) < abs(witness['distance_error']):
                        table['worst_witness'] = dict(seed=entry['seed'], h=entry['h'], s=item['s'],
                                                      **witness)
    return tables


def costs(root):
    total = {}
    probe = {m: [] for m in observer.METHODS}
    for event in read(root / 'timing.jsonl'):
        for key, value in event.get('match', {}).items():
            total[key] = total.get(key, 0) + value
        total['render_s'] = total.get('render_s', 0.) + event.get('render_s', 0.)
        for method in observer.METHODS:
            if method in event:
                probe[method].extend(event[method]['probe_s'])
                key = method + '_prepare_s'
                total[key] = total.get(key, 0.) + event[method]['prepare_s']
    for method, values in probe.items():
        total[method + '_probes'] = dict(n=len(values), total_s=sum(values),
                                         median_s=float(np.median(values)),
                                         p95_s=float(np.percentile(values, 95)))
    return total


def main():
    started = perf_counter()
    root = Path(os.environ['E4_OUT'])
    check(root.is_dir() and not any(root.iterdir()), 'require new empty E4_OUT')
    check(digest(DESIGN) == PIN, 'protocol pin mismatch')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check(not cv2.ocl.useOpenCL() and cv2.getNumThreads() == 1, 'require CPU single thread')
    write(root / 'config.json', dict(start=timestamp(), protocol=PIN,
                                     sources={p.name: digest(p) for p in DESIGN.parent.glob('*.py')},
                                     cv2=cv2.__version__, numpy=np.__version__, python=platform.python_version(),
                                     cpu=platform.machine(), seeds=[43601, 43624], lanes=observer.LANES,
                                     methods=observer.METHODS, groups=scene.GROUPS, bootstrap=436))
    seal = collect(root)
    print('observation seal', digest(root / 'seal.json'), flush=True)
    rows = evaluate(root, seal)
    summary, strata = summarize(rows)
    with (root / 'strata.jsonl').open('x') as tables:
        for item in strata:
            append(tables, item)
    write(root / 'summary.json', summary)
    write(root / 'diagnostics.json', diagnostics(root))
    write(root / 'cost.json', dict(end=timestamp(), elapsed_s=perf_counter() - started,
                                   processing=costs(root), peak_rss_kib=resource.getrusage(
                                       resource.RUSAGE_SELF).ru_maxrss))
    files = sorted(p for p in root.rglob('*') if p.is_file())
    with (root / 'records.sha256').open('x') as manifest:
        for path in files:
            print(digest(path), ' ', path.relative_to(root), sep='', file=manifest)
    print('completed', assert_size(root), summary['gates'], flush=True)


if __name__ == '__main__':
    main()
