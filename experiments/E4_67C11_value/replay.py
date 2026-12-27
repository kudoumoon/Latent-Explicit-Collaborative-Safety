"""A1. Independent read-only passes. No outcomes or cross-branch inference."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

from wms.safemove import require
from .intake import digest, dump, load
from .v3_adapter import replay


def receipt(folder):
    require((folder/'exit').read_text().strip() == '0', 'upstream exit')
    info = json.loads((folder/'done.json').read_bytes())
    require(digest(folder/'private.json') == info['index'], 'upstream index')
    return json.loads((folder/'private.json').read_bytes())


def run_one(out, base, mode, i, record):
    name = f'{i:04d}.json'
    start = perf_counter()
    x = load(base, record)
    up, p = record['calibration']['up'], record['protocol']
    y = {}
    times = {}
    for k in (('v3', 'last') if mode == 'geometry' else (mode,)):
        before = perf_counter()
        if k == 'bounds':
            from .visibility import limits
            d = limits(x, up, p)
            y[k] = d.pop('rows')
            y[k+'_log'] = d
        elif k == 'points':
            from .points import audit
            y[k] = audit(x, up, p)
        else:
            log, y[k] = replay(x, up_cv=up, protocol=p, current_only=k == 'last', archived=True)
            y[k+'_log'] = log
        times[k] = perf_counter()-before
        require(len(y[k]) == record['actions'], 'incomplete')
    times.update(total=perf_counter()-start, peak_worker_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    pin = dump(out/name, dict(times=times, input_sha=record['sha'], **y))
    return dict(name=name, sha=pin, input_sha=record['sha'], times=times)


def run(base, out, mode):
    require(mode in ('geometry', 'points', 'bounds'), 'mode')
    rows = receipt(base)
    require(len(rows) == 482 and len({r['trial'] for r in rows}) == 482, 'census')
    index = [None]*len(rows)
    with ProcessPoolExecutor(8) as workers:
        jobs = {workers.submit(run_one, out, base, mode, i, r): i for i, r in enumerate(rows)}
        for j, task in enumerate(as_completed(jobs), 1):
            i = jobs[task]
            try:
                index[i] = task.result()
            except Exception as exc:
                dump(out/f'{i:04d}.error', dict(index=i, error=repr(exc)))
                for future in jobs:
                    future.cancel()
                raise
            if j % 10 == 0:
                print(mode, j, len(rows), flush=True)
    require(all(r and digest(out/r['name']) == r['sha'] for r in index), 're-read')
    dump(out/'done.json', dict(index=dump(out/'private.json', index), mode=mode,
                               parent=digest(base/'done.json'), rows=len(rows),
                               totals=Counter(r['protocol'] for r in rows)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
