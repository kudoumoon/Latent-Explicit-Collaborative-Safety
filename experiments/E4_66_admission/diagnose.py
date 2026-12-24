"""Secondary interface diagnostic. Never overwrite or promote a failed admission."""
import json
import os
from pathlib import Path
import sys
import traceback

from run import prepare, audit, require, code, validate, compare_views, digest

if __name__ == '__main__':
    os.umask(0o077)
    out = Path(sys.argv[1])
    require(Path.cwd() == Path(os.environ['V7']) and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'launcher')
    jobs = [r for r in prepare() if r['task'] == 'arrival' and r['family'] == 'F3']
    require(len(jobs) == 4 and all(r['split']=='train' for r in jobs), 'arrival scope')
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    with (out/'arrival.jsonl').open('x') as f:
        for job in jobs:
            # Record a separate full observation even when a modality is unavailable.
            r = audit(dict(job, spot=False))
            require('error' not in r, 'full inspection failed')
            t = r['trial']
            full = validate(v11_fetch.fetch(t), depth=True, bank=False)
            require(digest(full['rgb']) == r['rgb'] and digest(full['depth_m']) == r['depth'],
                    'unstable re-read')
            last = v11_fetch.fetch(t, last=True)
            # Compare actual last; projection here checks the numeric boundary only.
            projection = {k:v for k,v in full.items() if k not in ('depth_m','valid','depth_uv')}
            compare_views(full, projection, last)
            try:
                rgb = v11_fetch.fetch(t, depth=False)
            except ValueError as exc:
                require(str(exc) == 'depth required', 'unanticipated reader error')
                r['rgb_failure'] = traceback.format_exc()
            else:
                compare_views(full, rgb, last)
                r['rgb_failure'] = ''
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(r['split'], r['task'], 'full and last OK, RGB only error', bool(r['rgb_failure']))
    with (out/'reader.json').open('x') as f:
        json.dump(code(), f, sort_keys=True)
