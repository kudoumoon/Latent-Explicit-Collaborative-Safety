"""Publish aggregate C9 verification results, keeping observations on the server."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as data:
        for chunk in iter(lambda: data.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seal(folder):
    # Vision and depth manifests and H receipts already bind large payloads.
    files = sorted(x for x in folder.rglob('*') if x.is_file()
                   and x.suffix not in {'.pt', '.npz'} and x.name != 'manifest.sha256')
    payload = ''.join(f'{digest(x)}  {x.relative_to(folder)}\n' for x in files)
    file = folder/'manifest.sha256'
    if file.exists():
        if file.read_text() != payload:
            raise ValueError('seal mismatch')
    else:
        with file.open('x') as f:
            f.write(payload)
    return digest(file)


def public(jobs, keys, target):
    target.mkdir()
    with (target/'runs.csv').open('x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow('task,run,commit,start_utc,end_utc,exit,log_sha256,packages_sha256,'
                     'evidence,evidence_sha256,manifest_sha256,device,peak_mib,min_free_mib'.split(','))
        for key in keys:
            p = Path((jobs/key/'run').read_text().strip())
            def read(name):
                return (p/name).read_text().strip()
            rc = int(read('exit'))
            state = 'done.json' if rc == 0 else 'log'
            if (p/'nvml.jsonl').exists():
                gpu = [json.loads(v) for v in read('nvml.jsonl').splitlines()]
                values = ['GPU', max(q['used'] for q in gpu)/2**20,
                          min(q['free'] for q in gpu)/2**20] if gpu else ['GPU', '', '']
            else:
                values = ['CPU', '', '']
            out.writerow([key, p.name, read('commit'), read('start'), read('end'), rc,
                          digest(p/'log'), digest(p/'packages'), state, digest(p/state), seal(p),
                          *values])
    d = json.loads(read('done.json'))
    for name in ('analysis', 'contrasts'):
        if d[name] != digest(p/(name+'.json')):
            raise ValueError(name+' digest')
    result = json.loads(read('analysis.json'))
    reduced = {}
    for name, entries in result.items():
        reduced[name] = {}
        for tag, row in entries.items():
            if tag == 'absolute':
                reduced[name][tag] = row
                continue
            stats = {k: v for k, v in row.items() if k not in ('by_group', 'by_pair', 'by_scene')}
            if tag == 'main':
                stats['scenes'] = row['by_scene']
            if tag.startswith('reverse'):
                stats['anonymous_pairs'] = [{k: v for k, v in r.items() if k not in ('group','pair')}
                                            for r in row['by_pair']]
            reduced[name][tag] = stats
    for file, data in [('summary.json', reduced), ('paired.json', json.loads(read('contrasts.json')))]:
        with (target/file).open('x') as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write('\n')


if __name__ == '__main__':
    jobs, target, *keys = sys.argv[1:]
    public(Path(jobs), keys, Path(target))
