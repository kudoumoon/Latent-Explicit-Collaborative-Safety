"""Publish aggregate H training receipts. No raw predictions, labels or addresses."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import sys


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def write(dest, text):
    if re.search(r'/home/|/tmp/|songping|ghp_|github_pat|private_key|password|ssh-rsa', text, re.I):
        raise ValueError(dest)
    if dest.exists():
        assert dest.read_text() == text, dest
    else:
        with dest.open('x') as f:
            f.write(text)


def export(receipts, out):
    out.mkdir(exist_ok=True)
    runs = {d.name: d for d in receipts.iterdir() if d.is_dir() and (d/'manifest.sha256').exists()}
    ids = {(d/'run').read_text().strip(): k for k, d in runs.items()}
    prior = Path(__file__).resolve().parents[1]/'E4_68F/results/runs.csv'
    with prior.open() as fp:
        ids.update({r['run']: r['task'] for r in csv.DictReader(fp)})
    with (Path(__file__).resolve().parents[1]/'E4_68G/final/results/runs.csv').open() as fp:
        ids.update({r['run']: r['task'] for r in csv.DictReader(fp)})
    rows, commands, seal = [], [], {}

    def translate(x, own):
        p = Path(x)
        if '/' not in x:
            return x
        if p.name == own:
            return 'OUT'
        if p.name in ids:
            return ids[p.name]
        if p.parent.name == own:
            return "OUT/" + p.name
        if p.parent.name in ids:
            return ids[p.parent.name] + '/' + p.name
        return {'F3_13_joint_v2': 'F3', 'pack': 'E452_PACK'}[p.name]

    for name, d in sorted(runs.items(), key=lambda kv: (kv[1]/'start').read_text()):
        def read(k):
            return (d/k).read_text().strip()
        manifest = {file: pin for pin, file in
                    (line.split(maxsplit=1) for line in read('manifest.sha256').splitlines())}
        for p in d.iterdir():
            if p.name in manifest:
                assert digest(p) == manifest[p.name], p
        mod, *args = shlex.split(read('config')) if (d/'config').exists() else ['admission']
        run = read('run')
        cmd = shlex.join([translate(x, run) for x in args])
        pkg = 'E4_68G_relations' if mod == 'surface_swap' else 'E4_68H_relations'
        commands.append(dict(task=name, package=pkg, module=mod, arguments='discover' if mod == 'test' and not args else cmd))
        rows.append(dict(task=name, run=run, commit=read('commit'), start=read('start'),
                         end=read('end'), exit=read('exit'),
                         device='gpu'+read('run_device') if (d/'run_device').exists() else 'cpu',
                         manifest=digest(d/'manifest.sha256'), log=manifest['log'],
                         launcher=manifest['launch.sh'], inputs=manifest['inputs.sha256'],
                         packages=manifest['packages']))
        # Anonymous checksums bind both successful and failed attempts.
        seal[name] = manifest
        for f in ('done.json', 'summary.json', 'training.json'):
            if (d/f).is_file():
                result = json.loads(read(f))
                write(out/(name+('.trace' if f == 'training.json' else '')+'.json'),
                      json.dumps(result, allow_nan=False, sort_keys=True, separators=(',', ':'))+'\n')
        if name.startswith('h68test'):
            tests = re.findall(r'^Ran \d+ tests in .+?s\n\nOK.*$', read('log'), re.M)
            write(out/(name+'.txt'), '\n'.join(tests)+'\n')
    write(out/'manifests.json', json.dumps(seal, sort_keys=True, indent=1)+'\n')
    for fn, records, sep in (('runs.csv', rows, ','), ('commands.tsv', commands, '\t')):
        with (out/fn).open('x') as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys(), delimiter=sep, lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
