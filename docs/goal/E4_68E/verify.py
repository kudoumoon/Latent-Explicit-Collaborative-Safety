"""Check E4.68-E public evidence offline (Python 3.10+). No private arrays or replay."""
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CODE = REPO / 'experiments/E4_68E_foresight'
COMMON = ['OUT', 'ROOT/outputs', 'C25/c25bank1', 'C26/c26seg1', 'C25/c25chosen1']
SEEDS = [6801, 6802, 6803]
SHA = re.compile('[0-9a-f]{64}')


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, pin, exported_csv=False):
    data = path.read_bytes()
    actual = digest(data)
    if exported_csv:
        # Publication normalizes line endings. Some original csv.writer files used CRLF.
        need(b'\r' not in data, path)
        if actual != pin:
            actual = digest(data.replace(b'\n', b'\r\n'))
    need(actual == pin, f'{path} SHA-256 {actual} != {pin}')


def manifest():
    listed = set()
    for line in (HERE / 'public.sha256').read_text(encoding='utf-8').splitlines():
        pin, name = line.split('  ', 1)
        path = REPO / name
        need(path.resolve().relative_to(REPO).as_posix() == name and path not in listed, name)
        verify(path, pin)
        listed.add(path)
    actual = {p for p in HERE.iterdir() if p.is_file() and p.name != 'public.sha256'}
    need(actual <= listed, f'unlisted files {actual - listed}')
    return len(listed)


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t' if path.suffix == '.tsv' else ','))


def receipt(source):
    stage, _, job = source.rpartition('/')
    need(stage in ('', 'A', 'C', 'D', 'C25', 'C26') and re.fullmatch('[a-z0-9]+', job), source)
    directory = ('E4_67' if len(stage) > 1 else 'E4_68') + (stage or 'E')
    return HERE.parent / directory / (job + '.receipt.json')


def inputs(module, args, done):
    if module in ('learn', 'score', 'writeback'):
        need(args[:5] == COMMON, 'C5 inputs')
        if module == 'learn':
            verify(CODE.parent / 'E4_68D_update/train.py', done['reader'])
            for key, source in zip(('cache', 'seg', 'labels', 'capture'), COMMON[2:]+['A/a68capture3']):
                verify(receipt(source), done[key])
            need(args[5:] == [str(done['seed']), *done['arms']], 'seed and arms')
        else:
            pins = {}
            for source, pin in zip(args[5::2], args[6::2], strict=True):
                path = receipt(source)
                verify(path, pin)
                parent = json.loads(path.read_bytes())
                for arm in parent['arms']:
                    if path.parent == HERE or arm in ('relation', 'clearance', 'delta_old'):
                        key = arm + str(parent['seed'])
                        need(key not in pins, key)
                        pins[key] = pin
            need(len(pins) == 27 and (done is None or pins == done['pins']), 'C5 model receipts')
    elif module == 'live':
        for key, source in zip(('folder', 'fresh', 'scored', 'hy'), args[1:], strict=True):
            need(re.fullmatch('C[0-9]+(/E[23])?/[a-z0-9]+', source), source)
            stage, job = source.rsplit('/', 1)
            upstream = rows(HERE.parent / ('E4_67'+stage) / 'runs.csv')
            pins = [r['evidence_sha256'] for r in upstream if r['task'] == job and r['exit'] == '0']
            need(pins == [done['parents'][key]], source)
    elif module == 'share':
        need(args == ['OUT', 'ROOT', 'C/c68trans1', done['device']], 'V11 inputs')
        path = receipt(args[2])
        verify(path, done['parent'])
        parent = json.loads(path.read_bytes())
        need(all(done[k] == parent[k] for k in ('cache', 'inputs', 'seeds')), 'V11 parent')
        verify(CODE / 'share_net.py', done['network'])
    elif module in ('future', 'update'):
        need(args[2:] == [done['parent']], 'dynamic input')
        path = receipt(args[1])
        verify(path, done['parent'])
        verify(CODE / 'live.py', json.loads(path.read_bytes())['script'])
        if module == 'update':
            verify(CODE / 'future.py', done['reader'])
    else:
        raise ValueError(module)


def training(job, module, done):
    traces = json.loads((HERE / (job+'.train.json')).read_bytes())

    def check(trace, held=None, width=1):
        need(SHA.fullmatch(trace['weights']) and len(trace['losses']) == 24, job)
        if held is not None:
            need(trace['held'] == list(held), f'{job} fold')
        for loss in trace['losses']:
            values = [loss] if width == 1 else loss
            need(len(values) == width and all(map(math.isfinite, values)), f'{job} losses')

    if module == 'share':
        config = json.loads((HERE / (job+'.config.json')).read_bytes())
        need(config['epochs'] == 24 and config['seeds'] == done['seeds'], job)
        need(traces.keys() == {a+str(s) for a in config['fits'] for s in done['seeds']}, job)
        for trace in traces.values():
            check(trace, width=len(config['loss_columns']))
        return len(traces)
    need(done['epochs'] == 24, job)
    if module == 'learn':
        need(done['seed'] in SEEDS and len(traces) == 6*len(done['arms']), job)
        for arm in done['arms']:
            for fold in range(6):
                check(traces[arm+str(fold)], range(28*fold, 28*fold+28), len(done['columns']))
        return len(traces)
    need(done['seeds'] == SEEDS and done['batch'] == 32, job)
    arms = ['signed', 'unsigned', 'geometry', 'opposite']
    arms += ['rotate'] if module == 'update' else ['noaux', 'direct']
    need(traces.keys() == {a+str(s) for a in arms for s in SEEDS}, job)
    for model, folds in traces.items():
        need(folds.keys() == {'0', '1', '2'}, model)
        for i, (lo, hi) in enumerate(((0, 63), (63, 127), (127, 189))):
            check(folds[str(i)], range(lo, hi))
    return 3*len(traces)


def exports(job, module, done, expected):
    aliases = dict(summary='.json', fits='.train.json', training='.train.json',
                   config='.config.json', seal='.seal.json')
    if module == 'live':
        aliases.update(predictions='.predictions.csv', reviews='.reviews.csv')
    files = [(suffix, done[k]) for k, suffix in aliases.items() if k in done]
    for name, pin in done.get('files', {}).items():
        if name.endswith(('.csv', '.json')) or name == 'requests.jsonl':
            files.append((aliases.get(name.removesuffix('.json'), '.'+name), pin))
    for suffix, pin in files:
        path = HERE / (job+suffix)
        verify(path, pin, path.suffix == '.csv')
        expected.add(path)
    if 'seal' in done:
        seal = json.loads((HERE / (job+'.seal.json')).read_bytes())
        unsealed = {'seal', 'summary', 'files', 'private', 'peak_kib'}
        need(seal == {k: v for k, v in done.items() if k not in unsealed}, job)


def intake():
    """Check pilot receipts and consistency only, without using private labels."""
    pack = json.loads((HERE / 'intake.json').read_bytes())
    motion = json.loads((HERE / 'motion.json').read_bytes())
    run = pack['pack_run']
    need(run['n'] == 13 and run['status'] == 'PASSED_LOCAL_INTEROP' and
         run['external_signoff'] == 'PENDING_LECS' and run['bulk_paused'] and
         run['differences'] == 0, 'intake status')
    sources = [(pack['f3lecs1'], 'check_f3'), (pack['frame1'], 'frame_audit'),
               (pack['recent1'], 'recent_audit'), (motion, 'motion_audit')]
    for receipt, script in sources:
        need(receipt['exit'] == run['exit'] == '0' and receipt['commit'] == run['commit']
             and receipt['data']['pin'] == pack['stamp'], script)
        for name in (script + '.py', 'check_f3.py'):
            verify(HERE / name, receipt['files'][name])
    a = pack['f3lecs1']['data']['counts']
    frames = pack['frame1']['data']['counts']
    recent = pack['recent1']['data']['depth']['pairs_47']
    n = sum(a['hazard_flips'].values()) * 2
    need(sum(a['labels'].values()) == run['counters']['verified_candidates'] == 1326
         and sum(a['trios'].values()) == 442 and frames['danger_pairs']['n'] ==
         recent['n'] == n == 90, 'F3 population')
    need(a['flip_block']['LOCATABLE_PROXY'] == frames['affected_block']['frame48'] == 50
         and frames['affected_block']['before_only'] == 0, 'frame support')
    data = motion['data']
    t = data['total']
    need(len(data['details']) == t['parents'] == 13 and t['max_order'] == 88
         and t['both'] == recent['both_changed_grid'] == 43, 'history contrasts')
    for key, val in t.items():
        need(sum(r['counts'].get(key, 0) for r in data['details']) == val, key)
    for rule in ('changed', 'area', 'approach'):
        scores = data['scores']
        need(sum(scores[rule].values()) == n, rule)
        for kind in ('win', 'loss', 'tie'):
            need(scores[rule].get(kind, 0) == t[rule + '_' + kind] ==
                 sum(scores[rule + k].get(kind, 0) for k in ('_both', '_single')), rule)


def main():
    count = manifest()
    intake()
    runs, commands = rows(HERE / 'runs.csv'), rows(HERE / 'commands.tsv')
    tasks = [r['task'] for r in runs]
    need(tasks and tasks == [c['task'] for c in commands] and
         len(set(tasks)) == len(runs) == len({r['run'] for r in runs}), 'task roster')
    protocol = (HERE / 'preflight.md').read_bytes() + (HERE / 'protocol.md').read_bytes()
    updated = digest(protocol + (HERE / 'update.md').read_bytes())
    expected, failures, fits = set(), [], 0
    for run, command in zip(runs, commands, strict=True):
        job, module = run['task'], command['module']
        args = command['arguments'].split()
        need(re.fullmatch('e68[a-z0-9]+', job) and re.fullmatch('[a-z]+', module), job)
        start, end = (datetime.strptime(run[k], '%Y-%m-%dT%H:%M:%SZ') for k in ('start_utc', 'end_utc'))
        need(start <= end and re.fullmatch('[a-f0-9]{40}', run['commit']), job)
        need(re.fullmatch(r'run_\d{8}_\d{6}_\d{6}', run['run']), job)
        protocol_pin = updated if module in ('update', 'test') else digest(protocol)
        need(run['protocol.md'] == protocol_pin, f'{job} protocol')
        need(run['device'] in ('cpu', 'gpu0', 'gpu1'), f'{job} device')
        for key in ('log', 'launch.sh', 'packages', 'manifest.sha256', 'inputs.sha256', 'config'):
            need(SHA.fullmatch(run[key]), f'{job} {key}')
        excerpt = HERE / (job+'.log.txt')
        if module == 'test':
            need(args == ['discover'] and not run['receipt'] and run['exit'] == '0', job)
            text = excerpt.read_text(encoding='utf-8')
            need(len(re.findall(r'^Ran [1-9]\d* tests in [\d.]+s\s+OK$', text, re.M)) == 2, job)
            expected.add(excerpt)
            continue
        need(args[0] == 'OUT', job)
        if run['exit'] != '0':
            need(not run['receipt'] and run['exit'] == '1' and module == 'score', job)
            need('ValueError: C11 numeric field boundary' in excerpt.read_text(encoding='utf-8'), job)
            expected.add(excerpt)
            failures.append(job)
            inputs(module, args, None)
            continue
        path = HERE / (job+'.receipt.json')
        verify(path, run['receipt'])
        expected.add(path)
        done = json.loads(path.read_bytes())
        verify(CODE / (module+'.py'), done['script'])
        inputs(module, args, done)
        exports(job, module, done, expected)
        if 'fits' in done or 'training' in done:
            fits += training(job, module, done)
    actual = set(HERE.glob('e68*.*'))
    need(expected == actual, f'export mismatch {expected ^ actual}')
    print(f'PASS E4.68-E archive, {count} files, {len(runs)} jobs, {fits} fits, nonzero exits {failures}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as error:
        raise SystemExit(f'FAIL E4.68-E archive, {error}') from error
