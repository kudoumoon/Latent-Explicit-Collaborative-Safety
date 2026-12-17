"""Small, hash-checked training camera records only. No videos or benchmark routes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile

def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return sha256(data).hexdigest()


REV = '2decedadf621c419b1ca7edb335a6aa83fc7ed5b'
BASE = 'https://huggingface.co/datasets/PeterDAI/NoPeBench/resolve/'+REV+'/'
FILES = ('meta.json', 'render/intrinsics.npy', 'render/intrinsics_native.npy', 'render/poses.npy',
         'render/render.json', 'render/timestamps.npy', 'render24/interpolation.json',
         'render24/poses.npy', 'trajectory.npz')
PINS = {
    'sha256.txt': '9c9441e49becff02fa9b236e9329fb5609800658b81a54d845828eba708516cb',
    'files.tsv': 'eecbb565d4c93d3fc4a5ab1147c5d52a250d259cd9fde44749f6f3a238aedef8',
    'scenes_train.txt': '27b91fa358c1232e48ef6baad6d1f104a5325232adb107f5da2c1f055282dfba',
    'train_episodes.txt': 'fb8f985fcbef0c6d9d53bc399d24fa71231097c43a97904102e2c068eb363ae3',
    'archives.json': 'aa6baebe1e4885d2c1b520f7882e7d6372b1699bdfe1dee96346805fee8ca308',
}


def inputs(root):
    for f, pin in PINS.items():
        check(digest((root/f).read_bytes()) == pin, f)
    def lines(f):
        return (root/f).read_text().splitlines()
    episodes = lines('train_episodes.txt')
    selected = {s: next(e for e in episodes if re.fullmatch(re.escape(s)+r'__fp[0-9]+', e))
                for s in lines('scenes_train.txt')}
    check(len(selected) == 44 and len(episodes) == 729, 'training split')
    hashes = {p: h for h, p in (s.split('  ', 1) for s in lines('sha256.txt'))}
    return selected, hashes


def plan(root):
    selected, hashes = inputs(root)
    files = {}
    for row in (root/'files.tsv').read_text().splitlines():
        name, size = row.split('\t')
        if name.startswith('train/episodes/'):
            episode, suffix = name.split('/')[2], name.split('/', 3)[3]
            files.setdefault(episode, {})[suffix] = int(size)
    tasks = []
    for a in json.loads((root/'archives.json').read_text())['archives']:
        if not a['file'].startswith('archives/train-episodes-'):
            continue
        offset = 0
        for folder in a['contains']:
            ep = folder.split('/')[-1]
            check(folder == 'train/episodes/'+ep, 'train only')
            directories = {str(Path(p).parent) for p in files[ep]}
            entries = {}
            for p in sorted(set(files[ep]) | directories):
                if p in files[ep]:
                    size = files[ep][p]
                    entries[p] = dict(name=folder+'/'+p, offset=offset, size=size, sha=hashes[folder+'/'+p])
                    offset += 512*((size+511)//512)
                offset += 512
            if ep in selected.values():
                for names in (FILES[:1], FILES[1:6], FILES[6:8], FILES[8:]):
                    batch = [entries[n] for n in names]
                    start = batch[0]['offset']
                    stop = batch[-1]['offset']+512+batch[-1]['size']
                    check(stop-start == sum(512+512*((e['size']+511)//512) for e in batch[:-1])
                          +512+batch[-1]['size'], 'non-contiguous range')
                    tasks.append(dict(file=a['file'], total=a['bytes'], begin=start, end=stop, entries=batch))
        check(1024 <= a['bytes']-offset <= 11264, 'tar blocking factor')
    check(len(tasks) == 176 and sum(t['end']-t['begin'] for t in tasks) < 12*2**20, 'budget')
    return tasks


def fetch(task, out):
    import requests
    start, stop = task['begin'], task['end']
    byte_range = f'{start}-{stop-1}'
    key = task['entries'][0]['name']
    try:
        with requests.get(BASE+task['file'], headers={'Range': 'bytes='+byte_range,
                          'Accept-Encoding': 'identity'}, stream=True, timeout=(12, 35)) as r:
            check(r.status_code == 206, 'HTTP '+str(r.status_code))
            check(r.headers.get('Content-Range') == f"bytes {byte_range}/{task['total']}", 'range')
            content = r.raw.read(stop-start+1)
            check(len(content) == stop-start, 'bytes')
    except requests.RequestException as e:
        return dict(name=key, error=type(e).__name__)
    except ValueError as e:
        return dict(name=key, error=str(e))
    for item in task['entries']:
        i, size = item['offset']-start, item['size']
        entry = tarfile.TarInfo.frombuf(content[i:i+512], 'utf8', 'strict')
        check(entry.isfile() and entry.name == item['name'] and entry.size == size, 'header')
        raw = content[i+512:i+512+size]
        check(sha256(raw).hexdigest() == item['sha'], 'member hash')
        dest = out/entry.name
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open('xb') as f:
            f.write(raw)
    return dict(name=key, count=len(task['entries']), size=len(content))


if __name__ == '__main__':
    source, out = map(Path, sys.argv[1:3])
    todo = plan(source)
    if len(sys.argv) == 4:
        check(sys.argv[3] == 'probe', 'mode')
        todo = todo[:4]
    out.mkdir()
    with (out/'plan.json').open('x') as f:
        json.dump(todo, f)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for result in pool.map(lambda t: fetch(t, out), todo):
            print(json.dumps(result), flush=True)
            rows.append(result)
    check(all('error' not in r for r in rows), 'incomplete transfer')
