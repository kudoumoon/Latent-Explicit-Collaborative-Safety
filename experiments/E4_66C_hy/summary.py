"""Aggregate engineering checks. Never export trial identifiers or per-trial states."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys

import torch


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def main(prep, first, v1, rest, v2, old, diag):
    panel = json.loads((prep/'panel.json').read_bytes())['inputs']
    private = json.loads((prep/'private.json').read_bytes())
    rows = {r['trial']:r for r in lines(old/'calls.jsonl') + lines(diag/'arrival.jsonl')}
    calls = [rows[r['trial']] for r in private]
    require(len(calls)==len(panel)==125, 'scope')
    report = {}
    records = []
    for tag, folder, check in [('pilot',first,v1),('other',rest,v2)]:
        pin = json.loads((check/'verified.json').read_bytes())
        require(pin['source']==sha(folder/'done.json') and
                pin['records']==sha(check/'check.jsonl'), 'receipt')
        done = json.loads((folder/'done.json').read_bytes())
        if tag=='other':
            require(done['pilot']==sha(first/'done.json'), 'pilot binding')
        devices = lines(folder/'nvml.jsonl')
        times, peaks, errors = [], [], []
        for r in lines(check/'check.jsonl'):
            i = r['i']
            require(i==len(records),'order')
            fp = folder/f'{i:03d}.json'
            require(done['records'][str(i)]==sha(fp),'record')
            item = json.loads(fp.read_bytes())
            require(item['source']==panel[i]['file'],'sample')
            times.append(item['seconds'])
            peaks.append(item['peak_allocated'])
            errors.extend(e for side in item['errors'].values() for e in side)
            records.append(r)
        report[tag] = dict(count=len(times),size=done['bytes'],seconds=max(times),
                           max_av_error=max(errors), peak_allocated=max(peaks),
                           peak_nvml=max(d['used'] for d in devices), samples=len(devices))
    require(len(records)==125,'count')
    report['by_split'] = Counter(r['split']+'/'+r['primary'][:2] for r in private)
    report['parents'] = len({r['id'] for r in private})
    report['units'] = len({r['unit'] for r in private})
    report['lengths'] = Counter(t['slots'] for t in records)
    report['slots'] = sum(t['slots'] for t in records)
    report['types'] = records[0]['blocks']['33']['types']
    report['mass'] = {}
    for n in (4,8,12):
        for b in ('15','33'):
            a = [t['blocks'][b] for t in records if t['slots']==n]
            report['mass'][str(n)+'/'+b] = {
                key:[mean(t[key][j] for t in a) for j in (0,1)]
                for key in ('latest_to_prior','latest_to_text')}
    def last_z(i):
        folder = first if i<report['pilot']['count'] else rest
        obj = torch.load(folder/f'{i:03d}.pt',map_location='cpu',mmap=True,weights_only=True)
        z = obj['latent'][0,:,-4:].contiguous().view(torch.uint8).numpy()
        return hashlib.sha256(z).hexdigest()

    def diff(i,j):
        return dict(latent=records[i]['latent']!=records[j]['latent'],
                    tail=records[i]['tail']!=records[j]['tail'],
                    state=records[i]['state']!=records[j]['state'],
                    **{'B'+b:records[i]['blocks'][b]['hidden']!=records[j]['blocks'][b]['hidden']
                       for b in ('15','33')})
    same, parents = {}, defaultdict(list)
    for i,(a,k) in enumerate(zip(panel,private,strict=True)):
        parents[k['id']].append(i)
        if a['file'] in same:
            require(not any(diff(i,same[a['file']]).values()), 'nonrepeatable input')
        same[a['file']] = i
    report['repeats'] = len(records)-len(same)
    report['F1'] = {}
    for split in ('train','dev'):
        for group in ('all','equal_last13'):
            count = Counter()
            for pair in parents.values():
                k = private[pair[0]]
                if k['split']!=split or not k['primary'].startswith('F1.'):
                    continue
                i,j = pair
                a,b = calls[i],calls[j]
                require(a['query']==b['query'] and a['rgb1']==b['rgb1'] and
                        a['depth1']==b['depth1'] and a['rgb']!=b['rgb'], 'pair facts')
                if group=='equal_last13' and (a['rgb13']!=b['rgb13'] or a['depth13']!=b['depth13']):
                    continue
                count['pairs'] += 1
                count['vae_tail'] += int(last_z(i)!=last_z(j))
                count.update({key:int(flag) for key,flag in diff(i,j).items()})
            report['F1'][split+'/'+group] = count
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
