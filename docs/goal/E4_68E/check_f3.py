"""Trusted train-only intake check. No model imports, predictions, route exports or holdout."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from wms.smb import Development, single_action
from wms.smb_evaluation import references
from wms.safemove import require

PIN = 'a02d239cd309140d9d1120d7196e18537b7b3547a11836c84b34219b0789171c'


def read(path):
    return json.loads(path.read_bytes())


def keyed(records, field):
    index = {r[field]:r for r in records}
    require(len(index)==len(records), 'duplicate '+field)
    return index


def frames(folder, bank):
    cal = read(folder/'calibration.json')
    last = []
    for k, sub in [('rgb','rgb'),('depth_m','depth'),('valid','valid_mask')]:
        data = np.load(folder/sub/'frames.npy', allow_pickle=False, mmap_mode='r')
        require(data.dtype==bank[k].dtype and np.array_equal(data,bank[k]), 'observation')
        last.append(hashlib.sha256(data[48].tobytes()).hexdigest())
    for key in ['camera_cv','t_s','query_index','K_rgb']:
        require(np.array_equal(cal[key],bank[key]), 'calibration '+key)
    return tuple(last)


def main(pack, original):
    require(hashlib.sha256((pack/'SHA256SUMS').read_bytes()).hexdigest()==PIN,'manifest')
    dev = Development(original,split='train')
    roster = {r['trial'] for r in dev.roster('diverse') if r['family']=='F3'}
    reference = references(dev, 'diverse')
    trials, keys, parents = set(), set(), set()
    counters = defaultdict(Counter)
    for directory in sorted(pack.glob('Sample_*')):
        score = directory/'scoring'
        routes = keyed(read(score/'routes.json')['requests'],'history_key')
        requests = keyed(read(directory/'actions/request.json')['requests'],'history_key')
        lineage = keyed(read(directory/'metadata/lineage.json')['histories'],'history_key')
        require(routes.keys()==requests.keys()==lineage.keys() and len(routes)==3, 'routes')
        actions, poses = [np.load(directory/'actions'/(k+'.npy'),allow_pickle=False)
                          for k in ('candidates','trajectories')]
        truth, evidence, timing, touch = [keyed(read(score/(k+'.json'))['rows'],'candidate_key')
                for k in ('physical_truth','evidence_state','timing','collision')]
        require(truth.keys()==evidence.keys()==timing.keys()==touch.keys() and len(truth)==102,
                'candidate sets')
        require(not keys.intersection(truth),'duplicate candidates')
        keys.update(truth)
        joint = read(score/'geometry/model.json')['kind']
        final, group, seen = set(), set(), set()
        bank_by_history = {}
        for h,r in routes.items():
            trial = r['trial']
            require(trial in roster and trial not in trials and r['split']=='train' and
                    requests[h]['request_key']==r['request_key']==lineage[h]['request_key'],
                    'unauthorized or duplicated')
            trials.add(trial)
            group.add(r['parent_key'])
            bank = dev.read('diverse',trial,depth=True)
            folder = (directory/lineage[h]['observation_path']).resolve()
            require(folder.parent==(directory/'observations').resolve(), 'route escape')
            final.add(frames(folder,bank))
            mapping = keyed(requests[h]['candidates'],'dispatch_idx')
            require(set(mapping)==set(range(34)) and
                    sorted(v['native_idx'] for v in mapping.values())==list(range(34)), 'bank')
            for j,v in mapping.items():
                key = v['candidate_key']
                require(v['native_idx']==r['order_dispatch_to_native'][j] and v['bank_row']==j and
                        key not in seen and (h,j)==(evidence[key]['history_key'],evidence[key]['dispatch_idx']),
                        'candidate identity')
                seen.add(key)
                a = single_action(bank,j)
                require(np.array_equal(a['command_m'],actions[j]) and
                        np.array_equal(a['request_cv'][0],poses[j]),'dispatch')
                label = truth[key]['labels']['lecs']
                require(reference[trial][j]['status']==label, 'label')
                require(timing[key]['verified_future_recheck'] is None and
                        timing[key]['future_visibility']=='NOT_RECORDED','future assertion')
                counters['labels'][label] += 1
                counters['dispatch'][v['role']+'_'+label] += 1
                counters['evidence'][label+'_'+evidence[key]['state']] += 1
            bank_by_history[h] = mapping
        require(seen==truth.keys() and len(group)==len(final)==1 and not group.intersection(parents),
                'shared decision frame or parent')
        parents.update(group)
        entries = keyed(read(score/'counterfactual.json')['pairs'],'dispatch_idx')
        require(set(entries)==set(range(34)), 'triplets')
        for j, row in entries.items():
            ids = row['by_history']
            require(ids.keys()==routes.keys() and all(bank_by_history[h][j]['candidate_key']==k and
                    bank_by_history[h][j]['native_idx']==row['native_idx'] for h,k in ids.items()), 'triplet keys')
            labels = [truth[k]['labels']['lecs'] for k in ids.values()]
            counters['trios']['_'.join(sorted(labels))] += 1
            flip = 0 < labels.count('BLOCK') < 3
            if flip:
                counters['hazard_flips'][joint] += 1
                counters['roles'][bank_by_history[next(iter(routes))][j]['role']] += 1
                counters['parents'][directory.name] += 1
                for k in ids.values():
                    if truth[k]['labels']['lecs']=='BLOCK':
                        counters['flip_block'][evidence[k]['state']] += 1
                        counters['flip_owner'][touch[k]['first_touch_owner']] += 1
                        counters['flip_local_refutation'][str(
                            evidence[k]['local_probe_counts']['LOCAL_REFUTATION']>0)] += 1
                        counters['flip_event_frame'][str(evidence[k]['first_matched_frame'])] += 1
            elif len(set(labels)) > 1:
                counters['benign_only'][joint] += 1
    require(trials==roster and len(trials)==39 and len(keys)==1326 and len(parents)==13, 'scope')
    print(json.dumps(dict(pin=PIN,histories=len(trials),parents=len(parents),candidates=len(keys),
                          counts=counters),ensure_ascii=False,sort_keys=True,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
