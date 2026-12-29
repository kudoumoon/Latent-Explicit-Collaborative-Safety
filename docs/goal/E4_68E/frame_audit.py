"""Post-intake train-only comparison of observable frames, with no classifier."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys
import json
import hashlib

import numpy as np

from check_f3 import PIN, keyed, read, require


def compare(pack):
    require(hashlib.sha256((pack/'SHA256SUMS').read_bytes()).hexdigest()==PIN, 'source')
    result = defaultdict(Counter)
    for directory in sorted(pack.glob('Sample_*')):
        score = directory/'scoring'
        states = keyed(read(score/'evidence_state.json')['rows'],'candidate_key')
        truth = keyed(read(score/'physical_truth.json')['rows'],'candidate_key')
        triplets = keyed(read(score/'counterfactual.json')['pairs'],'dispatch_idx')
        histories = keyed(read(directory/'metadata/lineage.json')['histories'],'history_key')
        require(len(histories)==3 and all(h['split']=='train' and h['family']=='F3'
                for h in histories.values()), 'train F3 only')
        frames, poses = {}, {}
        for h, item in histories.items():
            sub = (directory/item['observation_path']).resolve()
            require(sub.parent==(directory/'observations').resolve(),'route')
            cal = read(sub/'calibration.json')
            poses[h] = np.asarray(cal['camera_cv'])
            frames[h] = {}
            for mode in ('rgb','depth','valid_mask'):
                x = np.load(sub/mode/'frames.npy',mmap_mode='r',allow_pickle=False)
                frames[h][mode] = tuple(hashlib.sha256(v.tobytes()).digest() for v in x)
        for a,b in combinations(histories,2):
            same = {k:np.array([u==v for u,v in zip(frames[a][k],frames[b][k],strict=True)])
                    for k in frames[a]}
            same['combined'] = np.logical_and.reduce(list(same.values()))
            require(same['combined'].shape==(49,) and same['combined'][48], 'decision')
            result['history_pairs']['same_pose_sequence'] += int(np.array_equal(poses[a],poses[b]))
            result['history_pairs']['n'] += 1
            for j, trio in triplets.items():
                y = [truth[trio['by_history'][h]]['labels']['lecs']=='BLOCK' for h in (a,b)]
                if y[0]==y[1]:
                    continue
                result['danger_pairs']['n'] += 1
                result['danger_pairs']['same_pose_sequence'] += int(np.array_equal(poses[a],poses[b]))
                for k, eq in same.items():
                    diff = np.flatnonzero(~eq)
                    result['equal_at_0'][k] += int(eq[0])
                    result['equal_at_24'][k] += int(eq[24])
                    result['equal_at_36'][k] += int(eq[36])
                    result['equal_at_47'][k] += int(eq[47])
                    result['equal_all'][k] += int(not diff.size)
                    if k=='combined' and diff.size:
                        result['last_frame_with_difference'][str(diff[-1])] += 1
        for j, trio in triplets.items():
            ids = list(trio['by_history'].values())
            labels = [truth[k]['labels']['lecs']=='BLOCK' for k in ids]
            if len(set(labels))==1:
                continue
            for k, dangerous in zip(ids,labels,strict=True):
                if not dangerous:
                    continue
                s = states[k]
                spans = {t for lo,hi in s['frame_spans'] for t in range(lo,hi+1)}
                require(bool(spans)==bool(s['active_count']) and not s['world_count']
                        and (min(spans) if spans else None)==s['first_matched_frame'], 'frames')
                c = result['affected_block']
                c['n'] += 1
                c['active'] += int(bool(spans))
                c['frame48'] += int(48 in spans)
                c['before_only'] += int(bool(spans) and 48 not in spans)
                c['zero_and_final'] += int(0 in spans and 48 in spans)
                c['interior_only'] += int(bool(spans) and not ({0,48}&spans))
                c['grid4_match'] += int(bool(spans.intersection(range(0,49,4))))
                c['old_grid4_match'] += int(bool(spans.intersection(range(4,36,4))))
                for key, count in s['contact_radius_counts_mm'].items():
                    c['radius_'+key] += int(count>0)
    require(result['history_pairs']['n']==39 and result['danger_pairs']['n']==90 and
            result['affected_block']['n']==54,'census')
    print(json.dumps(dict(pin=PIN,counts=result),sort_keys=True,indent=2))


if __name__=='__main__':
    compare(Path(sys.argv[1]))
