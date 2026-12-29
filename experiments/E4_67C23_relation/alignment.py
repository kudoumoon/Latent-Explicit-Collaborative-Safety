"""C23 catalogue audit. No provider imports, observations, scores or per-case labels."""
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys


SPLITS = ('train', 'dev')
CATALOGUE = 'a9c029ed34405ec54c7e046de2c8a7cc2a3d5380cdef2d8d31d43355f1f4c868'
# Pin the precise version inspected in alignment.md. Never execute the supplier's code.
INPUTS = {
    'policy': ('manifests/split_policy.json', 'a888eb218324f706f45f499e70aed62d44a998f64e90e8827d24e2223f7cd997'),
    'diverse': ('manifests/diverse_whitelist.json', '4459652b29bfee7d2e04666e768df7fe5a2cd4d750a37b3a2e4a378fc4183925'),
    'cf': ('manifests/cf_whitelist.json', '433d2d1264ea7562b009d81412b9fad1653c73d060bcea1812d23ae956614f4f'),
    'a_f3': ('audit/a2_f3_summary.json', '0cdd3c567ce9db5857f63ac173f15cdea5a8016634fa7d76bed42773aa4d54e7'),
    'a_train': ('audit/a3t_train_summary.json', '43b9efba320f9e01dd7a6792c6a09ba75262b37a31eed2f45d820870cfb9fb57'),
    'a_dev': ('audit/a3d_dev_summary.json', '136ad1e3712941001440c6d78eb781dedd2c2ad90d29347666e12bc7b0667a81'),
    'b_train': ('audit/b_train_summary.json', 'efd4a3f7d33602a37e84fd0714b070ff50d66ca7f29d7a9e80ddeb432cf65890'),
    'b_dev': ('audit/b_dev_summary.json', '6fd6179946dc7e933617ecf20a8faf506a9a1ff4c4fef66ad85d26f3725eb06f'),
    'a_lock': ('config/a_pipeline_lock.json', 'f6d3ead0f4e72fe46a14723d8de72661d0974e77e6b44a9c728a2e28e7d33f76'),
    'scorer': ('src/smb_unified_io.py', 'f580fa47bd66854bd446f445ea6b5e4f0ae4fa6184629418d95a130d7844f3b7'),
    'writer': ('src/track_a_pipeline.py', '5d9a25011c133fe8a6fab3a0642034557f879b6b031ced4d6ae2f12133173552'),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, 'input digest changed')
    return data


def overlap(left, right):
    fields = ('raw_scene', 'raw_cluster', 'cluster_key', 'raw_group', 'group_key',
              'raw_trial', 'history_key', 'branch_key')
    return {key: len({r[key] for r in left} & {r[key] for r in right}) for key in fields}


def partition(rows, protocol):
    require(all(r['split'] in SPLITS and r['protocol'] == protocol for r in rows),
            'split or protocol outside audit')
    for key in ('raw_trial', 'history_key', 'branch_key'):
        require(len({r[key] for r in rows}) == len(rows), 'duplicate history')
    require(len({(r['raw_group'], r['raw_arm']) for r in rows}) == len(rows),
            'duplicate group arm')
    if protocol == 'diverse':
        require(all(r['family'] in ('F1', 'F2', 'F3', 'F5', 'F6') for r in rows),
                'unexpected family')
    parts = {s: [r for r in rows if r['split'] == s] for s in SPLITS}
    require(not any(overlap(parts['train'], parts['dev']).values()), 'split overlap')
    return parts


def compare_cf(rows, catalogue):
    # Select only the train/dev routing columns from the public trial directory.
    expected = [(r['split'], r['trial'], r['id'], r['arm'], r['scene'])
                for r in catalogue if r['split'] in SPLITS]
    actual = [(r['split'], r['raw_trial'], r['raw_group'], r['raw_arm'], r['raw_scene'])
              for r in rows]
    require(Counter(actual) == Counter(expected), 'CF routing mismatch')
    return dict(Counter(r[0] for r in actual))


def counts(rows):
    return dict(groups=len({r['raw_group'] for r in rows}), histories=len(rows),
                scenes=len({r['raw_scene'] for r in rows}),
                clusters=len({r['raw_cluster'] for r in rows}))


def check_keys(check, roster, total):
    require(check['status'] == 'KEY_COVERAGE_ONLY' and check['physical_truth_checked'] is False
            and check['unresolved_mapping_histories'] == 0 and check['rows'] == total
            and all(check[k] == roster[k] for k in ('histories', 'groups')),
            'provider key coverage mismatch')


def diverse_summary(rows, report, lock, *, f3=False):
    n = counts(rows)
    total = 34 * n['histories']
    check_keys(report['validate_keys_f3' if f3 else 'validate_keys'], n, total)
    tiers, integrity = report['evidence_tiers'], report['integrity']
    require(report['config_lock_digest'] == lock and report['candidates'] == total
            and sum(tiers.values()) == total and report['histories'] == n['histories']
            and report['groups'] == n['groups'], 'Diverse totals or lock')
    tracked = integrity['tracked_reproj_states']
    old = integrity['old_site_revisit_states']
    require(sum(tracked.values()) == sum(old.values()), 'reprojection denominators')
    n.update(candidates=total, evidence_tiers=tiers, reprojections_per_view=sum(old.values()),
             old_world=old, moving_part=tracked)
    if f3:
        checks = report['f3_specific_checks']
        n.update(body_stationary=checks['body_stationary_36_48_histories'],
                 camera_stationary=checks['camera_stationary_36_48_histories'],
                 wait_sampled_no_penetration=checks['wait_segment_safe_histories'],
                 action_start_frame=checks['action_start_frame'])
    return n


def timing_summary(rows, report):
    n = counts(rows)
    total = 24 * n['histories']
    check_keys(report['validate_keys'], n, total)
    require(report['groups'] == n['groups'] and report['branches'] == n['histories']
            and report['planned_cells_k1_24'] == total == sum(report['cell_states'].values())
            and report['future_images_decoded'] == 0 and report['image_free_enforced'] is True,
            'CF timing scope')
    reg = report['co_registration_audit']
    n.update(a0_cells=total, cell_states=report['cell_states'],
             reference_clock_groups=reg['ref_clock_t_fut_verified_groups'],
             reference_pose_groups=reg['ref_stored_pose_array_groups'])
    return n


def audit(root):
    stage = root.with_name(root.name + '_unified') / 'runs/20261228_stage1_v1'
    inputs = {}
    pins = dict(cf_catalogue=CATALOGUE)
    for key, (name, pin) in INPUTS.items():
        blob = checked(stage / name, pin)
        pins[key] = pin
        if name.endswith('.json'):
            inputs[key] = json.loads(blob)
    policy = inputs['policy']
    require(set(policy['allowed_splits']) == set(SPLITS)
            and policy['dev_policy'] == 'locked_once_only_full_verification_no_subset_selection_no_tuning',
            'changed split policy')
    diverse = partition(inputs['diverse'], 'diverse')
    cf = partition(inputs['cf'], 'counterfactual')
    blob = checked(root / 'dynamic/counterfactual/catalog/trials.csv', CATALOGUE)
    matches = compare_cf(inputs['cf'], csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))))
    crosses = {a: {b: overlap(diverse[a], cf[b]) for b in SPLITS} for a in SPLITS}
    require(all(not any(crosses[a][b].values()) for a in SPLITS for b in SPLITS if a != b),
            'cross-protocol split overlap')
    lock = inputs['a_lock']['lock_digest']
    f3 = [r for r in diverse['train'] if r['family'] == 'F3']
    # Stat the named index only. No per-case file is opened, including the mixed scoring files.
    scoring = stage / 'scoring'
    require(scoring.is_dir(), 'missing scoring directory')
    return dict(input_sha256=pins, cf_matched_histories=matches, diverse_by_cf=crosses,
                provider_diverse={s: diverse_summary(diverse[s], inputs['a_'+s], lock) for s in SPLITS},
                provider_f3_train=diverse_summary(f3, inputs['a_f3'], lock, f3=True),
                provider_cf={s: timing_summary(cf[s], inputs['b_'+s]) for s in SPLITS},
                provider_match_radius_m=inputs['a_lock']['tolerances']['surface_match_radius_m'],
                revisit_index_file_present=(scoring / 'evidence_revisit.jsonl').is_file(),
                physical_truth_rechecked=False, pixel_correspondence_verified=False)


def save(out, summary):
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / 'done.json').exists(), 'existing receipt')
    data = (json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with (out / 'summary.json').open('xb') as f:
        f.write(data)
    receipt = dict(input_sha256=summary['input_sha256'], summary_sha256=hashlib.sha256(data).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (out / 'done.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write('\n')


if __name__ == '__main__':
    out_dir, = sys.argv[1:]
    save(Path(out_dir), audit(Path(os.environ['SMB_ROOT'])))
