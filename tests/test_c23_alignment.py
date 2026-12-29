import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.E4_67C23_relation import alignment as audit


def record(protocol, split, scene, tag):
    return dict(protocol=protocol, split=split, family='F3', raw_scene=scene,
                raw_cluster=scene, cluster_key=scene, raw_arm='A', raw_trial=tag,
                raw_group=tag, group_key=tag, history_key=tag, branch_key=tag)


class Alignment(unittest.TestCase):
    def setUp(self):
        self.a = record('diverse', 'train', 'room', 'sampleA')
        self.b = record('counterfactual', 'train', 'room', 'sampleB')

    def test_shared_scene_does_not_match_history(self):
        result = audit.overlap([self.a], [self.b])
        self.assertEqual((result['raw_scene'], result['cluster_key']), (1, 1))
        self.assertEqual((result['history_key'], result['raw_trial'], result['group_key']), (0, 0, 0))
        self.assertNotIn('sample', json.dumps(result))

    def test_partition_rejects_duplicate_forbidden_and_cross_split(self):
        for row in (self.a, dict(self.a, family='F4'), dict(self.a, split='external'),
                    record('diverse', 'dev', 'room', 'new')):
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit.partition([self.a, row], 'diverse')
        with self.assertRaises(ValueError):
            audit.partition([dict(self.a, family='F4')], 'diverse')

    def test_all_routing_fields_and_multiplicity(self):
        trial = dict(split='train', trial='sampleB', id='sampleB', arm='A', scene='room')
        self.assertEqual(audit.compare_cf([self.b], [trial, dict(split='test')]), {'train': 1})
        for bad in ([trial, trial], [dict(trial, arm='B')], [dict(trial, split='dev')],
                    [dict(trial, scene='another')]):
            with self.subTest(routes=bad), self.assertRaises(ValueError):
                audit.compare_cf([self.b], bad)

    def test_reprojection_populations_are_not_candidate_counts(self):
        coverage = dict(status='KEY_COVERAGE_ONLY', physical_truth_checked=False,
                        unresolved_mapping_histories=0, groups=1, histories=1, rows=34)
        integrity = dict(tracked_reproj_states={'surface_support': 4},
                         old_site_revisit_states={'front_occluded': 1, 'free_ray_pass': 3})
        data = dict(config_lock_digest='lock', candidates=34, histories=1, groups=1,
                    evidence_tiers={'local_surface_traceable': 34}, integrity=integrity,
                    validate_keys=coverage)
        result = audit.diverse_summary([self.a], data, 'lock')
        self.assertEqual((result['candidates'], result['reprojections_per_view']), (34, 4))
        integrity['tracked_reproj_states']['surface_support'] += 1
        with self.assertRaises(ValueError):
            audit.diverse_summary([self.a], data, 'lock')

    def test_a0_cells_keep_unreachable(self):
        coverage = dict(status='KEY_COVERAGE_ONLY', physical_truth_checked=False,
                        unresolved_mapping_histories=0, groups=1, histories=1, rows=24)
        data = dict(validate_keys=coverage, groups=1, branches=1, planned_cells_k1_24=24,
                    image_free_enforced=True, future_images_decoded=0,
                    cell_states={'PROXY': 23, 'UNREACHABLE': 1},
                    co_registration_audit=dict(ref_clock_t_fut_verified_groups=1,
                                               ref_stored_pose_array_groups=0))
        result = audit.timing_summary([self.b], data)
        self.assertEqual((result['a0_cells'], result['reference_pose_groups']), (24, 0))
        del data['cell_states']['UNREACHABLE']
        with self.assertRaises(ValueError):
            audit.timing_summary([self.b], data)

    def test_output_receipt_and_no_overwrite(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            summary = dict(input_sha256={'mock': hashlib.sha256(b'test').hexdigest()})
            audit.save(out, summary)
            digest = json.loads((out / 'done.json').read_bytes())['summary_sha256']
            self.assertEqual(json.loads(audit.checked(out / 'summary.json', digest)), summary)
            with self.assertRaises(ValueError):
                audit.checked(out / 'summary.json', '0'*64)
            with self.assertRaises(ValueError):
                audit.save(out, summary)
