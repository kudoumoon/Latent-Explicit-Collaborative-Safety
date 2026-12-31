"""Synthetic component labels and first-event records. No r4 access."""
import unittest

import numpy as np

from experiments.E4_68M_relations import fullsensor_owners as owners


ROW = dict(history='h', family='F3')


def outcome(fixed, active, label, owner, touch):
    f, a = fixed, active
    gap = [min(f[0], a[0]), a[1] if f[1] is None else min(a[1], f[1])]
    labels = dict.fromkeys(['archive', 'lecs', 'original_catalog', 'recomputed'], label)
    ref = dict(candidate_key='k', fixed_gap_m=f, active_gap_m=a, gap_m=gap, labels=labels,
               fixed_censored=f[1] is None, duration_s=1.)
    event = dict(owner=owner, interval=None if owner == 'none' else [.1, .11])
    collision = dict(candidate_key='k', first_touch_owner=touch,
                     events=dict(penetration=event, touch=dict(owner=touch)))
    return ref, collision


def cert(outside, n):
    return dict(history_key='h', family='F3', candidate_key='k', label='BLOCK',
                no_historical_frustum=outside, core_frames=n, owner_unique=True, type='proxy')


class FullSensorOwnerTests(unittest.TestCase):
    def test_dual_owner_and_first_touch_are_separate(self):
        args = outcome([-.1, -.1], [-.02, -.019], 'BLOCK', 'active', 'static')
        x = owners.attribute(ROW, 'k', 'BLOCK', *args, cert(True, 0))
        self.assertTrue(x['fixed_block'] and x['active_block'])
        self.assertEqual(x['first_touch'], 'static')
        self.assertEqual(x['first_penetration'], 'active')
        self.assertEqual(x['visibility'], 'outside_all_frusta')
        np.testing.assert_array_equal(x['first_penetration_s'], [.1, .11])

    def test_contact_is_quiet_but_not_free(self):
        args = outcome([.75, None], [-.001, .001], 'CONTACT', 'none', 'unresolved')
        x = owners.attribute(ROW, 'k', 'CONTACT', *args, None)
        self.assertEqual(x['active_status'], 'CONTACT')
        self.assertEqual(x['first_touch'], 'unresolved')
        self.assertTrue(x['fixed_censored'] and np.isnan(x['fixed_gap_m'][1]))
        self.assertTrue(np.isnan(x['first_penetration_s']).all())
        self.assertEqual(x['visibility'], 'unavailable')
        self.assertEqual(x['core_frames'], -1)

    def test_certificate_scope(self):
        args = outcome([-.1, -.1], [-.002, .001], 'BLOCK', 'static', 'static')
        for n, visibility in [(0, 'no_core'), (1, 'core')]:
            x = owners.attribute(ROW, 'k', 'BLOCK', *args, cert(False, n))
            self.assertEqual(x['visibility'], visibility)
            self.assertEqual(x['active_status'], 'REVIEW')
        for invalid in [cert(True, 1), dict(cert(False, 1), history_key='other')]:
            with self.assertRaises(ValueError):
                owners.attribute(ROW, 'k', 'BLOCK', *args, invalid)

    def test_inconsistent_keys_and_events_fail(self):
        bad = outcome([-.01, -.01], [.1, .2], 'BLOCK', 'active', 'static')
        with self.assertRaises(ValueError):
            owners.attribute(ROW, 'k', 'BLOCK', *bad, None)
        good = outcome([-.01, -.01], [.1, .2], 'BLOCK', 'static', 'static')
        with self.assertRaises(ValueError):
            owners.attribute(ROW, 'different', 'BLOCK', *good, None)
        with self.assertRaises(ValueError):
            owners.indexed(list(good), 'candidate_key')

    def test_denominators_and_remote_mask(self):
        samples = []
        for label, fixed, active, first, touch in [
                ('BLOCK', [-.01, -.01], [.1, .2], 'static', 'static'),
                ('CONTACT', [.75, None], [-.001, .001], 'none', 'unresolved'),
                ('FREE', [.1, .1], [.1, .2], 'none', 'none')]:
            args = outcome(fixed, active, label, first, touch)
            samples.append(owners.attribute(ROW, 'k', label, *args, None))
        rows = owners.truth.stack(samples)
        cases = owners.truth.stack([rows, rows])
        cases.update(y=cases['status'] == 'BLOCK', contact=cases['status'] == 'CONTACT',
                     linked=np.array([True, False]), quiet=np.array([[1, 0, 1], [0, 1, 1]], bool))
        result = owners.report(cases)
        self.assertEqual(result['all']['danger']['n'], 2)
        self.assertEqual(result['all']['quiet_danger']['first_penetration'], {'static': 1})
        self.assertEqual(result['all']['quiet_free']['n'], 2)
        self.assertEqual(result['remote']['quiet_danger']['n'], 0)
        self.assertEqual(result['remote']['quiet_contact']['n'], 1)
