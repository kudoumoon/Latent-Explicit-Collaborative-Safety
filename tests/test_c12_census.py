import unittest

import numpy as np

from experiments.E4_67C12_diagnosis.census import (
    METHODS, align, coverage, history_tables, shared, source_counts, terminal,
)


def exact(cells, n):
    return dict(cells=cells, unseen=0, **{k: [n, n] for k in METHODS})


class SharedStartTest(unittest.TestCase):
    def test_single_command_join(self):
        r = dict(trial='t', scene='s', protocol='main', group='g', actions=1)
        v = dict(missing=2, required=3, physical='FREE', reason='missing_coverage',
                 unsupported=None, decision='UNKNOWN')
        g = dict(last=[dict(v, missing=3)], v3=[v])
        s = dict(cells=2, recent=dict(clear=1), sampled=dict(clear=1),
                 union=dict(seen=1, valid=1, clear=1))
        b = dict(bounds_log=dict(start=s, terminal_blind=dict(z_m=0)),
                 bounds=[dict(extra=dict(s, cells=1), unsupported=None, required=3)])
        c = dict(trial='t', scene='s', protocol='single', idx=0, y='BLOCK', applicable=True,
                 missing=2, no_extra=False, start_unseen=True, start_gap=True, extra_unseen=False,
                 extra_gap=False, loss=dict(unseen=1, invalid=0, clearance=0, sampling=0,
                                            age=0, management=1))
        a = dict(v, trial='t', scene='s', group='g', protocol='single', y='BLOCK',
                 idx=0, last='UNKNOWN', v3='UNKNOWN')
        req, rows = align(r, g, b, [a], [c])
        self.assertEqual(req['start']['actual'], [0, 1])
        self.assertEqual(rows[0]['extra']['last'], [0, 0])
        with self.assertRaises(ValueError):
            align(r, g, b, [a], [dict(c, idx=1)])

    def test_anchored_and_ambiguous(self):
        self.assertEqual(shared(4, [2, 0, 5], [4, 3, 6]),
                         ([3, 3], [[1, 1], [0, 0], [3, 3]]))
        self.assertEqual(shared(4, [3, 5], [5, 3]), ([2, 3], [[2, 3], [0, 1]]))
        with self.assertRaises(ValueError):
            shared(4, [1, 0], [4, 2])

    def test_scene_weight_and_unknown(self):
        def row(scene, extra, v3):
            return dict(scene=scene, extra=extra, v3=v3, last=v3, reason='test')
        uncertain = exact(1, 1)
        uncertain['actual'] = [0, 1]
        result = coverage([row('a', exact(1, 1), 'UNKNOWN'), row('a', uncertain, 'REJECT'),
                           row('b', exact(1, 0), 'UNKNOWN'), row('c', exact(0, 0), 'UNKNOWN'),
                           row('d', None, 'NA')], 'extra')
        self.assertEqual((result['n'], result['applicable'], result['nonempty']), (5, 4, 3))
        self.assertEqual(result['no_extra'], {'UNKNOWN': 1})
        self.assertEqual(result['actual']['full_v3'],
                         [{'UNKNOWN': 1}, {'UNKNOWN': 1, 'REJECT': 1}])
        self.assertEqual(result['actual']['scene_full_rate']['mean'], [.25, .5])


class SourceTest(unittest.TestCase):
    def test_source_balance(self):
        zero = {f'{k}_{i}': 0 for k in 'sf' for i in range(18)}
        for k in 'sf':
            zero.update({k+'_nearer_retained': 0, k+'_not_seen_retained': 0})
        first = dict(zero, s_old=0, f_old=0, s_new_kept=3, s_cap_total=0,
                     f_added=2, f_refresh=0, f_refresh_expired=0)
        then = dict(first, s_old=3, f_old=2, s_new_kept=0, s_0=1, s_8=1, s_9=1, s_cap_total=1,
                    f_added=0, f_11=1, f_6=1, f_refresh=1, f_refresh_expired=1)
        final = dict(surface=1, free=1)
        self.assertEqual(source_counts([first, then], final)['f_refresh'], 1)
        with self.assertRaises(ValueError):
            source_counts([first, dict(then, f_0=1)], final)

    def test_last_loss_after_rewrite(self):
        trace = np.zeros((49, 5, 4), bool)
        clear, domain, deny, fresh, live = trace.transpose(1, 0, 2)
        domain[:] = True
        clear[0, :3] = True
        domain[25, 0] = False
        deny[25, 0] = True
        deny[2, 1:3] = True
        clear[40, 1:] = True
        domain[40, 3] = False
        domain[45, 1] = False
        fresh[:] = clear & domain
        live[:25, 0] = live[:2, 1:3] = True
        live[40:45, 1] = live[40:, 2] = True
        windows = terminal(trace, np.array([7, 2, 0, 8]))
        self.assertEqual(windows['recent'].tolist(), [False, True, True, True])
        with self.assertRaises(ValueError):
            terminal(trace, np.array([7, 4, 0, 8]))

    def test_union_counts_once_per_request(self):
        trace = np.zeros((49, 5, 2), bool)
        trace[:, 1, 0] = trace[0, 0, 0] = trace[0, 3, 0] = True
        trace[:25, 4, 0] = True
        trace[48, 0, 1] = True  # clear but never in domain
        start, extra = exact(1, 0), exact(1, 0)
        start['sampled'] = extra['recent'] = extra['sampled'] = [1, 1]
        rows = [dict(idx=i, protocol='test', y='FREE', required=2, missing=2,
                     extra=extra, loss=dict(age=1, management=1)) for i in range(34)]
        tables = {}
        history_tables(np.arange(6).reshape(2, 3), np.array([True, False]),
                       np.tile([False, True], (34, 1)), trace, np.array([1, 8]),
                       dict(start=start), rows, tables)
        one = tables['test', 'FREE']
        self.assertEqual((one['start']['age'][1], one['action_start']['age'][1]), (1, 34))
        self.assertEqual((one['extra']['management'][8], one['action_extra']['management'][8]),
                         (1, 34))
