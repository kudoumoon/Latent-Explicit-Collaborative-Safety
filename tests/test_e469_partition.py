from unittest import TestCase

from experiments.E4_69_system.partition import check_links, role_of, usage


def row(i, src, **updates):
    r = dict(id=i, direction='P1', subset='main', protocol='round4',
             source_split=src, test_release='未签发')
    r.update(updates)
    return r


class Partition(TestCase):
    def test_mixed(self):
        self.assertEqual(role_of([row('x','train'),row('y','development')], set()), 'legacy_mixed')
        self.assertEqual(role_of([row('x','dev')], set()), 'original_dev')
        self.assertEqual(role_of([row('x','external')], set()), 'external_diagnostic')

    def test_protect_entire_pending_block(self):
        rows = [row('x','development'), row('y','development',protocol='continuous')]
        with self.assertRaises(ValueError):
            role_of(rows, {'x'})
        self.assertEqual(role_of(rows, {'x','y'}), 'pending_review')

    def test_release_change_requires_new_plan(self):
        with self.assertRaises(ValueError):
            role_of([row('x','external',test_release='new')], set())
        with self.assertRaises(ValueError):
            role_of([row('x','unknown')], set())

    def test_task_is_not_a_fold(self):
        a = row('x','train',direction='P0',protocol='main_train')
        b = row('y','train',direction='P0',protocol='different_depth')
        role = role_of([a,b], set())
        self.assertEqual(role, 'train_source')
        self.assertEqual([usage(role,x) for x in (a,b)], ['paired_regression','reference_only'])
        with self.assertRaises(ValueError):
            usage(role, row('y','train'))

    def test_links(self):
        rows = [dict(keys='lock:1;scene:s',block_id='x'),dict(keys='lock:2;scene:s',block_id='y')]
        with self.assertRaises(ValueError):
            check_links(rows)

    def test_p2_diagnostic(self):
        rows = [row('x','development',direction='P2',protocol=p)
                for p in ('observation','controlled_action')]
        self.assertEqual(role_of(rows, set()), 'p2_diagnostic')
        with self.assertRaises(ValueError):
            role_of(rows+[row('z','development')], set())
