import unittest

from experiments.E4_69_system.admission import audit


class Metadata(unittest.TestCase):
    def test_linked(self):
        rows = [dict(id=str(i), direction='P1', block_id='b', related_group='g',
                     source_split=s, block_splits='dev|train', test_release='未签发')
                for i, s in enumerate(('train', 'dev'))]
        inventory = {'0':'P1', '1':'P1'}
        self.assertEqual(audit(rows, inventory)['by_block'], {'dev|train':1})
        rows[0]['block_id'] = 'other'
        with self.assertRaises(ValueError):
            audit(rows, inventory)
