import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_67C22_segment import layer


class LayerTest(unittest.TestCase):
    def test_original_order_and_stop(self):
        risk = np.zeros((2, 34, 2))
        risk[:, 1] = np.nan
        risk[0, 31:, 1] = .1
        risk[0, 6, 1] = .2
        selected, tied = layer.schedule(risk)
        np.testing.assert_array_equal(np.flatnonzero(selected[0, :, 0]), [0, 2, 3, 4])
        np.testing.assert_array_equal(np.flatnonzero(selected[0, :, 1]), [6, 31, 32, 33])
        np.testing.assert_array_equal(tied, [[True, False], [True, True]])
        self.assertFalse(selected[:, 1].any())
        risk[0, 7, 1] = np.nan
        with self.assertRaises(ValueError):
            layer.schedule(risk)

    def test_mirror_labels_and_exclusions(self):
        labels = np.full((2, 34), 'FREE', dtype='U7')
        labels[0, 6], labels[1, 33] = 'BLOCK', 'BLOCK'
        labels[0, 7], labels[0, 21] = 'CONTACT', 'BLOCK'
        labels[1, 9], labels[1, 23] = 'BLOCK', 'BLOCK'
        np.testing.assert_array_equal(layer.mirrors(labels), [[0, 1], [6, 33], [20, 19]])

    def test_ceiling_is_per_history(self):
        mask = np.array([[1, 1, 1, 1, 1, 1], [0, 1, 0, 0, 0, 0]], bool)
        self.assertEqual(layer.ceiling(mask), 5)

    def test_group_weighted_changes_and_zero_block_group(self):
        block = np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0], [0, 0, 0]], bool)
        old = np.zeros_like(block)
        old[2, 0] = True
        new = np.zeros_like(block)
        new[0, :2] = True
        result = layer.paired(new, old, block, np.array([2, 2, 5, 8]))
        self.assertEqual((result['gain'], result['loss']), (2, 1))
        self.assertEqual(result['macro_delta'], -.25)
        self.assertEqual(result['leave_one'], [-1., .5])
        self.assertEqual(result['group_tie'], 0)
        new[3, 0] = True
        with self.assertRaises(ValueError):
            layer.paired(new, old, block, np.array([2, 2, 5, 8]))

    def test_prediction_seal_precedes_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            x = dict(keys=np.array(['000']), score=np.array([np.nan, .4]))

            def inspect(path, data):
                self.assertEqual(path, root)
                self.assertTrue((root/'predictions.npz').is_file())
                np.testing.assert_array_equal(data['score'], x['score'])
                raise ValueError('stop before scoring')

            with patch.object(layer, 'plan', return_value=x), patch.object(
                    layer, 'outcomes', side_effect=inspect):
                with self.assertRaisesRegex(ValueError, 'stop before scoring'):
                    layer.main(root, root, root, root)
            self.assertFalse((root/'done.json').exists())
            path = root/'predictions.npz'
            pin = layer.digest(path)
            path.write_bytes(path.read_bytes()+b'X')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                layer.fields(path, pin, ('score',))


if __name__ == '__main__':
    unittest.main()
