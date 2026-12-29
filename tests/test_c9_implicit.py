import unittest

import numpy as np
import torch

from experiments.E4_67C9_motion.design import predict
from experiments.E4_67C9_motion.extract import summarize


class TemplateTest(unittest.TestCase):
    def test_same_address_different_content(self):
        rng = np.random.default_rng(16)
        t = torch.as_tensor(rng.normal(size=(13, 30, 52, 4)), dtype=torch.bfloat16)
        sites = np.zeros((13, 30, 52), dtype=np.int32)
        sites[:, 5, 4] = 16
        q = summarize({'H': -t, 'Z': t}, t, sites)
        np.testing.assert_array_equal(q['H_local'], -q['template_local'])
        np.testing.assert_array_equal(q['Z_side'], q['template_side'])
        self.assertEqual(q['address'].shape, (65,))

    def test_substitution(self):
        rng = np.random.default_rng(7)
        geo = {k: rng.normal(size=(15, 7, 3)) for k in ('actions', 'local', 'wrong')}
        y = rng.integers(0, 2, size=(10, 7))
        extra = {k: rng.normal(size=(15, 21)) for k in
                 ('template_local', 'template_side', 'address')}
        for key in ('H', 'Z'):
            for tag in ('global', 'local', 'side', 'side_global'):
                extra[key+'_'+tag] = rng.normal(size=(15, 20))
            extra[key+'_shift'] = extra[key+'_local']
            extra[key+'_side_shift'] = extra[key+'_side']
        result = {k: v for _, d, _ in predict(geo, y, 'B', extra) for k, v in d.items()}
        for tag in ('H_local', 'H_side', 'Z_local', 'Z_side'):
            np.testing.assert_allclose(result[tag], result[tag+'_replace'], atol=1e-12)
        self.assertEqual(len(result), 19)
