import unittest

import torch

from experiments.E4_68M_relations.stream_kv import inspect_write, compare


class FakeBlock(torch.nn.Module):
    def forward(self,x,**kwargs):
        if not kwargs['ar_vision_inference']:
            return x+2
        return x+1,dict(k_vision=x,v_vision=x)


class Stream(unittest.TestCase):
    def test_only_returns_change(self):
        layers = [FakeBlock() for _ in range(3)]

        def run():
            h = torch.zeros(1)
            for j,block in enumerate(layers):
                h = block(h,ar_vision_inference=False)
                h,kv = block(h,ar_vision_inference=True,cache_vision=True,block_idx=j)
                self.assertTrue(all(v is None for v in kv.values()))
            return h
        self.assertEqual(inspect_write(layers,run).item(),9.)
        self.assertTrue(all(not m._forward_hooks for m in layers))
        with self.assertRaisesRegex(ValueError,'unexpected vision'):
            inspect_write(layers,lambda: layers[1](torch.zeros(1),ar_vision_inference=True,
                                                    cache_vision=False,block_idx=0))
        self.assertTrue(all(not m._forward_hooks for m in layers))

    def test_bitwise_zero_and_shape(self):
        x = {name:torch.zeros(13,1,dtype=torch.bfloat16) for name in ('Z','B9','B21','H')}
        compare(x,x)
        with self.assertRaisesRegex(ValueError,'bitwise'):
            compare(x,dict(x,B9=-x['B9']))
        with self.assertRaisesRegex(ValueError,'bitwise'):
            compare(x,dict(x,Z=x['Z'][:5]))
