"""Passive hooks. Forward always returns the original native result unchanged."""
from contextlib import contextmanager
from functools import partial

import torch

from experiments.E4_52_history_binding.protocol import check
from .manifest import NAMES, STREAMS, TAPS, SUB
from .pool import N, D, S, split_sources, map_sources


class Recorder:
    def __init__(self, windows):
        self.w = windows
        self.acc = {}
        self.data = {}
        self.err, self.vol, self.mass = [], [], []
        self.piece_error = []
        self.raw = {}
        self.layer = None
        self.position = 0
        self.bad = []
        self.previous = None

    def capture_input(self, layer, module, args, kwargs):
        if kwargs.get("ar_vision_inference"):
            check(kwargs["cache_vision"] and self.position == layer and not self.data, "block order")
            self.layer = layer
            if layer == 0:
                self.acc["start"] = self.w.measure(kwargs["img"])
                self.last = self.acc["start"]
            else:
                self.bad.append((self.previous != kwargs["img"]).sum())

    def record(self, tag, module, args, result):
        check(tag not in self.data and self.layer is not None, "unbound projection")
        self.data[tag] = result

    def branch(self, name, block, gate, side):
        inp = self.data["qkv"]
        q, k, v = [a[side][0].transpose(0, 1) for a in inp[:3]]
        ck, cv = inp[3:5]
        keys = torch.cat((ck, k), 1)
        values = torch.cat((cv, v), 1)
        y = inp[5][side]
        matrix = self.data["matrix"] if side else None
        module = block.img_attn_prope_proj if side else block.img_attn_proj
        self.raw[name] = dict(q=q.contiguous(), k=keys, v=values, y=y.contiguous(),
                              matrix=matrix, gate=gate.contiguous())
        pooled, vol, mass, err = split_sources(q, keys, values, y, self.w)
        pieces = map_sources(pooled, module, gate, matrix, self.w)
        actual = self.acc[name]
        gap = actual - pieces.sum(0)
        for sub, value in zip(SUB, [*pieces, gap], strict=True):
            self.acc[name+"."+sub] = value
        self.err.append(torch.cat((err, gap.square().sum()[None], actual.square().sum()[None])))
        self.piece_error.append(torch.stack([
            a.square().sum(1) for z in (gap, actual) for a in (z[:, :24576], z[:, 24576:])
        ]))
        self.vol.append(vol)
        self.mass.append(mass)

    def after(self, module, args, kwargs, result):
        if not kwargs.get("ar_vision_inference"):
            return
        i = self.layer
        mod = self.data["mod"].chunk(6, -1)
        a, b = mod[2], mod[5]
        check(a.shape == b.shape == (N, D), "gate layout")
        a, b = (v.reshape(4, S, D) for v in (a, b))
        self.bad.append((a != a[:, :1]).sum() + (b != b[:, :1]).sum())
        a, b = a[:, 0], b[:, 0]
        y = result[0]
        check(y.shape == (1, N, D), "unexpected output")
        with torch.autocast(device_type="cuda", enabled=False):
            def grow(z, gate):
                return (z.reshape(4, S, D)*gate.to(z.dtype)[:, None]).reshape_as(z)
            r, p, f = (self.data[k] for k in STREAMS[:3])
            rebuild = (kwargs["img"] + grow(r+p, a)) + grow(f, b)
            self.bad.append((rebuild != y).sum())
            remainder = (y.view(4, S, D).double() - kwargs["img"].view(4, S, D).double())
            for kind, tensor, gate in (("reg", r, a), ("cam", p, a), ("mlp", f, b)):
                z = tensor.view(4, S, D).double()*gate.double()[:, None]
                self.acc[f"{i}."+kind] = self.w.measure(z)
                remainder -= z
                del z
            self.acc[f"{i}.round"] = self.w.measure(remainder)
            self.previous = y.clone()
            if i == 33:
                self.last = self.w.measure(y)
            if i in TAPS:
                for side, kind in enumerate(STREAMS[:2]):
                    self.branch(f"{i}."+kind, module, a, side)
        self.data.clear()
        self.layer = None
        self.position += 1

    @contextmanager
    def attach(self, dit, hy):
        old_prope = hy.prope_qkv
        old_attention = hy.sequence_parallel_attention_vision

        def projection(*args, **kwargs):
            outputs = old_prope(*args, **kwargs)
            if self.layer in TAPS:
                (fn, width), = outputs[-1].keywords["func_size_pairs"]
                mat = fn.keywords["matrix"].reshape(4, S, 4, 4)
                self.bad.append((mat != mat[:, :1]).sum())
                self.data["matrix"] = mat[:, 0].contiguous()
            return outputs

        def attention(q, k, v, **kwargs):
            outputs = old_attention(q, k, v, **kwargs)
            if self.layer in TAPS:
                check(self.layer == kwargs["block_idx"] and kwargs["cache_vision"], "unexpected pass")
                c = kwargs["kv_cache"][self.layer]
                self.data["qkv"] = (q, k, v, c["k_txt"][0], c["v_txt"][0], outputs[:2])
            return outputs

        handles = []
        try:
            hy.prope_qkv = projection
            hy.sequence_parallel_attention_vision = attention
            for i, block in enumerate(dit.double_blocks):
                handles.append(block.register_forward_pre_hook(
                    partial(self.capture_input, i), with_kwargs=True))
                for mod, tag in (("img_mod", "mod"), ("img_attn_proj", "reg"),
                                 ("img_attn_prope_proj", "cam"), ("img_mlp", "mlp")):
                    handles.append(getattr(block, mod).register_forward_hook(partial(self.record, tag)))
                handles.append(block.register_forward_hook(self.after, with_kwargs=True))
            yield
        finally:
            for hook in handles:
                hook.remove()
            hy.prope_qkv = old_prope
            hy.sequence_parallel_attention_vision = old_attention

    def export(self):
        check(set(self.acc) == set(NAMES) and self.position == 34 and not self.data and
              len(self.bad) == 103 and not int(torch.stack(self.bad).sum()), "branch arithmetic")
        parts = torch.stack([self.acc[name] for name in NAMES])
        check(float((parts[:137].sum(0)-self.last).abs().max()) < 1e-8, "residual closure")
        err = torch.stack(self.err)
        check(bool((err[:, [1, 3]] > 0).all()), "degenerate projection")
        av = (err[:, 0]/err[:, 1]).sqrt()
        out = (err[:, 2]/err[:, 3]).sqrt()
        audit = torch.stack(self.mass)
        check(bool((audit[:, :, 4] > 0).all()) and
              float((audit[:, :, 3]/audit[:, :, 4]).sqrt().max()) < .05, "per-head AV")
        check(float(av.max()) < .05 and float(out.max()) < .05,
              f"AV precision audit {av.tolist()} {out.tolist()}")
        extra = dict(diag=err, split_error=torch.stack(self.piece_error),
                     volumes=torch.stack(self.vol), marginals=torch.stack(self.mass),
                     end=self.last)
        return parts.cpu().numpy(), {k: v.cpu().numpy() for k, v in extra.items()}
