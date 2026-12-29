"""Read-only verification of two-branch HY attention and extraction of new visual K/V.

Only used inside isolated single-process model workers. Intercept the native SDPA
arguments in the current forward and return the unmodified native output.
"""
from contextlib import contextmanager
from unittest.mock import patch


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(tensor, other):
    import torch
    return (tensor.shape == other.shape and tensor.dtype == other.dtype and
            tensor.device == other.device and torch.equal(tensor, other))


def packed(parts):
    import torch
    ordinary, projective = parts
    require(ordinary.ndim == 4 and ordinary.shape[0] == 1 and
            ordinary.shape == projective.shape and ordinary.dtype == projective.dtype and
            ordinary.device == projective.device, "expected paired ordinary and projective heads")
    return torch.cat((ordinary, projective), dim=0).transpose(1, 2)


def checked_sequence(actual, text, past, current):
    """Check ordering and lengths against the tensors as consumed by the kernel."""
    start = 0
    for part in (text.expand(2, -1, -1, -1), past, current):
        if part is not None:
            end = start+part.shape[2]
            require(same(actual[:, :, start:end], part), "incorrect key/value segment")
            start = end
    require(start == actual.shape[2], "extra key/value tokens")


@contextmanager
def audit_vision(module, cache, *, writing, prefix, count, layers=54, retain=False):
    """Optionally retain only the current positions at each layer, before concatenation."""
    import torch.nn.functional as functional
    require(len(cache) == layers and count > 0 and prefix >= 0 and
            not (writing and prefix), "attention contract")
    primary = module.sequence_parallel_attention_vision
    sdpa = functional.scaled_dot_product_attention
    visits, block_kv = [], []

    def observe(q, k, v, *, block_idx, kv_cache, cache_vision):
        require(block_idx == len(visits) < layers and kv_cache is cache and
                cache_vision is writing, "layer or cache identity")
        layer = cache[block_idx]
        current = (packed(k), packed(v))
        require(current[0].shape[2] == count and current[0].shape == current[1].shape,
                "current block length")
        active = False

        def verified(query, key, value, *, dropout_p, is_causal):
            nonlocal active
            require(not active and dropout_p == 0. and is_causal is False and
                    same(query, packed(q)), "unexpected attention kernel")
            for actual, part, label in zip((key, value), current, ("k", "v"), strict=True):
                past = layer[label+"_vision"]
                require((past is None) if prefix == 0 else
                        (past is not None and past.shape[2] == prefix), "prefix length")
                checked_sequence(actual, layer[label+"_txt"], past, part)
            active = True
            return sdpa(query, key, value, dropout_p=dropout_p, is_causal=is_causal)

        with patch.object(functional, "scaled_dot_product_attention", verified):
            result = primary(q, k, v, block_idx=block_idx, kv_cache=kv_cache,
                             cache_vision=cache_vision)
        require(active, "layer did not reach native SDPA")
        if writing:
            for name, x in zip(("k_vision", "v_vision"), current, strict=True):
                require(same(result[2][name], x), "different data in output cache")
        if retain:
            block_kv.append(dict(k_vision=current[0], v_vision=current[1],
                                 k_txt=layer["k_txt"], v_txt=layer["v_txt"]))
        visits.append(block_idx)
        return result

    with patch.object(module, "sequence_parallel_attention_vision", observe):
        yield block_kv
    require(visits == list(range(layers)), "missing layer")
