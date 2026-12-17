"""Read-only block capture. No dependency on a benchmark, risk head or sampler."""
from contextlib import ExitStack, contextmanager


@contextmanager
def capture(blocks, layers, shape):
    if not layers or len(set(layers)) != len(layers) or any(i not in range(len(blocks)) for i in layers):
        raise ValueError("Invalid block indices")
    seen = {}

    def recorder(index):
        def hook(module, args, output):
            tensor = output[0]
            if index in seen or tuple(tensor.shape) != shape:
                raise ValueError(f"Duplicate or unexpected output at {index}: {tensor.shape}")
            seen[index] = tensor.detach().clone()
        return hook

    with ExitStack() as stack:
        for i in layers:
            stack.callback(blocks[i].register_forward_hook(recorder(i)).remove)
        yield seen
    if list(seen) != list(layers):
        raise ValueError(f"Missing or unordered blocks: {list(seen)}")
