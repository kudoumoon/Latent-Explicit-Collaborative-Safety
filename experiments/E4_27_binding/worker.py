"""Preserve frozen arithmetic. In stream mode transfer BF16 blocks without truncation."""
import ctypes
import os
import signal
import sys


def stage(block):
    # Keep the sole host copy alive. A module must be called through __call__.
    slots = [(param, param.detach()) for param in block.parameters()]
    if not slots or any(t.device.type != 'cpu' for _, t in slots):
        raise ValueError('expected a host block')
    def enter(module, args):
        for param, host in slots:
            param.data = host.to('cuda')
    def leave(module, args, output):
        for param, host in slots:
            param.data = host
    block.register_forward_pre_hook(enter)
    block.register_forward_hook(leave, always_call=True)


def streamed_load(cls, cfg, checkpoint, dtype, action=False):
    import torch
    from safetensors import safe_open
    from experiments.E4_01_dit import run as core
    if not action:
        net = core.load(cls, cfg, checkpoint, dtype, action)
        if os.environ.get('E427_SHARED_UUID') and cfg == 'vae':
            # Prediction calls encode only. Keep the full frozen decoder on the
            # host and release its cached CUDA segments before video encoding.
            net.decoder.cpu()
            torch.cuda.empty_cache()
            print('VAE decoder on host', torch.cuda.memory_reserved(), flush=True)
        return net
    core.require(cfg == 'transformer/480p_i2v' and dtype == core.DT, 'native HY only')
    with torch.device('meta'):
        net = cls.from_config(cls.load_config(str(core.RUNTIME / cfg)))
        net.add_action_parameters()
    core.require(not list(net.buffers()) and len(net.double_blocks) == 54, 'architecture')
    net.to(dtype=dtype).to_empty(device='cpu')
    params = dict(net.named_parameters())
    with safe_open(str(core.WEIGHTS/checkpoint), framework='pt') as f:
        core.require(set(params) == set(f.keys()), 'checkpoint identity')
        for key, param in params.items():
            raw = f.get_tensor(key)
            core.require(raw.dtype == torch.float32 and raw.shape == param.shape, key)
            param.copy_(raw.to(dtype))
    net.eval().requires_grad_(False)
    for key, param in params.items():
        if not key.startswith('double_blocks.'):
            param.data = param.data.to('cuda')
    for block in net.double_blocks:
        stage(block)
    core.log(module=cfg, tensors=len(params), dtype=str(dtype))
    return net


def staged_text(pipe, original_text):
    """Use the frozen text routine with only its FP16 layer placement changed."""
    import torch

    class Loader:
        @staticmethod
        def _load_text_encoders(path, device):
            enc, other = pipe._load_text_encoders(path, torch.device('cpu'))
            model = enc.model
            if len(model.layers) != 28 or enc.dtype != torch.float16 or other is not None:
                raise ValueError('unexpected text encoder')
            for name, child in model.named_children():
                if name != 'layers':
                    child.to(device)
            for layer in model.layers:
                stage(layer)
            return enc, other

    return original_text(Loader)


def main(task):
    # Fail closed if the NVML monitor dies, including during module loading.
    expected = int(os.environ['E427_MONITOR_PID'])
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != expected:
        raise RuntimeError('missing supervisor')
    import torch
    mode = os.environ['E427_MODE']
    if mode not in ('resident', 'stream') or torch.cuda.device_count() != 1:
        raise ValueError('device or mode')
    free, total = torch.cuda.mem_get_info(0)
    cap, gate = (18, 27) if mode == 'stream' else (35, 41)
    shared = os.environ.get('E427_SHARED_UUID')
    if shared:
        if mode != 'stream' or os.environ['CUDA_VISIBLE_DEVICES'] != shared:
            raise RuntimeError('shared device mismatch')
        cap, gate = (4 if task == 'official' else 14.5), 21
    if free < gate*2**30:
        raise RuntimeError('insufficient post-context margin')
    torch.cuda.set_per_process_memory_fraction(cap*2**30/total, 0)
    print('mode', mode, 'allocator cap GiB', cap, 'free', free, flush=True)
    if task == 'official':
        from . import official
        official.main()
    elif task == 'capture':
        from . import capture
        if mode == 'stream':
            capture.old.load = streamed_load
        if shared:
            original_text = capture.old.base.text
            capture.old.base.text = lambda pipe: staged_text(pipe, original_text)
        capture.replay(stream=mode == 'stream')
    else:
        raise ValueError(task)
    print('peak reserved', torch.cuda.max_memory_reserved(0), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
