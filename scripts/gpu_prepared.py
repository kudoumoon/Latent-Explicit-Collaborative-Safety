"""Acquire a LECS GPU from a CPU-prepared, single-process Python worker.

Preparation must not call CUDA. The kernel drops project locks at process
exit. No CLI subprocess or project lease may be nested under this entry.
"""
import ctypes as c
import json
import os
from pathlib import Path
import time

from experiments.E4_27_binding.capacity import Device, MIB, checked
from scripts.gpu_lease import acquire


_LEASE = []


def prepared(control, card, task, need_mib, estimate, wait=7200):
    """Time from a validated payload in host memory to an initialized CUDA context."""
    import torch

    if (card not in (0, 1) or _LEASE or torch.cuda.is_initialized()
            or not 0 < wait <= 7200 or min(need_mib, estimate) <= 0):
        raise ValueError('one prepared process per lease, positive resource request required')
    control = Path(control)
    uuid = json.loads((control/'gpu-reserve/config.json').read_bytes())['devices'][str(card)]
    lib = c.CDLL('libnvidia-ml.so.1')
    checked(lib.nvmlInit_v2())
    try:
        device = Device(lib, card)
        if device.uuid != uuid:
            raise RuntimeError('device registration changed')
        start = time.monotonic()
        _LEASE.extend(acquire(control, {card: device}, need_mib*MIB, wait, 0, estimate, task))
        granted = time.monotonic()
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        torch.cuda.init()
        free, _ = torch.cuda.mem_get_info()
        sample = device.sample(os.getpid())
        if torch.cuda.device_count() != 1 or sample.owned == 0:
            raise RuntimeError('CUDA context not on the registered device')
        return dict(card=card, task=task, waited=granted-start, ready=time.monotonic()-granted,
                    free_bytes=free, uuid=uuid, peers=len(sample.peers),
                    need_mib=need_mib, estimate=estimate, utc=time.time())
    finally:
        checked(lib.nvmlShutdown())
