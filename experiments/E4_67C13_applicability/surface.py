"""Unsigned geometric distances at a given instant, in the rigid actor's frame."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np


_kernel = None


def build(directory):
    """Compile and load the CPU evaluator. Keep the binary in a fresh subdirectory."""
    global _kernel
    binary = Path(tempfile.mkdtemp(prefix="surface_", dir=directory)) / "surface.so"
    source = Path(__file__).resolve().with_suffix(".cpp")
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
         str(source), "-o", str(binary)],
        check=True,
    )
    kernel = ctypes.CDLL(str(binary.resolve())).surface_distance
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = (array, ctypes.c_size_t, array, ctypes.c_size_t, ctypes.c_int, array)
    kernel.restype = ctypes.c_int
    _kernel = kernel
    return binary


def _array(value, tail, name):
    array = np.asarray(value)
    if array.ndim != 1 + len(tail) or array.shape[1:] != tail or array.dtype.kind not in "fiu":
        raise ValueError(f"expected {name} to be a real array of shape (N, *{tail})")
    array = np.require(array, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite {name}")
    return array


def _evaluate(tri, query, dimensions):
    tri = _array(tri, (3, 3), "tri")
    q = _array(query, (dimensions,), "query")
    if not len(tri):
        raise ValueError("empty surface")
    out = np.empty(len(q), dtype=np.float64)
    if not len(q):
        return out
    if _kernel is None:
        # Linux keeps the loaded shared object mapped after temporary file removal.
        with tempfile.TemporaryDirectory() as directory:
            build(directory)
    status = _kernel(tri, len(tri), q, len(q), dimensions, out)
    if status not in (0, 2):
        raise RuntimeError(f"surface distance failed with status {status}")
    if status == 2 or not np.isfinite(out).all():
        raise FloatingPointError("FP64 range error in surface distance")
    return out


def distance(tri, q):
    """(M,3,3) triangles, (N,2) xy -> (N,) distance to axis z in [0.7,1.3]."""
    return _evaluate(tri, q, 2)


def point_distance(tri, xyz):
    """(M,3,3) triangles, (N,3) points -> (N,) distance to the nearest face."""
    return _evaluate(tri, xyz, 3)
