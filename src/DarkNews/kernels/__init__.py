"""Matrix-element kernels exported by the Mathematica notebooks in mathematica/.

Each kernel has two implementations of the same expressions:

  * Python (numpy): upscattering_helicity_amplitudes.py and decay_kernel.py are copies of the
    files in mathematica/output. They are generated code: to change them, edit the notebooks,
    evaluate them, and copy the output here. tests/test_kernels.py checks that the copies are in sync.
  * Compiled (Cython): _upscattering_c and _decay_c are built at installation from sources that
    cython_source.py writes from the Python kernels.

The functions of this module use the compiled kernels if they are available and fall back to the
Python ones otherwise: if the extensions were not built, if the arguments are not what the compiled
kernels accept (e.g., complex kinematics or arrays of masses), or if the compiled evaluation raises.
The choice can be forced with use_compiled(False), or with DARKNEWS_KERNELS=python in the environment.
"""

import logging
import os

import numpy as np

from .decay_kernel import kernel as decay_kernel_python
from .upscattering_helicity_amplitudes import helicity_amplitudes as upscattering_helicity_amplitudes_python

logger = logging.getLogger("logger." + __name__)

try:
    from . import _decay_c, _upscattering_c

    HAVE_COMPILED = True
except ImportError:  # not built, or built for another interpreter
    _decay_c = _upscattering_c = None
    HAVE_COMPILED = False

_enabled = HAVE_COMPILED and os.environ.get("DARKNEWS_KERNELS", "").lower() != "python"
_reported = set()


class _NotSupported(Exception):
    """The arguments are valid for the Python kernels only."""


def use_compiled(flag=True):
    """Choose the compiled (True) or the Python (False) kernels. Returns the previous choice."""
    global _enabled
    previous = _enabled
    if flag and not HAVE_COMPILED:
        logger.warning("The compiled kernels are not available. Using the Python kernels.")
    _enabled = bool(flag) and HAVE_COMPILED
    return previous


def backend():
    """'compiled' or 'python': the kernels in use."""
    return "compiled" if _enabled else "python"


def _report(name, error):
    """Warn once per kernel and kind of error that the compiled evaluation failed."""
    key = (name, type(error).__name__)
    if key not in _reported:
        _reported.add(key)
        logger.warning(f"The compiled {name} kernel failed ({type(error).__name__}: {error}). Falling back to the Python kernel.")


def _real_arrays(*args):
    """Broadcast real arguments to contiguous 1D float arrays. Returns the arrays and the common shape."""
    arrays = [np.asarray(x) for x in args]
    if any(a.dtype.kind not in "fiu" for a in arrays):
        raise _NotSupported("arguments that are not real numbers")
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    return [np.ascontiguousarray(np.broadcast_to(a, shape), dtype=np.float64).reshape(-1) for a in arrays], shape


def _real_scalar(x):
    if np.ndim(x) != 0 or np.asarray(x).dtype.kind not in "fiu":
        raise _NotSupported("a parameter that is not a real scalar")
    return float(x)


def _shaped(values, shape):
    return values.reshape(shape) if shape else values[0]


def upscattering_helicity_amplitudes(a2p, a2m, a3p, a3m, a4p, a4m, w1, ch, sh, h=None):
    """Basis amplitudes of upscattering, keyed by (target helicity in, target helicity out, HNL helicity).

    The arguments are those of upscattering_helicity_amplitudes_python. If the HNL helicity h is
    given, only the four configurations of that helicity are returned.
    """
    if _enabled:
        try:
            arrays, shape = _real_arrays(a2p, a2m, a3p, a3m, a4p, a4m, w1, ch, sh)
            amps = {}
            for hel in (-1, 1) if h is None else (int(h),):
                out = _upscattering_c.helicity_amplitudes(*arrays, hel)
                for k, (l2, l4) in enumerate(_upscattering_c.CONFIGS):
                    amps[(l2, l4, hel)] = [_shaped(row, shape) for row in out[k]]
            return amps
        except _NotSupported:
            pass
        except Exception as error:
            _report("upscattering", error)
    amps = upscattering_helicity_amplitudes_python(a2p, a2m, a3p, a3m, a4p, a4m, w1, ch, sh)
    return amps if h is None else {key: value for key, value in amps.items() if key[2] == h}


def decay_kernel(t, u, m1, m2, m3, m4, h, sk3, sk4, epsS, scalar=True, dipole=True):
    """K[A][B] of N -> ell- ell+ N' for a parent of helicity h. The arguments are those of decay_kernel_python."""
    if _enabled:
        try:
            arrays, shape = _real_arrays(t, u, sk3, sk4, epsS)
            masses = [_real_scalar(m) for m in (m1, m2, m3, m4, h)]
            K = [[0] * 10 for _ in range(10)]
            for A, B, values in _decay_c.kernel(arrays[0], arrays[1], *masses, *arrays[2:], bool(scalar), bool(dipole)):
                K[A][B] = _shaped(values, shape)
                if A != B:
                    K[B][A] = np.conj(K[A][B]) if np.iscomplexobj(K[A][B]) else K[A][B]
            return K
        except _NotSupported:
            pass
        except Exception as error:
            _report("decay", error)
    return decay_kernel_python(t, u, m1, m2, m3, m4, h, sk3, sk4, epsS, scalar=scalar, dipole=dipole)


__all__ = [
    "HAVE_COMPILED",
    "backend",
    "decay_kernel",
    "decay_kernel_python",
    "upscattering_helicity_amplitudes",
    "upscattering_helicity_amplitudes_python",
    "use_compiled",
]
