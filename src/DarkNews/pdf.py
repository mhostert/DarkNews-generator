"""Parton distribution function (PDF) interface for the DIS scattering regime.

DarkNews does not ship a PDF set. This module defines a small backend-agnostic
interface so a real set (via LHAPDF, a bundled grid, etc.) can be plugged in, plus
the electromagnetic structure-function combination used by the dipole-portal DIS
cross section.

Design goals:
  * keep the physics code (amplitudes.py) independent of *which* PDF set is used;
  * make the missing-PDF case fail loudly with an actionable message rather than
    silently returning wrong numbers.

Typical use -- :func:`mkPDF` picks the fastest backend that can actually supply the
requested set (LHAPDF if available, else the pure-Python ``parton``)::

    from DarkNews import pdf
    pdf.install_set("CT18NNLO")        # once: download the grid (opt-in, never automatic)
    myset = pdf.mkPDF("CT18NNLO")      # cached; pass backend= to pin one explicitly

Quark flavor convention follows the PDG/LHAPDF parton id:
    1 = d, 2 = u, 3 = s, 4 = c, 5 = b   (negative ids are antiquarks, 21 = gluon)
"""

import logging
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

logger = logging.getLogger("logger." + __name__)

# Squared electric charges of the quarks, keyed by |PDG id|.
QUARK_CHARGE2 = {
    1: 1.0 / 9.0,  # d
    2: 4.0 / 9.0,  # u
    3: 1.0 / 9.0,  # s
    4: 4.0 / 9.0,  # c
    5: 1.0 / 9.0,  # b
}

# Active quark flavors summed over in the structure function (add top only if a
# set/scale ever warrants it -- irrelevant at neutrino-telescope energies).
DIS_FLAVORS = (1, 2, 3, 4, 5)


class PDFSet(ABC):
    """Backend-agnostic PDF interface.

    Concrete subclasses only need to implement :meth:`xfxQ2`, returning
    ``x * f(x, Q2)`` for a given parton id, exactly as LHAPDF does. Everything
    else (isospin rotation to the neutron, the EM structure function) is built on
    top of that single method.
    """

    @abstractmethod
    def xfxQ2(self, pid, x, Q2):
        """Return x*f(x, Q2) for parton ``pid``. x, Q2 may be arrays."""
        raise NotImplementedError

    def fxQ2(self, pid, x, Q2):
        """Return the bare density f(x, Q2) = xfxQ2 / x."""
        return self.xfxQ2(pid, x, Q2) / x


class LHAPDFSet(PDFSet):
    """Adapter around an LHAPDF set (optional dependency).

    Example:
        >>> pdf = LHAPDFSet("CT18NNLO")          # requires lhapdf + the set installed
    """

    def __init__(self, name, member=0):
        try:
            import lhapdf
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "LHAPDFSet requires the 'lhapdf' Python bindings and the requested PDF set. "
                "Install LHAPDF (https://lhapdf.hepforge.org/) and the set, or supply a "
                "CallablePDF / custom PDFSet instead."
            ) from exc
        self.name = name
        self._pdf = lhapdf.mkPDF(name, member)
        # LHAPDF's Python API is scalar; vectorize once here rather than per call.
        self._xfxQ2 = np.vectorize(self._pdf.xfxQ2, otypes=[float])

    def xfxQ2(self, pid, x, Q2):
        return self._xfxQ2(int(pid), x, Q2)


class PartonPDFSet(PDFSet):
    """Adapter around the pure-Python ``parton`` package (recommended backend).

    ``parton`` (https://github.com/DavidMStraub/parton) reads standard LHAPDF grid
    files with no C++/LHAPDF or TensorFlow dependency. Install it and a set with::

        pip install "DarkNews[dis]"        # or: pip install parton
        python -m parton update               # fetch the index of available sets (once)
        python -m parton install -y CT18NNLO  # download a grid set (once)

    Example:
        >>> pdf = PartonPDFSet("CT18NNLO")
    """

    def __init__(self, name, member=0, pdfdir=None):
        try:
            import parton
        except ImportError as exc:
            raise ImportError(
                "PartonPDFSet requires the 'parton' package. Install it with "
                '`pip install "DarkNews[dis]"` (or `pip install parton`) and a PDF set '
                "with `python -m parton update && python -m parton install -y <name>` "
                "(or DarkNews.pdf.install_set(<name>))."
            ) from exc
        self.name = name
        self._pdf = parton.mkPDF(name, member, pdfdir=pdfdir)

    def xfxQ2(self, pid, x, Q2):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        Q2 = np.atleast_1d(np.asarray(Q2, dtype=float))
        x, Q2 = np.broadcast_arrays(x, Q2)
        # parton 0.2.2 casts size-1 results with float(), which raises on numpy>=2.
        # Pad scalar calls to size 2 and use grid=False for element-wise evaluation.
        pad = x.size == 1
        if pad:
            x, Q2 = np.repeat(x, 2), np.repeat(Q2, 2)
        res = np.asarray(self._pdf.xfxQ2(int(pid), x, Q2, grid=False), dtype=float)
        return res[0] if pad else res


# Backends in preference order. lhapdf is the fastest (compiled) but is not
# pip-installable; parton is pure Python and is what `DarkNews[dis]` installs.
BACKENDS = ("lhapdf", "parton")

_BACKEND_CLASSES = {"lhapdf": LHAPDFSet, "parton": PartonPDFSet}


def _build(backend, name, member, pdfdir):
    """Construct one backend, passing pdfdir only to the backend that takes it."""
    cls = _BACKEND_CLASSES[backend]
    if backend == "parton":
        return cls(name, member=member, pdfdir=pdfdir)
    return cls(name, member=member)


@lru_cache(maxsize=None)
def _mkPDF_cached(name, member, backend, pdfdir):
    """Cached constructor. Loading a set re-reads its grid files, and the DIS
    integrand asks for the set once per phase-space batch, so this matters."""
    if backend is not None:
        if backend not in _BACKEND_CLASSES:
            raise ValueError(f"Unknown PDF backend {backend!r}; choose from {BACKENDS} or None to auto-select.")
        return _build(backend, name, member, pdfdir)

    # Auto-select: a backend counts as usable only if the *set* also loads, so a
    # present-but-empty LHAPDF install correctly falls through to parton.
    failures = []
    for candidate in BACKENDS:
        try:
            pdf = _build(candidate, name, member, pdfdir)
        except Exception as exc:
            failures.append(f"  {candidate}: {type(exc).__name__}: {exc}")
            continue
        logger.debug("PDF set %r loaded via the %r backend.", name, candidate)
        return pdf

    raise RuntimeError(
        f"Could not load the PDF set {name!r} with any available backend.\n"
        + "\n".join(failures)
        + "\n\nInstall a pure-Python backend and the set with:\n"
        + '    pip install "DarkNews[dis]"\n'
        + f"    python -m parton update && python -m parton install -y {name}\n"
        + "or use LHAPDF (https://lhapdf.hepforge.org/) if you prefer the compiled backend. "
        + "DarkNews does not bundle PDF sets."
    )


def mkPDF(name, member=0, backend=None, pdfdir=None):
    """Load a PDF set, preferring the fastest backend that can actually provide it.

    Args:
        name (str): PDF set name, e.g. ``"CT18NNLO"``.
        member (int): set member (0 is the central value).
        backend (str, optional): force ``"lhapdf"`` or ``"parton"``. Defaults to
            None, which tries each of :data:`BACKENDS` in order and uses the first
            that loads the set. Pin this when you need reproducibility across
            machines with different backends installed.
        pdfdir (str, optional): grid directory, honoured by the parton backend.

    Returns:
        PDFSet: a ready-to-use set.

    Raises:
        RuntimeError: if no backend can supply the set (the message lists what each
            backend complained about, plus the commands to install one).

    Results are cached, so repeated calls with the same arguments are free.
    """
    return _mkPDF_cached(name, member, backend, pdfdir)


def install_set(name, pdfdir=None):
    """Download a PDF grid set via ``parton``'s installer.

    PDF sets are large and separately licensed, so DarkNews never bundles or
    silently downloads them -- call this explicitly, once, to fetch one.

    Args:
        name (str): PDF set name, e.g. ``"CT18NNLO"``.
        pdfdir (str, optional): directory to install into (parton's default if None).

    Raises:
        RuntimeError: if the download fails (stderr from the installer is included).
    """
    base = [sys.executable, "-m", "parton"]
    if pdfdir is not None:
        # keep the index next to the sets, so a custom directory is self-contained;
        # parton does not create the directory itself
        os.makedirs(pdfdir, exist_ok=True)
        base += ["--pdfdir", str(pdfdir), "--listdir", str(pdfdir)]
    # Two steps, both needed on a machine that has never used parton: `update` fetches the
    # index of available sets (without it `install` dies on a missing pdfsets.index), and
    # `install -y` skips a confirmation prompt that would otherwise wait on stdin.
    for step in (["update"], ["install", "-y", name]):
        cmd = base + step
        logger.info("Installing PDF set %r: %s", name, " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to install PDF set {name!r}: `{' '.join(step)}` exited {proc.returncode}.\nstdout: {proc.stdout}\nstderr: {proc.stderr}")
    # A freshly installed set invalidates earlier "not found" outcomes.
    _mkPDF_cached.cache_clear()


class CallablePDF(PDFSet):
    """Wrap any callable ``f(pid, x, Q2) -> x*f(x, Q2)`` as a PDFSet."""

    def __init__(self, func):
        self._func = func

    def xfxQ2(self, pid, x, Q2):
        return self._func(pid, x, Q2)


class UnavailablePDF(PDFSet):
    """Default placeholder used when no PDF set has been provided.

    Any attempt to evaluate it raises, so a DIS calculation cannot silently run
    with a missing/zero PDF. Replace it with a real set from :func:`mkPDF` (or any
    :class:`PDFSet`) by assigning to the target's ``.pdf`` attribute.
    """

    def xfxQ2(self, pid, x, Q2):
        raise NotImplementedError(
            "No PDF set configured for the DIS regime. Provide one with "
            "DarkNews.pdf.mkPDF('CT18NNLO') and assign it to the target's `.pdf` attribute "
            "(install a set first with DarkNews.pdf.install_set). DarkNews does not bundle PDF sets."
        )


def _neutron_from_proton(pid):
    """Isospin map p<->n: u<->d (and ubar<->dbar); other flavors unchanged."""
    if abs(pid) == 1:
        return 2 * np.sign(pid) if pid != 0 else 2
    if abs(pid) == 2:
        return 1 * np.sign(pid) if pid != 0 else 1
    return pid


def em_structure_function(pdf, x, Q2, Z, N):
    """Electromagnetic structure combination summed over a nucleus.

    Returns  sum_q e_q^2 * [ Z (q_p + qbar_p) + N (q_n + qbar_n) ](x, Q2),

    i.e. the F2-like quark+antiquark charge-weighted sum entering the dipole-portal
    DIS cross section (paper: sum_i e_i^2 q_i(x)). The neutron distributions are
    obtained from the proton set by isospin (u<->d). Vectorized over x, Q2.

    Args:
        pdf (PDFSet): proton PDF set.
        x, Q2 (array): Bjorken x and momentum transfer squared [GeV^2].
        Z, N (int): proton and neutron numbers of the target nucleus.
    """
    x = np.asarray(x, dtype=float)
    Q2 = np.asarray(Q2, dtype=float)
    total = np.zeros(np.broadcast(x, Q2).shape)
    for q in DIS_FLAVORS:
        e2 = QUARK_CHARGE2[q]
        # proton: quark q and antiquark -q
        fp = pdf.fxQ2(q, x, Q2) + pdf.fxQ2(-q, x, Q2)
        # neutron via isospin rotation of the proton set
        fn = pdf.fxQ2(_neutron_from_proton(q), x, Q2) + pdf.fxQ2(_neutron_from_proton(-q), x, Q2)
        total = total + e2 * (Z * fp + N * fn)
    return total
