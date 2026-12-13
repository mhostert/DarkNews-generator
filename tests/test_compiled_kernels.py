#!/usr/bin/env python3
"""The compiled kernels against the Python kernels, and the fallback from one to the other.

DarkNews.kernels holds two implementations of the same expressions: the Python files exported by
the notebooks and the Cython extensions generated from them. The physics tests run on whichever is
active. Here we check that the two agree, entry by entry and in the differential rates, and that
DarkNews still runs on the Python kernels when the compiled ones are missing, cannot take the
arguments, or raise.
"""

import logging
import runpy
from pathlib import Path

import numpy as np
import pytest

import DarkNews as dn
from DarkNews import amplitudes as amps
from DarkNews import decay_rates, kernels

KERNELS_DIR = Path(kernels.__file__).parent
needs_compiled = pytest.mark.skipif(not kernels.HAVE_COMPILED, reason="the compiled kernels were not built")

# The two implementations order the floating-point operations differently. Entries with large
# cancellations are compared on the scale of the largest entry at the same phase-space point.
RTOL = 1e-11


@pytest.fixture
def python_kernels():
    previous = kernels.use_compiled(False)
    yield
    kernels.use_compiled(previous)


@pytest.fixture
def compiled_kernels():
    previous = kernels.use_compiled(True)
    yield
    kernels.use_compiled(previous)


def _on_both(function):
    """Evaluate function() with the Python and with the compiled kernels."""
    previous = kernels.use_compiled(False)
    try:
        from_python = function()
        kernels.use_compiled(True)
        assert kernels.backend() == "compiled"
        return from_python, function()
    finally:
        kernels.use_compiled(previous)


def _upscattering_arguments(rng, n, M, mN):
    """CM-frame arguments of the upscattering kernel at n random energies and angles, as in amplitudes._basis_amplitudes."""
    s = (M + mN) ** 2 * 10 ** rng.uniform(0.01, 4, n)
    rs = np.sqrt(s)
    rl = np.sqrt((s - M**2 - mN**2) ** 2 - 4 * M**2 * mN**2)
    a2p = np.sqrt(rs)
    a3p = np.sqrt((s + mN**2 - M**2 + rl) / (2 * rs))
    a4p = np.sqrt((s + M**2 - mN**2 + rl) / (2 * rs))
    sh = np.sqrt(rng.uniform(0, 1, n))
    return a2p, M / a2p, a3p, mN / a3p, a4p, M / a4p, np.sqrt((s - M**2) / rs), np.sqrt(1 - sh**2), sh


def _decay_arguments(rng, n, m1, m2, m3, m4):
    """Physical points of N -> ell- ell+ N' in the rest frame of the parent, with random orientation."""
    t = rng.uniform((m3 + m4) ** 2, (m1 - m2) ** 2, 20 * n)
    u = rng.uniform((m2 + m4) ** 2, (m1 - m3) ** 2, 20 * n)
    E3, E4 = (m1**2 + m3**2 - u) / (2 * m1), (m1**2 + m4**2 - t) / (2 * m1)
    k3, k4 = np.sqrt(np.clip(E3**2 - m3**2, 0, None)), np.sqrt(np.clip(E4**2 - m4**2, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        c34 = (t + u - m2**2 - m1**2 + 2 * E3 * E4) / (2 * k3 * k4)
    inside = np.abs(c34) < 1
    t, u, k3, k4, c34 = (x[inside][:n] for x in (t, u, k3, k4, c34))
    assert len(t) == n
    c3, phi34 = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    s3s34 = np.sqrt(1 - c3**2) * np.sqrt(1 - c34**2)
    sk3, sk4 = -k3 * c3, -k4 * (c3 * c34 - s3s34 * np.cos(phi34))
    epsS = -m1 * k3 * k4 * s3s34 * np.sin(phi34)
    v = m1**2 + m2**2 + m3**2 + m4**2 - t - u
    return dict(t=t, u=u, v=v, c3=c3, phi34=phi34, sk3=sk3, sk4=sk4, epsS=epsS)


# ---------------------------------------------------------------------------------------
# Entry by entry
# ---------------------------------------------------------------------------------------
@needs_compiled
@pytest.mark.parametrize("M, mN", [(0.938, 0.1), (11.2, 0.4), (0.000511, 0.05), (0.938, 0.0), (37.2, 1e-3)])
def test_upscattering_amplitudes_agree(M, mN):
    """All 64 amplitudes (8 helicity configurations, 8 structures), from threshold to s = 10^4 (M + mN)^2."""
    args = _upscattering_arguments(np.random.default_rng(1), 400, M, mN)
    from_python = kernels.upscattering_helicity_amplitudes_python(*args)
    from_python = {key: np.array(np.broadcast_arrays(*value)) for key, value in from_python.items()}
    scale = np.max([np.abs(x).max(axis=0) for x in from_python.values()], axis=0)

    previous = kernels.use_compiled(True)
    try:
        compiled = kernels.upscattering_helicity_amplitudes(*args)
        one_helicity = kernels.upscattering_helicity_amplitudes(*args, h=1)
    finally:
        kernels.use_compiled(previous)

    assert set(compiled) == set(from_python) and len(compiled) == 8
    for key, reference in from_python.items():
        assert np.max(np.abs(np.array(compiled[key]) - reference) / scale) < RTOL, key
    assert set(one_helicity) == {key for key in from_python if key[2] == 1}
    for key, value in one_helicity.items():
        np.testing.assert_array_equal(np.array(value), np.array(compiled[key]))


@needs_compiled
@pytest.mark.parametrize("masses", [(0.2, 0.000511, 0.000511, 0.0), (0.5, 0.1057, 0.000511, 0.0), (1.0, 0.1057, 0.1057, 0.3), (0.3, 0.000511, 0.1057, 0.05)])
@pytest.mark.parametrize("h", [-1, 1])
@pytest.mark.parametrize("scalar, dipole", [(True, True), (True, False), (False, True), (False, False)])
def test_decay_kernel_agrees(masses, h, scalar, dipole):
    """All entries of the 10 x 10 kernel, including the T-odd imaginary parts, for each choice of blocks."""
    x = _decay_arguments(np.random.default_rng(2), 300, *masses)
    args = (x["t"], x["u"], *masses, h, x["sk3"], x["sk4"], x["epsS"])
    from_python = kernels.decay_kernel_python(*args, scalar=scalar, dipole=dipole)
    previous = kernels.use_compiled(True)
    try:
        compiled = kernels.decay_kernel(*args, scalar=scalar, dipole=dipole)
    finally:
        kernels.use_compiled(previous)

    scale = np.max([np.abs(np.broadcast_to(from_python[A][B], x["t"].shape)) for A in range(10) for B in range(10)], axis=0)
    n_nonzero = 0
    for A in range(10):
        for B in range(10):
            reference = from_python[A][B]
            if isinstance(reference, int) and reference == 0:
                # identically zero: the compiled kernel must leave the same placeholder, which the contraction skips
                assert isinstance(compiled[A][B], int) and compiled[A][B] == 0, (A, B)
                continue
            n_nonzero += 1
            assert np.max(np.abs(compiled[A][B] - reference) / scale) < RTOL, (A, B)
            assert np.iscomplexobj(compiled[A][B]) == np.iscomplexobj(reference), (A, B)
    assert n_nonzero >= 16
    # the T-odd imaginary parts are there (this entry is proportional to m4) and the kernel is Hermitian
    assert (np.abs(np.imag(compiled[0][3])).max() > 0) == (masses[3] > 0)
    np.testing.assert_array_equal(compiled[3][0], np.conj(compiled[0][3]))


@needs_compiled
def test_scalar_arguments_give_scalars():
    """A single phase-space point, passed as floats, returns numbers with both kernels."""
    x = _decay_arguments(np.random.default_rng(3), 1, 0.3, 0.000511, 0.000511, 0.0)
    args = (float(x["t"][0]), float(x["u"][0]), 0.3, 0.000511, 0.000511, 0.0, -1, float(x["sk3"][0]), float(x["sk4"][0]), float(x["epsS"][0]))
    from_python, compiled = _on_both(lambda: kernels.decay_kernel(*args))
    assert np.ndim(compiled[0][0]) == 0 and np.ndim(compiled[0][3]) == 0
    assert compiled[0][0] == pytest.approx(from_python[0][0], rel=1e-12)
    assert compiled[0][3] == pytest.approx(from_python[0][3], rel=1e-12)

    up = [float(a[0]) for a in _upscattering_arguments(np.random.default_rng(3), 1, 0.938, 0.1)]
    from_python, compiled = _on_both(lambda: kernels.upscattering_helicity_amplitudes(*up, h=-1))
    for key in from_python:
        assert np.ndim(compiled[key][0]) == 0
        assert np.allclose(compiled[key], from_python[key], rtol=1e-11, atol=1e-13 * np.abs(from_python[key]).max())


# ---------------------------------------------------------------------------------------
# In the differential rates
# ---------------------------------------------------------------------------------------
def _all_portals_model(HNLtype="majorana"):
    return dn.model.ThreePortalModel(
        m4=0.25, mzprime=1.25, epsilon=1e-3, Umu4=1e-3, UD4=1.0, mhprime=0.8, theta=1e-3, s_mu4=1e-3, mu_tr_mu4=1e-6, HNLtype=HNLtype
    )


@needs_compiled
@pytest.mark.parametrize("regime, target", [("coherent", "C12"), ("p-el", "C12"), ("n-el", "Ar40"), ("electron", "Ar40")])
@pytest.mark.parametrize("helicity", ["conserving", "flipping"])
@pytest.mark.parametrize("projectile", [dn.pdg.numu, dn.pdg.numubar])
def test_upscattering_cross_sections_agree(regime, target, helicity, projectile):
    """dsigma/dQ2 of every diagram, in every regime, for both helicities and both projectiles."""
    model = _all_portals_model()
    process = dn.UpscatteringProcess(
        nu_projectile=projectile,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget(target),
        scattering_regime=regime,
        helicity=helicity,
        TheoryModel=model,
    )
    rng = np.random.default_rng(4)
    M, mN = process.target.mass, process.m_ups
    s = (M + mN) ** 2 * rng.uniform(1.5, 50, 200)
    E1, E3 = (s - M**2) / (2 * np.sqrt(s)), (s + mN**2 - M**2) / (2 * np.sqrt(s))
    t = mN**2 - 2 * E1 * (E3 - np.sqrt(E3**2 - mN**2) * rng.uniform(-1, 1, 200))
    u = 2 * M**2 + mN**2 - s - t

    from_python, compiled = _on_both(lambda: amps.upscattering_dxsec_dQ2([s, t, u], process, diagrams=["all"]))
    assert set(compiled) == set(from_python) and len(compiled) > 4
    total = np.abs(from_python["total"])
    assert np.all(total > 0)
    for name, reference in from_python.items():
        assert np.max(np.abs(compiled[name] - reference) / total) < 1e-9, name


@needs_compiled
@pytest.mark.parametrize("HNLtype", ["majorana", "dirac"])
@pytest.mark.parametrize("h", [-1, 1])
@pytest.mark.parametrize("leptons", [(dn.pdg.electron, dn.pdg.electron), (dn.pdg.muon, dn.pdg.electron)])
def test_decay_rates_agree(HNLtype, h, leptons):
    """The differential rate of N -> nu ell ell, diagram by diagram, with all portals open."""
    model = _all_portals_model(HNLtype)
    process = dn.processes.FermionDileptonDecay(
        nu_parent=model.neutrino4, nu_daughter=dn.pdg.nulight, final_lepton1=leptons[0], final_lepton2=leptons[1], TheoryModel=model, h_parent=h
    )
    x = _decay_arguments(np.random.default_rng(5), 300, process.m_parent, process.mm, process.mp, process.m_daughter)
    PS = [x["t"], x["u"], x["v"], x["c3"], x["phi34"]]

    from_python, compiled = _on_both(lambda: decay_rates.diff_gamma_Ni_to_Nj_ell_ell(PS, process, diagrams=["all"]))
    assert set(compiled) == set(from_python) and len(compiled) > 4
    scale = np.max([np.abs(np.broadcast_to(value, x["t"].shape)) for value in from_python.values()], axis=0)
    assert np.all(scale > 0)
    for name, reference in from_python.items():
        assert np.max(np.abs(compiled[name] - reference) / scale) < 1e-9, name


# ---------------------------------------------------------------------------------------
# Fallback to the Python kernels
# ---------------------------------------------------------------------------------------
def _one_decay_point():
    x = _decay_arguments(np.random.default_rng(6), 50, 0.3, 0.000511, 0.000511, 0.0)
    return (x["t"], x["u"], 0.3, 0.000511, 0.000511, 0.0, -1, x["sk3"], x["sk4"], x["epsS"])


def test_python_kernels_can_be_forced(python_kernels):
    """use_compiled(False) is the documented switch, and the generator runs on it."""
    assert kernels.backend() == "python"
    model = dn.model.ThreePortalModel(m4=0.2, epsilon=1e-3, Umu4=1e-3, mzprime=1.25)
    process = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("C12"),
        scattering_regime="coherent",
        helicity="conserving",
        TheoryModel=model,
    )
    M, mN = process.target.mass, process.m_ups
    s, t = M**2 + 2 * M * 1.0, -0.01
    value = amps.upscattering_dxsec_dQ2([s, t, 2 * M**2 + mN**2 - s - t], process)
    assert np.isfinite(value) and value > 0


def test_missing_extensions_fall_back_to_python(monkeypatch, caplog):
    """An installation without the extensions: the kernels evaluate, and asking for the compiled ones only warns."""
    args = _one_decay_point()
    reference = kernels.decay_kernel_python(*args)
    monkeypatch.setattr(kernels, "HAVE_COMPILED", False)
    monkeypatch.setattr(kernels, "_enabled", False)
    monkeypatch.setattr(kernels, "_decay_c", None)
    monkeypatch.setattr(kernels, "_upscattering_c", None)

    with caplog.at_level(logging.WARNING, logger=kernels.logger.name):
        kernels.use_compiled(True)
    assert "not available" in caplog.text
    assert kernels.backend() == "python"
    np.testing.assert_array_equal(kernels.decay_kernel(*args)[0][0], reference[0][0])
    up = _upscattering_arguments(np.random.default_rng(6), 20, 0.938, 0.1)
    np.testing.assert_array_equal(
        kernels.upscattering_helicity_amplitudes(*up, h=1)[(1, 1, 1)][0], kernels.upscattering_helicity_amplitudes_python(*up)[(1, 1, 1)][0]
    )


@needs_compiled
def test_a_failing_compiled_kernel_falls_back_to_python(monkeypatch, caplog, compiled_kernels):
    """If the compiled evaluation raises, the Python result is returned and the failure is reported once."""

    class Broken:
        CONFIGS = kernels._upscattering_c.CONFIGS

        @staticmethod
        def kernel(*args):
            raise RuntimeError("broken extension")

        helicity_amplitudes = kernel

    monkeypatch.setattr(kernels, "_decay_c", Broken)
    monkeypatch.setattr(kernels, "_upscattering_c", Broken)
    monkeypatch.setattr(kernels, "_reported", set())

    args = _one_decay_point()
    up = _upscattering_arguments(np.random.default_rng(6), 20, 0.938, 0.1)
    with caplog.at_level(logging.WARNING, logger=kernels.logger.name):
        for _ in range(3):
            K = kernels.decay_kernel(*args)
            amplitudes = kernels.upscattering_helicity_amplitudes(*up)
    np.testing.assert_array_equal(K[0][3], kernels.decay_kernel_python(*args)[0][3])
    np.testing.assert_array_equal(amplitudes[(-1, 1, 1)][2], kernels.upscattering_helicity_amplitudes_python(*up)[(-1, 1, 1)][2])
    assert caplog.text.count("Falling back to the Python kernel") == 2  # once per kernel, not once per call


@needs_compiled
def test_unsupported_arguments_fall_back_silently(caplog, compiled_kernels):
    """Arguments that only the Python kernels accept (arrays of masses, complex kinematics) are not an error."""
    t, u, m1, m2, m3, m4, h, sk3, sk4, epsS = _one_decay_point()
    with caplog.at_level(logging.WARNING, logger=kernels.logger.name):
        with_mass_array = kernels.decay_kernel(t, u, np.full_like(t, m1), m2, m3, m4, h, sk3, sk4, epsS)
        with_complex = kernels.decay_kernel(t.astype(complex), u, m1, m2, m3, m4, h, sk3, sk4, epsS)
    reference = kernels.decay_kernel(t, u, m1, m2, m3, m4, h, sk3, sk4, epsS)
    assert np.allclose(with_mass_array[8][8], reference[8][8], rtol=1e-10)
    assert np.allclose(with_complex[0][3], reference[0][3], rtol=1e-10)
    assert caplog.text == ""


# ---------------------------------------------------------------------------------------
# The generated sources
# ---------------------------------------------------------------------------------------
def test_cython_sources_are_generated_from_the_python_kernels(tmp_path):
    """cython_source.py translates every expression: no power and no integer division is left for C."""
    generator = runpy.run_path(str(KERNELS_DIR / "cython_source.py"))
    upscattering, decay = generator["upscattering_source"](), generator["decay_source"]()
    assert upscattering.count("out[") == 1 + 2 * 4 * 8  # the declaration and 64 amplitudes
    python_entries = (KERNELS_DIR / "decay_kernel.py").read_text().count("] = (")
    assert decay.count(", i] = ") == python_entries
    for source in (upscattering, decay):
        assert "**" not in source and "pow(" not in source

    paths = generator["write_sources"](tmp_path)
    assert [p.name for p in paths] == ["_upscattering_c.pyx", "_decay_c.pyx"]
    assert paths[0].read_text() == upscattering and paths[1].read_text() == decay
    # sources in the tree, if any, are the ones that would be generated now
    for path, text in zip(paths, (upscattering, decay)):
        in_tree = KERNELS_DIR / path.name
        if in_tree.exists() and kernels.HAVE_COMPILED:
            assert in_tree.read_text() == text, f"{path.name} is stale: rebuild the extensions"
