#!/usr/bin/env python3
"""Tests for the deep-inelastic (DIS) scattering regime.

Split by what they need:

* the PDF-layer and structural physics tests run everywhere -- they use a toy PDF,
  because properties like the |U_alpha4|^2 scaling and the m_N suppression are
  independent of how realistic the parton densities are;
* the absolute SM normalization test needs a real PDF set and skips without one,
  so CI (and the cibuildwheel smoke test) stays offline and fast.
"""

import numpy as np
import pytest

from DarkNews import amplitudes as amps
from DarkNews import const, pdg
from DarkNews import pdf as dnpdf
from DarkNews import phase_space as ps
from DarkNews.model import ThreePortalModel
from DarkNews.nuclear_tools import NuclearTarget
from DarkNews.processes import UpscatteringProcess

from .dis_reference import dipole_dis_diff_xsec_dxdy, em_structure_function
from .helpers import assert_all, soft_assert

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# SM neutral-current nu-nucleon DIS cross section in the scaling regime,
# sigma/E ~ 2.0e-39 cm^2/GeV per nucleon (sigma_CC/E ~ 0.677e-38 with NC/CC ~ 0.30).
SM_NC_PER_NUCLEON = 2.0e-39

# PDF sets to look for, in order, for the absolute-normalization test.
CANDIDATE_PDF_SETS = ("CT18NNLO", "CT18NLO", "NNPDF31_nnlo_as_0118_luxqed")

# Bohr magneton in GeV^-1: mu_B = e / (2 m_e) with e = sqrt(4 pi alpha).
MU_B = np.sqrt(4 * np.pi * const.alphaQED) / (2 * const.m_e)

# arXiv:2204.10347 Fig. 2 benchmark: 16O, E_nu = 1 EeV, mu_nuN = 1e-4 mu_B. For
# m_N = 0.1 TeV the peak of y*dsigma/dy is ~4e-31 cm^2 per nucleon (read off the
# linear-scale figure, so good to roughly the leading digit).
FIG2_PEAK_PER_NUCLEON = 4e-31


def _toy_pdf():
    """A crude but well-behaved stand-in: valence-like quarks plus a small sea.

    Deliberately NOT physics -- it exists so the PDF-independent properties can be
    tested without downloading a grid set.
    """

    def xf(pid, x, Q2):
        x = np.asarray(x, dtype=float)
        if abs(pid) in (1, 2):
            return 0.3 * (1.0 - x) ** 3
        return 0.05 * (1.0 - x) ** 5

    return dnpdf.CallablePDF(xf)


def _real_pdf():
    """Return the first installed candidate set, or None if none is available."""
    for name in CANDIDATE_PDF_SETS:
        try:
            return dnpdf.mkPDF(name)
        except Exception:
            continue
    return None


def _build_nc_process(m4, Umu4, pdf, target="O16"):
    """A DIS-regime NC upscattering process on an (isoscalar, for O16) target."""
    model = ThreePortalModel(m4=m4, Umu4=Umu4, mzprime=1.25)
    proc = UpscatteringProcess(
        nu_projectile=pdg.numu,
        nu_upscattered=pdg.neutrino4,
        nuclear_target=NuclearTarget(target),
        scattering_regime="DIS",
        TheoryModel=model,
        helicity="conserving",
    )
    proc.target.pdf = pdf
    return proc


def _total_xsec_nc(Enu, proc, nx=40, ny=40, q2min=2.0):
    """Total NC DIS cross section [cm^2], integrating d2sigma/dx dy with a Q2 cut."""
    M, mN = proc.target.mass, proc.m_ups
    xlo = ps.dis_xmin(Enu, mN, M)
    if xlo >= 1.0:
        return 0.0
    xs = np.geomspace(max(xlo, 1e-5), 1.0, nx)
    dsdx = np.zeros_like(xs)
    for i, xv in enumerate(xs):
        ymin, ymax = ps.dis_ylimits(Enu, xv, mN, M)
        ylo = max(float(np.maximum(ymin, 0.0)), q2min / (2 * M * Enu * xv))
        if ylo >= ymax:
            continue
        ys = np.geomspace(ylo, ymax, ny)
        dsdx[i] = trapz(amps.dis_diff_xsec_dxdy_terms(Enu, np.full_like(ys, xv), ys, proc, diagrams=["NC_SQR"])["total"], ys)
    return trapz(dsdx, xs)


# ---------------------------------------------------------------- PDF interface


def test_pdf_backend_selection_errors():
    """An unknown backend is rejected, and a missing set reports every backend tried."""
    with pytest.raises(ValueError, match="Unknown PDF backend"):
        dnpdf.mkPDF("CT18NNLO", backend="not_a_backend")

    with pytest.raises(RuntimeError) as excinfo:
        dnpdf.mkPDF("DEFINITELY_NOT_A_REAL_PDF_SET")
    message = str(excinfo.value)
    with assert_all() as errors:
        for backend in dnpdf.BACKENDS:
            errors.append(soft_assert(backend in message, f"missing-set error should mention the {backend!r} backend"))
        errors.append(soft_assert("parton install" in message, "missing-set error should tell the user how to install a set"))


def test_unavailable_pdf_raises():
    """The placeholder PDF must raise rather than silently yield zeros."""
    with pytest.raises(NotImplementedError, match="No PDF set configured"):
        dnpdf.UnavailablePDF().xfxQ2(2, 0.1, 100.0)


def test_isospin_map():
    """p <-> n swaps u <-> d (and their antiquarks) and leaves other flavors alone."""
    with assert_all() as errors:
        for pid, expected in [(1, 2), (2, 1), (-1, -2), (-2, -1), (3, 3), (-4, -4), (5, 5)]:
            got = dnpdf._neutron_from_proton(pid)
            errors.append(soft_assert(got == expected, f"isospin map of {pid} should be {expected}, got {got}"))


def test_em_structure_function_scales_with_nucleon_count():
    """The EM structure sum is linear in Z and N, and positive."""
    pdf = _toy_pdf()
    x = np.array([0.05, 0.2, 0.5])
    Q2 = np.full_like(x, 100.0)

    f_1_0 = em_structure_function(pdf, x, Q2, Z=1, N=0)
    f_0_1 = em_structure_function(pdf, x, Q2, Z=0, N=1)
    f_8_8 = em_structure_function(pdf, x, Q2, Z=8, N=8)

    with assert_all() as errors:
        errors.append(soft_assert(np.all(f_1_0 > 0), "proton structure function must be positive"))
        errors.append(soft_assert(np.allclose(f_8_8, 8 * (f_1_0 + f_0_1)), "structure function must be linear in Z and N"))


def test_install_set_works_on_a_fresh_machine(monkeypatch, tmp_path):
    """install_set must fetch the index first and must not wait on a prompt.

    Checked without downloading anything: on a machine that has never used parton,
    `parton install` alone fails on a missing pdfsets.index, and without -y it blocks on a
    confirmation read from stdin. Both were found by running the CI download step by hand.
    """
    import subprocess

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dnpdf.subprocess, "run", fake_run)
    dnpdf.install_set("CT18NNLO", pdfdir=tmp_path)

    steps = [cmd[cmd.index("parton") + 1 :] for cmd, _ in calls]
    assert [s[-1] for s in steps] == ["update", "CT18NNLO"], f"expected an index update and then the install, got {steps}"
    assert steps[1][-3:] == ["install", "-y", "CT18NNLO"], "the install step must pass -y"
    assert all("--listdir" in s and str(tmp_path) in s for s in steps), "a custom directory must hold its own index"
    assert all(kwargs.get("stdin") is subprocess.DEVNULL for _, kwargs in calls), "the installer must never read from stdin"

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "no network")

    monkeypatch.setattr(dnpdf.subprocess, "run", failing_run)
    with pytest.raises(RuntimeError, match="no network"):
        dnpdf.install_set("CT18NNLO", pdfdir=tmp_path)


def test_mkPDF_is_cached():
    """Repeated loads return the same object (grid files are re-read otherwise)."""
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip("no PDF set installed")
    assert dnpdf.mkPDF(_installed_set_name()) is pdf


def _installed_set_name():
    for name in CANDIDATE_PDF_SETS:
        try:
            dnpdf.mkPDF(name)
            return name
        except Exception:
            continue
    return None


# ------------------------------------------------- structural physics (toy PDF)


def test_nc_dis_scales_as_mixing_squared():
    """sigma must factorize as |U_alpha4|^2 -- the coupling enters only via Cij."""
    pdf = _toy_pdf()
    Enu = 200.0
    reference = _total_xsec_nc(Enu, _build_nc_process(1e-3, 1.0, pdf))

    with assert_all() as errors:
        for U in (0.5, 0.1, 0.01):
            sigma = _total_xsec_nc(Enu, _build_nc_process(1e-3, U, pdf))
            ratio = sigma / (U**2 * reference)
            errors.append(soft_assert(abs(ratio - 1.0) < 1e-9, f"sigma/U^2 should be U-independent, got ratio {ratio} at U={U}"))


def test_nc_dis_suppressed_by_hnl_mass():
    """The cross section is flat for m_N << sqrt(s) and falls monotonically above it."""
    pdf = _toy_pdf()
    Enu = 200.0
    masses = [1e-3, 0.1, 1.0, 5.0, 10.0]
    sigmas = [_total_xsec_nc(Enu, _build_nc_process(m, 1.0, pdf)) for m in masses]

    with assert_all() as errors:
        errors.append(soft_assert(all(s > 0 for s in sigmas), f"all cross sections must be positive, got {sigmas}"))
        errors.append(soft_assert(abs(sigmas[1] / sigmas[0] - 1.0) < 0.05, "a 0.1 GeV HNL should be within 5% of the massless limit"))
        errors.append(soft_assert(all(a >= b for a, b in zip(sigmas, sigmas[1:])), f"cross section must fall monotonically with m_N, got {sigmas}"))
        errors.append(soft_assert(sigmas[-1] / sigmas[0] < 0.2, "a 10 GeV HNL should be strongly suppressed relative to the massless limit"))


def test_nc_dis_vanishes_above_threshold():
    """Above threshold there is no phase space left, so the cross section is zero."""
    pdf = _toy_pdf()
    # sqrt(s) ~ sqrt(2 M E); at E = 5 GeV a 100 GeV HNL is far out of reach.
    assert _total_xsec_nc(5.0, _build_nc_process(100.0, 1.0, pdf)) == 0.0


# ------------------------------------------- absolute normalization (real PDF)


def test_nc_dis_recovers_sm_limit():
    """As m_N -> 0 with |U_mu4| = 1, the NC DIS cross section must be the SM one.

    This is the physics validation of the DIS regime: the same amplitude that
    carries the HNL mass has to reduce to the textbook SM NC nu-nucleon result,
    sigma/E ~ 2e-39 cm^2/GeV per nucleon, in the scaling regime.
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed; run DarkNews.pdf.install_set(...) to enable this test")

    Enu = 200.0  # well inside the scaling regime, where sigma/E is flat
    proc = _build_nc_process(m4=1e-3, Umu4=1.0, pdf=pdf)
    sigma = _total_xsec_nc(Enu, proc)
    per_nucleon = sigma / Enu / 16.0  # O16 is isoscalar with A = 16

    ratio = per_nucleon / SM_NC_PER_NUCLEON
    # 15% covers the spread between PDF sets and the Q2 > 2 GeV^2 cut convention.
    assert 0.85 < ratio < 1.15, f"NC DIS should reproduce the SM in the m_N -> 0 limit: got sigma/E/A = {per_nucleon:.3e} cm^2/GeV, ratio to SM = {ratio:.3f}"


def test_genlauncher_dis_requires_a_pdf():
    """Asking for DIS without a PDF set must fail loudly, and say how to fix it."""
    from DarkNews.GenLauncher import GenLauncher

    with pytest.raises(ValueError) as excinfo:
        GenLauncher(experiment="fasernu", m4=0.5, mu_tr_mu4=1e-6, decay_product="photon", scattering_regimes=["DIS"], loglevel="ERROR")
    message = str(excinfo.value)
    with assert_all() as errors:
        errors.append(soft_assert("dis_pdf" in message, "the error should name the dis_pdf argument"))
        errors.append(soft_assert("install_set" in message, "the error should say how to install a set"))


def test_genlauncher_dis_generates_consistent_events():
    """End-to-end DIS generation: four-momentum conservation and an inelastic recoil.

    The DIS recoil is a hadronic system of mass W, not an intact nucleon, so this
    also checks W > M -- i.e. that we are not silently reproducing elastic kinematics.
    """
    if _real_pdf() is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")
    from DarkNews.GenLauncher import GenLauncher

    gen = GenLauncher(
        experiment="fasernu",
        m4=0.5,
        mu_tr_mu4=1e-6,
        decay_product="photon",
        scattering_regimes=["DIS"],
        dis_pdf=_installed_set_name(),
        neval=1000,
        nint=2,
        neval_warmup=500,
        nint_warmup=2,
        loglevel="ERROR",
        seed=42,
    )
    df = gen.run()

    def mass(p):
        return np.sqrt(np.clip(p[:, 0] ** 2 - p[:, 1] ** 2 - p[:, 2] ** 2 - p[:, 3] ** 2, 0.0, None))

    P1 = df["P_projectile"].to_numpy()
    P2 = df["P_target"].to_numpy()
    P4 = df["P_recoil"].to_numpy()
    m_hnl = mass(P1 + P2 - P4)  # the HNL, by four-momentum balance
    W = mass(P4)
    M = P2[0, 0]  # nucleon at rest

    with assert_all() as errors:
        errors.append(soft_assert(len(df) > 0, "DIS generation should produce events"))
        errors.append(soft_assert(df["w_event_rate"].sum() > 0, "DIS generation should produce a non-zero rate"))
        errors.append(soft_assert(np.allclose(m_hnl, 0.5, atol=1e-6), f"four-momentum balance must give an on-shell HNL, got {m_hnl[:3]}"))
        errors.append(soft_assert(np.all(W > M), f"the DIS recoil must be inelastic (W > M = {M:.3f}), got min W = {W.min():.3f}"))


def test_dis_total_xsec_matches_direct_integration():
    """The vegas total_xsec must agree with a direct integration of d2sigma/dx dy.

    This closes the loop: the same number validated against arXiv:2204.10347 Fig. 2
    by quadrature is what the generator's own integrator produces.
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")

    Enu, mN = 1e9, 100.0
    proc = _build_dipole_process(mN=mN, mu_nuN=1e-4 * MU_B, pdf=pdf)

    M = proc.target.mass
    xs = np.geomspace(max(ps.dis_xmin(Enu, mN, M), 1e-9), 1.0, 90)
    dsdx = np.zeros_like(xs)
    for i, xv in enumerate(xs):
        ymin, ymax = ps.dis_ylimits(Enu, xv, mN, M)
        ylo = max(float(np.maximum(ymin, 0.0)), 2.0 / (2 * M * Enu * xv))
        if ylo >= ymax:
            continue
        ys = np.geomspace(ylo, float(ymax), 90)
        dsdx[i] = trapz(dipole_dis_diff_xsec_dxdy(Enu, np.full_like(ys, xv), ys, proc), ys)
    reference = trapz(dsdx, xs)

    # The reference is the helicity-SUMMED closed form, while the generator integrates one
    # case per helicity -- so the comparison is against the sum of the two cases. Comparing
    # a single case, as this test used to, only passed because the generator double counted.
    np.random.seed(20261202)  # vegas draws from numpy's global stream here
    per_helicity = {
        h: _build_dipole_process(mN=mN, mu_nuN=1e-4 * MU_B, pdf=pdf, helicity=h).scalar_total_xsec(Enu, NINT=10, NEVAL=20000, NINT_warmup=5, NEVAL_warmup=5000)
        for h in ("conserving", "flipping")
    }
    from_vegas = sum(per_helicity.values())
    ratio = from_vegas / reference
    assert 0.97 < ratio < 1.03, f"vegas total_xsec {from_vegas:.4e} ({per_helicity}) should match the direct integration {reference:.4e} (ratio {ratio:.3f})"


@pytest.mark.parametrize("HNLtype", ["majorana", "dirac"])
def test_dipole_dis_helicities_sum_to_the_closed_form(HNLtype):
    """The two HNL helicities of the dipole DIS must add up to Eq. (A17), exactly once.

    Regression test for a factor-2 overcount. The closed form validated against
    arXiv:2204.10347 is summed over the HNL helicity, but GenLauncher builds one MC case
    per helicity; fed the summed expression, the "conserving" and "flipping" cases each
    returned the full rate and a default run produced twice the dipole DIS events. The
    generator now integrates the helicity-resolved dis_diff_xsec_dxdy_terms, checked here
    through dis_diff_xsec_total -- i.e. exactly what it sums.

    It is also an independent check of the closed form: the helicity-resolved pieces
    come from DarkNews' own elastic TMM_SQR amplitude on a point-like quark, with no
    algebra taken from the paper. Runs on the toy PDF, since the structure function is
    common to both sides.
    """
    from DarkNews.integrands import dis_diff_xsec_total

    rng = np.random.default_rng(20261202)
    with assert_all() as errors:
        for Enu, mN in ((5.0, 0.1), (100.0, 0.1), (100.0, 5.0), (1e4, 0.1), (1e6, 10.0), (1e9, 100.0)):
            procs = {h: _build_dipole_process(mN=mN, mu_nuN=1e-4 * MU_B, pdf=_toy_pdf(), helicity=h, HNLtype=HNLtype) for h in ("conserving", "flipping")}
            M = procs["conserving"].target.mass

            # points inside the open region, above the Q2 cut
            E = np.full(400, Enu)
            xmin = np.clip(ps.dis_xmin(E, mN, M), 1e-12, 1.0)
            x = np.exp(np.log(xmin) * (1.0 - rng.random(E.size)))
            ymin, ymax = ps.dis_ylimits(E, x, mN, M)
            ylo, yhi = np.maximum(np.maximum(ymin, 0.0), ps.Q2_DIS_MIN / (2 * M * E * x)), np.minimum(ymax, 1.0)
            keep = (ylo > 0) & (yhi > ylo)
            E, x, ylo, yhi = E[keep], x[keep], ylo[keep], yhi[keep]
            y = np.exp(np.log(ylo) + (np.log(yhi) - np.log(ylo)) * rng.random(E.size))
            assert E.size > 50, f"too few physical points at E={Enu}, mN={mN}"

            pieces = {h: dis_diff_xsec_total(E, x, y, proc) for h, proc in procs.items()}
            closed_form = dipole_dis_diff_xsec_dxdy(E, x, y, procs["conserving"])
            total = pieces["conserving"] + pieces["flipping"]

            # Typically ~1e-12; a few points near the edge of phase space lose digits to
            # cancellation in the elastic amplitude and reach ~1e-8. The failure this
            # guards against is a factor of 2.
            worst = float(np.max(np.abs(total / closed_form - 1.0)))
            errors.append(soft_assert(worst < 1e-6, f"E={Enu:g}, mN={mN:g}: the helicities sum to the closed form only to {worst:.2e}\n"))
            # each piece is a genuine part of the whole (tiny negative round-off allowed)
            floor = -1e-9 * closed_form
            errors.append(soft_assert(np.all(pieces["conserving"] > floor) and np.all(pieces["flipping"] > floor), f"E={Enu:g}, mN={mN:g}: a helicity piece is negative\n"))
            # the dipole is chirality-flipping, so "flipping" carries most of the rate
            share = float(np.median(pieces["flipping"] / total))
            errors.append(soft_assert(share > 0.8, f"E={Enu:g}, mN={mN:g}: the flipping helicity should dominate, median share {share:.3f}\n"))


# ------------------------------------------------------ dark photon (Z') DIS


def _build_zprime_process(pdf, epsilon=1e-3, mzprime=1.25, Umu4=1e-3, m4=0.1, target="O16"):
    model = ThreePortalModel(m4=m4, epsilon=epsilon, Umu4=Umu4, mzprime=mzprime)
    proc = UpscatteringProcess(
        nu_projectile=pdg.numu,
        nu_upscattered=pdg.neutrino4,
        nuclear_target=NuclearTarget(target),
        scattering_regime="DIS",
        TheoryModel=model,
        helicity="conserving",
    )
    proc.target.pdf = pdf
    return proc


def _total_generic(Enu, proc, fn, nx=30, ny=30, q2min=2.0):
    M, mN = proc.target.mass, proc.m_ups
    xlo = ps.dis_xmin(Enu, mN, M)
    if xlo >= 1.0:
        return 0.0
    xs = np.geomspace(max(xlo, 1e-5), 1.0, nx)
    dsdx = np.zeros_like(xs)
    for i, xv in enumerate(xs):
        ymin, ymax = ps.dis_ylimits(Enu, xv, mN, M)
        ylo = max(float(np.maximum(ymin, 0.0)), q2min / (2 * M * Enu * xv))
        if ylo >= ymax:
            continue
        ys = np.geomspace(ylo, float(ymax), ny)
        dsdx[i] = trapz(fn(Enu, np.full_like(ys, xv), ys, proc), ys)
    return trapz(dsdx, xs)


def test_zprime_dis_scales_as_epsilon_squared():
    """The Z' DIS rate must go as the kinetic mixing squared."""
    pdf = _toy_pdf()
    reference = _total_generic(200.0, _build_zprime_process(pdf, epsilon=1e-3), _dis_term("KinMix_SQR"))

    with assert_all() as errors:
        errors.append(soft_assert(reference > 0, "Z' DIS should be non-zero for a kinetically mixed model"))
        for eps in (2e-3, 5e-3):
            sigma = _total_generic(200.0, _build_zprime_process(pdf, epsilon=eps), _dis_term("KinMix_SQR"))
            ratio = sigma / ((eps / 1e-3) ** 2 * reference)
            errors.append(soft_assert(abs(ratio - 1.0) < 1e-3, f"sigma/epsilon^2 should be epsilon-independent, got {ratio} at eps={eps}"))


def test_zprime_couples_to_the_em_current_not_the_weak_one():
    """The Z' parton vertex must follow electric charge, not the weak couplings.

    This is the distinction that makes Z' DIS a separate calculation rather than the
    NC one with a different propagator. For pure kinetic mixing the quark couplings are
    proportional to e_q, so d_uV / d_dV must be Q_u / Q_d = -2, whereas the weak vector
    couplings g_V would give a very different (and isospin-, not charge-, ordered) ratio.
    """
    model = ThreePortalModel(m4=0.1, epsilon=1e-3, Umu4=1e-3, mzprime=1.25)

    up, down, antiup = (amps.quark_target(pid, model, 0.1) for pid in (2, 1, -2))
    gV_u, gV_d = up.dV, down.dV
    charge_ratio = (2.0 / 3.0) / (-1.0 / 3.0)  # Q_u / Q_d = -2
    # not exact: duV/ddV carry a residual O(1e-4) correction from the full Z-Z' mixing,
    # which is precisely why the couplings are read from the model rather than assumed

    # the Z vector couplings, for contrast -- these must NOT be what the Z' uses
    weak_u, weak_d = up.cV, down.cV

    with assert_all() as errors:
        errors.append(
            soft_assert(
                abs(gV_u / gV_d - charge_ratio) < 1e-3, f"Z' quark couplings should follow electric charge: got ratio {gV_u / gV_d}, expected {charge_ratio}"
            )
        )
        errors.append(
            soft_assert(
                abs(weak_u / weak_d - charge_ratio) > 0.1, "sanity: the weak vector couplings should NOT share the charge ratio, or this test proves nothing"
            )
        )
        # antiquarks flip the vector coupling, as the EM current does
        errors.append(soft_assert(abs(antiup.dV + gV_u) < 1e-12, "the antiquark vector coupling must flip sign"))
        errors.append(soft_assert(antiup.dA == up.dA and antiup.cA == up.cA, "the antiquark axial couplings must not flip sign"))


def test_total_xsec_selects_the_diagram_in_dis():
    """total_xsec(diagrams=[d]) must integrate diagram d alone, and the diagrams must add up to the total."""
    proc = _build_zprime_process(_toy_pdf(), epsilon=1e-2, Umu4=1e-3)
    kwargs = dict(NEVAL=2000, NINT=5, seed=3)
    total = proc.total_xsec(np.array([200.0]), **kwargs)[0]
    parts = {d: proc.total_xsec(np.array([200.0]), diagrams=[d], **kwargs)[0] for d in proc.calculable_diagrams}

    assert total > 0
    assert {"NC_SQR", "KinMix_SQR", "KinMix_NC_inter"} <= set(parts)
    assert all(abs(value) < total for value in parts.values()), f"a single diagram equals or exceeds the total: {parts} vs {total}"
    assert sum(parts.values()) == pytest.approx(total, rel=0.02)


def test_zprime_included_in_the_generator_dis_sum():
    """A kinetically-mixed model must actually contribute through the generator path.

    Regression test for the gap where dis_diff_xsec_total summed only the dipole and
    NC channels, so a vector-portal model silently lost its dominant contribution.
    """
    from DarkNews.integrands import dis_diff_xsec_total

    pdf = _toy_pdf()
    proc = _build_zprime_process(pdf, epsilon=1e-2, Umu4=1e-8)  # Z'-dominated
    x = np.array([0.05, 0.2])
    y = np.array([0.3, 0.3])
    Enu = np.array([200.0, 200.0])

    combined = dis_diff_xsec_total(Enu, x, y, proc)
    zprime_only = amps.dis_diff_xsec_dxdy_terms(Enu, x, y, proc, diagrams=["KinMix_SQR"])["total"]

    with assert_all() as errors:
        errors.append(soft_assert(np.all(zprime_only > 0), "the Z' channel should be non-zero here"))
        errors.append(
            soft_assert(np.all(combined >= zprime_only * 0.999), f"the summed DIS cross section must include the Z' channel: {combined} vs {zprime_only}")
        )


# ------------------------------------------------ neutrinos vs antineutrinos


def test_antineutrino_flips_the_axial_sign():
    """The projectile's lepton number must reach the amplitude.

    pdg.get_lepton_index returns the DOUBLET index, identical for nu_mu and nu_mu_bar,
    so the couplings alone cannot tell them apart; UpscatteringProcess carries the sign
    separately.
    """
    model = ThreePortalModel(m4=0.01, Umu4=1e-3, epsilon=0.0, gD=0.0, mzprime=1.25)
    kwargs = dict(
        nu_upscattered=model.neutrino4,
        nuclear_target=NuclearTarget("C12"),
        scattering_regime="p-el",
        TheoryModel=model,
        helicity="conserving",
    )
    nu = UpscatteringProcess(nu_projectile=pdg.numu, **kwargs)
    nubar = UpscatteringProcess(nu_projectile=pdg.numubar, **kwargs)

    with assert_all() as errors:
        errors.append(soft_assert(nu.projectile_axial_sign == +1.0, "a neutrino must carry axial sign +1"))
        errors.append(soft_assert(nubar.projectile_axial_sign == -1.0, "an antineutrino must carry axial sign -1"))
        errors.append(soft_assert(not nu.is_antineutrino and nubar.is_antineutrino, "is_antineutrino must follow the pdgid sign"))
        # the couplings genuinely cannot distinguish them -- that is why the sign exists
        errors.append(soft_assert(nu.Cij == nubar.Cij, "sanity: the NC coupling is doublet-indexed and so identical"))


def test_nc_cross_sections_differ_for_antineutrinos():
    """sigma(nubar) != sigma(nu) wherever a hadronic axial current exists.

    Coherent scattering is the control: a spin-0 nucleus has F3_NC = 0, so there is no
    parity-odd vector x axial interference and the two MUST stay identical.
    """
    Enu = 5.0

    def sigma(regime, projectile):
        """Integrated cross section. A crude sum over a dsigma/dQ2 grid will not do:
        the parity-odd interference grows with Q2, so an unweighted sum over a
        log-spaced grid is dominated by the small-Q2 end where nu and nubar agree."""
        model = ThreePortalModel(m4=0.01, Umu4=1e-3, epsilon=0.0, gD=0.0, mzprime=1.25)
        proc = UpscatteringProcess(
            nu_projectile=projectile,
            nu_upscattered=model.neutrino4,
            nuclear_target=NuclearTarget("C12"),
            scattering_regime=regime,
            TheoryModel=model,
            helicity="conserving",
        )
        return proc.scalar_total_xsec(Enu, NINT=8, NEVAL=8000, NINT_warmup=4, NEVAL_warmup=2000)

    def dsigma_dQ2(regime, projectile):
        """dsigma/dQ2 at fixed kinematics -- no sampling, so an exact comparison is possible."""
        model = ThreePortalModel(m4=0.01, Umu4=1e-3, epsilon=0.0, gD=0.0, mzprime=1.25)
        proc = UpscatteringProcess(
            nu_projectile=projectile,
            nu_upscattered=model.neutrino4,
            nuclear_target=NuclearTarget("C12"),
            scattering_regime=regime,
            TheoryModel=model,
            helicity="conserving",
        )
        q2 = np.geomspace(1.05 * ps.upscattering_Q2min(Enu, proc.m_ups, proc.MA), 0.95 * ps.upscattering_Q2max(Enu, proc.m_ups, proc.MA), 25)
        return proc.diff_xsec_Q2(Enu, q2)

    with assert_all() as errors:
        # The control is checked on the differential cross section at fixed kinematics,
        # where it holds to machine precision. It used to compare two independently
        # sampled vegas integrals at 1e-6, which is below their statistical error and
        # failed about one run in four.
        coh_nu, coh_nubar = dsigma_dQ2("coherent", pdg.numu), dsigma_dQ2("coherent", pdg.numubar)
        errors.append(soft_assert(np.all(coh_nu > 0), "coherent dsigma/dQ2 must be positive\n"))
        worst = float(np.max(np.abs(coh_nubar / coh_nu - 1.0)))
        errors.append(soft_assert(worst < 1e-12, f"coherent has no axial form factor, so nu and nubar must agree exactly: differ by {worst:.2e}\n"))

        np.random.seed(20261202)  # vegas draws from numpy's global stream here
        for regime in ("p-el", "n-el"):
            a, b = sigma(regime, pdg.numu), sigma(regime, pdg.numubar)
            ratio = b / a
            errors.append(soft_assert(0.5 < ratio < 0.95, f"{regime}: nubar/nu = {ratio:.3f} is outside the physically sensible range\n"))


def test_nc_dis_antineutrino_ratio_is_physical():
    """For NC DIS, sigma(nubar)/sigma(nu) ~ 0.5, rising towards 1 with energy.

    The suppression is the (1-y)^2 weighting: a neutrino sees quarks unweighted and
    antiquarks weighted, and vice versa. As the (symmetric) sea grows with energy the
    ratio rises.
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")

    def total(projectile, Enu):
        model = ThreePortalModel(m4=1e-3, Umu4=1.0, epsilon=0.0, gD=0.0, mzprime=1.25)
        proc = UpscatteringProcess(
            nu_projectile=projectile,
            nu_upscattered=model.neutrino4,
            nuclear_target=NuclearTarget("O16"),
            scattering_regime="DIS",
            TheoryModel=model,
            helicity="conserving",
            dis_pdf=pdf,
        )
        return _total_generic(Enu, proc, _dis_term("NC_SQR"), nx=40, ny=40)

    ratios = [total(pdg.numubar, E) / total(pdg.numu, E) for E in (100.0, 1000.0)]
    with assert_all() as errors:
        for E, r in zip((100.0, 1000.0), ratios):
            errors.append(soft_assert(0.35 < r < 0.75, f"NC DIS nubar/nu at {E:g} GeV should be ~0.5, got {r:.3f}"))
        errors.append(soft_assert(ratios[1] > ratios[0], f"the ratio should rise with energy as the sea grows, got {ratios}"))


# --------------------------------------------- coherent -> elastic -> DIS transition

# Energies spanning the coherent -> elastic -> DIS handover.
TRANSITION_ENERGIES = (1.0, 10.0, 1e4)

# Energies used to guard the high-energy numerics of the coherent dipole amplitude,
# which used to suffer catastrophic cancellation and return negative cross sections.
UHE_ENERGIES = (1e5, 1e6, 1e7, 1e8)


def _dis_term(diagram):
    """d^2sigma/dx dy of one diagram of the DIS cross section, as a function of (Enu, x, y, process)."""
    return lambda Enu, x, y, process: amps.dis_diff_xsec_dxdy_terms(Enu, x, y, process, diagrams=[diagram])["total"]


def _build_regime_process(regime, pdf, mN=0.1, mu_tr=1e-6, target="Ar40", helicity="conserving"):
    return UpscatteringProcess(
        nu_projectile=pdg.numu,
        nu_upscattered=pdg.neutrino4,
        nuclear_target=NuclearTarget(target),
        scattering_regime=regime,
        TheoryModel=ThreePortalModel(m4=mN, mu_tr_mu4=mu_tr, mzprime=1.25),
        helicity=helicity,
        dis_pdf=pdf if regime == "DIS" else None,
    )


def _regime_xsecs(Enu, pdf, regimes=("coherent", "p-el", "DIS")):
    """Total cross section per regime, including constituent multiplicity.

    Summed over BOTH HNL helicities, in every regime. Picking one is wrong for the
    dipole in particular: it flips helicity, so "conserving" alone is a remainder three
    to four orders of magnitude below the rate (coherent on Ar40 at 100 GeV: 3.3e-42 vs
    1.3e-38 cm^2). An earlier version of these tests compared conserving-only elastic
    rates with a helicity-summed DIS rate and so "found" DIS above 90% at 10 TeV; the
    helicity-summed answer is below 10%.
    """
    out = {}
    for regime in regimes:
        total = 0.0
        for helicity in ("conserving", "flipping"):
            proc = _build_regime_process(regime, pdf, helicity=helicity)
            # scalar_total_xsec is per nucleus: it already includes Z for p-el
            total += proc.scalar_total_xsec(Enu, NINT=5, NEVAL=3000, NINT_warmup=3, NEVAL_warmup=1000)
        out[regime] = total
    return out


def test_regime_transition_with_energy():
    """How the dipole rate is shared between regimes as the neutrino energy rises.

    Helicity-summed, on Ar40 with a 0.1 GeV HNL (CT18NNLO):

        E [GeV]   coherent   p-el     DIS
              1      0.912   0.088   0.000
             10      0.926   0.072   0.002
            100      0.921   0.065   0.014
          10000      0.858   0.055   0.087

    DIS is shut off at low energy by the Q2 > 2 GeV^2 requirement and grows steadily
    once it opens, overtaking the proton-elastic channel in the TeV range. It does NOT
    take over the total for a light HNL: the dipole's 1/Q^2 photon exchange keeps the
    Z^2-enhanced coherent channel on top throughout. DIS matters most where the form
    factors suppress the elastic channels, i.e. for heavy HNLs (see Example 5).
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")

    np.random.seed(20261202)  # vegas draws from numpy's global stream here
    fractions = {}
    for Enu in TRANSITION_ENERGIES:
        sig = _regime_xsecs(Enu, pdf)
        total = sum(sig.values())
        fractions[Enu] = {k: v / total for k, v in sig.items()}

    lo, mid, hi = TRANSITION_ENERGIES
    with assert_all() as errors:
        # DIS is kinematically shut off at the bottom of the range
        errors.append(soft_assert(fractions[lo]["DIS"] < 1e-3, f"DIS should be closed at {lo} GeV, got {fractions[lo]['DIS']:.4f}\n"))
        errors.append(
            soft_assert(
                fractions[lo]["coherent"] + fractions[lo]["p-el"] > 0.999,
                f"coherent + p-el should carry the rate at {lo} GeV, got {fractions[lo]['coherent'] + fractions[lo]['p-el']:.4f}\n",
            )
        )
        # ... and grows monotonically once it opens
        dis_fracs = [fractions[E]["DIS"] for E in TRANSITION_ENERGIES]
        errors.append(soft_assert(all(a < b for a, b in zip(dis_fracs, dis_fracs[1:])), f"the DIS fraction must grow with energy, got {dis_fracs}\n"))
        # while the proton-elastic share, cut off by its form factors, falls
        pel_fracs = [fractions[E]["p-el"] for E in TRANSITION_ENERGIES]
        errors.append(soft_assert(all(a > b for a, b in zip(pel_fracs, pel_fracs[1:])), f"the p-el fraction must fall with energy, got {pel_fracs}\n"))
        # DIS is still below p-el at 10 GeV and above it at 10 TeV
        errors.append(soft_assert(fractions[mid]["DIS"] < fractions[mid]["p-el"], f"DIS should still trail p-el at {mid} GeV, got {fractions[mid]}\n"))
        errors.append(soft_assert(fractions[hi]["DIS"] > fractions[hi]["p-el"], f"DIS should have overtaken p-el at {hi} GeV, got {fractions[hi]}\n"))
        # ... at the several-percent level, not as the dominant channel
        errors.append(soft_assert(0.04 < fractions[hi]["DIS"] < 0.2, f"DIS should be ~9% of the rate at {hi} GeV, got {fractions[hi]['DIS']:.3f}\n"))
        # coherent leads everywhere for a light HNL
        errors.append(
            soft_assert(all(fractions[E]["coherent"] > 0.7 for E in TRANSITION_ENERGIES), f"coherent should lead at every energy, got {fractions}\n")
        )


def test_regime_cross_sections_are_positive():
    """No regime may return a negative total cross section over the tested range."""
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")

    with assert_all() as errors:
        for Enu in TRANSITION_ENERGIES:
            for regime, sigma in _regime_xsecs(Enu, pdf).items():
                errors.append(soft_assert(sigma >= 0.0, f"{regime} cross section must not be negative at {Enu} GeV, got {sigma:.4e}"))


def test_coherent_dipole_stable_at_ultrahigh_energy():
    """The coherent dipole cross section must stay positive and flat up to 1e8 GeV.

    Regression test for a catastrophic cancellation in the TMM_SQR amplitude: several
    products there are individually O(s^2 mHNL^2) but cancel to O(s mHNL^2 t), which
    at s ~ 1e8 GeV^2 consumed about 8 of the 16 available digits and drove the
    integrated cross section NEGATIVE (-2.9e-41 cm^2 at 1e6 GeV). The brackets are now
    expanded in (s, t) up front. Physically the dipole coherent cross section saturates
    once the form factor cuts off the Q2 integral, so it should be flat in this range.
    """
    proc = _build_regime_process("coherent", pdf=None)
    sigmas = [proc.scalar_total_xsec(E, NINT=6, NEVAL=6000, NINT_warmup=3, NEVAL_warmup=2000) for E in UHE_ENERGIES]

    with assert_all() as errors:
        for E, sigma in zip(UHE_ENERGIES, sigmas):
            errors.append(soft_assert(sigma > 0.0, f"coherent cross section must stay positive at {E:.0e} GeV, got {sigma:.4e}"))
        spread = max(sigmas) / min(sigmas)
        errors.append(soft_assert(spread < 1.2, f"the saturated coherent cross section should be flat from 1e5 to 1e8 GeV, got spread {spread:.3f}: {sigmas}"))


def test_tmm_amplitude_unchanged_at_moderate_energy():
    """The pre-cancelled TMM_SQR must agree with the original where the original worked.

    The rewrite is an algebraic identity, so at energies well below the cancellation
    it has to reproduce the previously-published numbers exactly.

    The process keeps the default epsilon and Umu4, so this helicity-conserving rate also
    contains Z and Z' exchange and all interference terms. The references were 5.4899e-42,
    3.2690e-42, and 3.2463e-42 with the original expression, and 6.1560e-42, 3.9401e-42, and
    3.9175e-42 in version 1.0. They were re-minted for version 1.1, which adds the interference of
    the dipole with the Z' and corrects the relative sign of the Z and Z' couplings, and again
    (from 7.0225e-42, 3.2978e-42, and 3.2472e-42) for the low-energy input scheme, which lowers the
    Z' part by 3.7%. The dipole term itself is unchanged (tests/test_kernels.py).
    """
    proc = _build_regime_process("coherent", pdf=None)
    reference = {1.0: 6.8458e-42, 10.0: 3.1536e-42, 1e3: 3.1037e-42}

    with assert_all() as errors:
        for Enu, expected in reference.items():
            got = proc.scalar_total_xsec(Enu, NINT=6, NEVAL=6000, NINT_warmup=3, NEVAL_warmup=2000)
            errors.append(soft_assert(abs(got / expected - 1.0) < 0.02, f"coherent xsec at {Enu} GeV should be {expected:.4e}, got {got:.4e}"))


def test_dis_turns_on_at_the_q2_cut():
    """DIS is exactly zero until the Q2 > 2 GeV^2 region opens up.

    With a light HNL the threshold is set by the cut, not the mass: it needs
    2 M Enu x y > 2 GeV^2 with x, y <= 1, i.e. roughly Enu > 1 / M.
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed")

    proc = _build_regime_process("DIS", pdf, mN=0.1)
    below = proc.scalar_total_xsec(0.5, NINT=5, NEVAL=3000, NINT_warmup=3, NEVAL_warmup=1000)
    above = proc.scalar_total_xsec(100.0, NINT=5, NEVAL=3000, NINT_warmup=3, NEVAL_warmup=1000)

    with assert_all() as errors:
        errors.append(soft_assert(below == 0.0, f"DIS must be closed below the Q2 cut, got {below:.4e} at 0.5 GeV"))
        errors.append(soft_assert(above > 0.0, f"DIS must be open at 100 GeV, got {above:.4e}"))


def _build_dipole_process(mN, mu_nuN, pdf, target="O16", helicity="conserving", HNLtype="majorana"):
    """A DIS-regime dipole process. The paper's mu_nuN is DarkNews' Tij = mu_tr/2.

    The helicity only matters to the generator path (dis_diff_xsec_dxdy_terms): the closed
    form dipole_dis_diff_xsec_dxdy that is compared against the paper is summed over it.
    """
    # dipole only: with a Z or Z' coupling the total would also contain their interference with the dipole
    model = ThreePortalModel(m4=mN, mu_tr_mu4=2 * mu_nuN, mzprime=1.25, HNLtype=HNLtype, Umu4=0.0, epsilon=0.0)
    proc = UpscatteringProcess(
        nu_projectile=pdg.numu,
        nu_upscattered=pdg.neutrino4,
        nuclear_target=NuclearTarget(target),
        scattering_regime="DIS",
        TheoryModel=model,
        helicity=helicity,
    )
    proc.target.pdf = pdf
    return proc


def _dsigma_dy_dipole(Enu, y, proc, nx=200, q2min=2.0):
    """dsigma/dy [cm^2] for the dipole portal, integrating over x with a Q2 cut."""
    M, mN = proc.target.mass, proc.m_ups
    xlo = ps.dis_xmin(Enu, mN, M)
    if xlo >= 1.0:
        return 0.0
    xs = np.geomspace(max(xlo, 1e-9), 1.0, nx)
    ymin, ymax = ps.dis_ylimits(Enu, xs, mN, M)
    Q2 = 2 * M * Enu * xs * y
    d2 = dipole_dis_diff_xsec_dxdy(Enu, xs, np.full_like(xs, y), proc)
    mask = (y > np.maximum(ymin, 0.0)) & (y < ymax) & (Q2 > q2min)
    return trapz(np.where(mask, d2, 0.0), xs)


def test_dipole_dis_matches_reference_paper_figure2():
    """The dipole DIS normalization must reproduce arXiv:2204.10347 Fig. 2.

    This pins two things at once: the transcription of Eq. (A17), and the coupling
    convention mu_nuN(paper) = Tij = mu_tr/2. A factor-2 slip in the latter would
    move the cross section by 4x, far outside the tolerance below.

    Note the paper plots per nucleon while DarkNews returns per nucleus, hence /A.
    """
    pdf = _real_pdf()
    if pdf is None:
        pytest.skip(f"none of {CANDIDATE_PDF_SETS} is installed; run DarkNews.pdf.install_set(...) to enable this test")

    proc = _build_dipole_process(mN=100.0, mu_nuN=1e-4 * MU_B, pdf=pdf)  # 0.1 TeV
    ys = np.geomspace(1e-8, 0.999, 60)
    peak_per_nucleon = max(y * _dsigma_dy_dipole(1e9, y, proc) for y in ys) / proc.target.A

    ratio = peak_per_nucleon / FIG2_PEAK_PER_NUCLEON
    # The reference value is read off a linear-scale figure, so allow a factor 1.5
    # either way -- still far tighter than the factor 4 a convention error would cause.
    assert 0.67 < ratio < 1.5, (
        f"dipole DIS should match arXiv:2204.10347 Fig. 2: got peak y*dsigma/dy = "
        f"{peak_per_nucleon:.3e} cm^2/nucleon vs the paper's ~{FIG2_PEAK_PER_NUCLEON:.0e} (ratio {ratio:.2f})"
    )


def test_dipole_dis_threshold_matches_paper():
    """No conversion below the paper's threshold E_nu^min ~ m_N^2 / (2M) (Fig. 3)."""
    pdf = _toy_pdf()
    mN = 1e4  # 10 TeV
    proc = _build_dipole_process(mN=mN, mu_nuN=1e-4 * MU_B, pdf=pdf)
    # DIS kinematics run on the nucleon, so the threshold uses the nucleon mass
    # that the process exposes -- not the (much larger) whole-nucleus mass.
    e_threshold = mN**2 / (2 * proc.target.mass)

    below = _dsigma_dy_dipole(0.2 * e_threshold, 0.5, proc)
    above = _dsigma_dy_dipole(20.0 * e_threshold, 0.5, proc)

    with assert_all() as errors:
        errors.append(soft_assert(below == 0.0, f"no phase space below E ~ m_N^2/2M = {e_threshold:.2e} GeV, got {below}"))
        errors.append(soft_assert(above > 0.0, "conversion must be open well above threshold"))
