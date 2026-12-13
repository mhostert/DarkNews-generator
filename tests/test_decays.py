#!/usr/bin/env python3
"""Platform-independent regression test for the HNL decay rates.

The counterpart to test_amplitudes.py, for the other half of the physics. Until this
existed the decay widths were only ever exercised through Monte-Carlo event generation
in test_physics.py, so a bug in a differential rate that moved the integrated width by
less than the rate tolerance would go unnoticed.

Everything here is analytic -- no sampling, no integrator, no adaptive state -- so the
values are reproducible to machine precision anywhere and the whole file runs in
milliseconds.

Regenerating
------------
If a change is intended to move the decay rates, regenerate with
``python tests/data/generate_decay_references.py`` and review the diff.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from DarkNews import decay_rates as dr

from .helpers import assert_all, soft_assert

REFERENCE_FILE = Path(__file__).parent / "data" / "decay_references.json"

# Same reasoning as test_amplitudes.py: only libm's freedom in exp/sqrt is left.
RTOL = 1e-10


def _load():
    if not REFERENCE_FILE.exists():
        pytest.skip(f"{REFERENCE_FILE} is missing; regenerate it with tests/data/generate_decay_references.py")
    with open(REFERENCE_FILE) as f:
        return json.load(f)


def _recompute(key, data):
    """Recompute one stored entry from its key. Returns a flat float array."""
    costhetas = np.array(data["costhetas"])
    helicities = data["helicities"]
    vertex = data["vertex"]
    parts = key.split("|")
    kind = parts[0]

    if kind == "diff_Ni_Nj_gamma":
        mi, mj, hnltype = float(parts[1]), float(parts[2]), parts[3]
        return np.concatenate([np.atleast_1d(dr.diff_gamma_Ni_to_Nj_gamma(costhetas, vertex, mi, mj, HNLtype=hnltype, h=h)) for h in helicities])
    if kind == "total_Ni_Nj_gamma":
        mi, mj, hnltype = float(parts[1]), float(parts[2]), parts[3]
        return np.atleast_1d(dr.gamma_Ni_to_Nj_gamma(vertex, mi, mj, HNLtype=hnltype))
    if kind in ("diff_Ni_Nj_V", "diff_Ni_Nj_S"):
        fn = dr.diff_gamma_Ni_to_Nj_V if kind.endswith("_V") else dr.diff_gamma_Ni_to_Nj_S
        mi, mj, mmed, hnltype, h = float(parts[1]), float(parts[2]), float(parts[3]), parts[4], int(parts[5])
        return np.atleast_1d(fn(costhetas, vertex, mi, mj, mmed, HNLtype=hnltype, h=h))
    if kind in ("total_Ni_Nj_V", "total_Ni_Nj_S"):
        fn = dr.gamma_Ni_to_Nj_V if kind.endswith("_V") else dr.gamma_Ni_to_Nj_S
        mi, mj, mmed, hnltype = float(parts[1]), float(parts[2]), float(parts[3]), parts[4]
        return np.atleast_1d(fn(vertex, mi, mj, mmed, HNLtype=hnltype))
    if kind in ("V_to_ell_ell", "S_to_ell_ell"):
        fn = dr.gamma_V_to_ell_ell if kind.startswith("V") else dr.gamma_S_to_ell_ell
        mmed, m_ell = float(parts[1]), float(parts[2])
        return np.atleast_1d(fn(vertex, mmed, m_ell))
    raise AssertionError(f"unknown reference kind {kind!r} in key {key!r}")


def test_decay_rates_match_reference_values():
    """Every stored decay reference point must reproduce."""
    data = _load()
    references = data["values"]
    assert references, "reference file contains no points"

    failures = []
    for key, expected in references.items():
        got = np.asarray(_recompute(key, data), dtype=float).ravel()
        expected_arr = np.asarray(expected, dtype=float)
        if got.shape != expected_arr.shape:
            failures.append(f"{key}: shape {got.shape} != {expected_arr.shape}")
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            worst = float(np.nanmax(np.abs(got / expected_arr - 1.0)))
        if not np.all(np.isfinite(got)):
            failures.append(f"{key}: non-finite {got}")
        elif worst > RTOL:
            failures.append(f"{key}: max rel diff {worst:.3e} > {RTOL:.0e}\n    got      {got}\n    expected {expected_arr}")

    assert not failures, f"{len(failures)} of {len(references)} decay reference points changed:\n" + "\n".join(failures[:12])


def test_decay_evaluation_is_deterministic():
    """Repeated evaluation must be bit-identical -- no hidden RNG in the decay rates."""
    data = _load()
    key = next(iter(sorted(data["values"])))
    assert np.array_equal(_recompute(key, data), _recompute(key, data)), f"repeated evaluation of {key} is not bit-identical"


def test_decay_reference_coverage():
    """The reference set must span every decay channel, HNL type and helicity.

    Same guard as the amplitude side: a channel that is never evaluated is a channel
    whose bugs cannot be detected.
    """
    references = _load()["values"]
    kinds = {k.split("|")[0] for k in references}

    with assert_all() as errors:
        for kind in (
            "diff_Ni_Nj_gamma",
            "total_Ni_Nj_gamma",
            "diff_Ni_Nj_V",
            "total_Ni_Nj_V",
            "diff_Ni_Nj_S",
            "total_Ni_Nj_S",
            "V_to_ell_ell",
            "S_to_ell_ell",
        ):
            errors.append(soft_assert(kind in kinds, f"no reference points for the {kind!r} decay channel"))
        for hnltype in ("dirac", "majorana"):
            errors.append(soft_assert(any(hnltype in k for k in references), f"no reference points for {hnltype!r} HNLs"))
        for helicity in ("+1", "-1"):
            errors.append(soft_assert(any(k.endswith(helicity) for k in references), f"no reference points for helicity {helicity}"))


def test_differential_rates_integrate_to_the_total():
    """Integrating dGamma/dcos(theta) must reproduce the total width, in every channel.

    This ties the differential and total expressions together, and is the test that
    would have caught both of the bugs fixed alongside it:

      * gamma_Ni_to_Nj_V was missing the mi^2/mV^2 longitudinal enhancement that
        diff_gamma_Ni_to_Nj_V has, so the total under-reported the width by ~278x at
        this benchmark -- and correspondingly over-reported the HNL lifetime;
      * the Majorana branch of diff_gamma_Ni_to_Nj_gamma was missing the factor 2 that
        comes from summing the nu and nubar final states (whose (1 -/+ h cost) angular
        dependences cancel to give a flat distribution with twice the Dirac norm).

    Unlike the stored references this needs no golden values, so it stays meaningful
    even after a deliberate re-mint.
    """
    vertex, mi, mj, mmed = 1e-3, 0.5, 0.1, 0.03
    cost = np.linspace(-1.0, 1.0, 20001)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    with assert_all() as errors:
        for label, diff_fn, total_fn, args in (
            ("V", dr.diff_gamma_Ni_to_Nj_V, dr.gamma_Ni_to_Nj_V, (mmed,)),
            ("S", dr.diff_gamma_Ni_to_Nj_S, dr.gamma_Ni_to_Nj_S, (mmed,)),
            ("gamma", dr.diff_gamma_Ni_to_Nj_gamma, dr.gamma_Ni_to_Nj_gamma, ()),
        ):
            for hnltype in ("dirac", "majorana"):
                total = float(total_fn(vertex, mi, mj, *args, HNLtype=hnltype))
                # the total is summed over the parent helicity; the differential is
                # per-helicity, so average the two
                integrated = np.mean([trapz(diff_fn(cost, vertex, mi, mj, *args, HNLtype=hnltype, h=h), cost) for h in (-1, +1)])
                errors.append(
                    soft_assert(
                        abs(integrated / total - 1.0) < 1e-4,
                        f"{label} ({hnltype}): integral of the differential rate {integrated:.6e} != total {total:.6e}",
                    )
                )


def test_widths_match_external_references():
    """Anchor the absolute normalisation to results derived outside DarkNews.

    Without this the golden values only guarantee self-consistency: both sides could
    drift together. These two are independent.
    """
    v, mi, mV = 1e-3, 0.5, 0.03
    r = mV / mi

    # textbook N -> nu V with a massless daughter
    textbook_V = v**2 / (32 * np.pi) * mi**3 / mV**2 * (1 - r**2) ** 2 * (1 + 2 * r**2)
    got_V = float(dr.gamma_Ni_to_Nj_V(v, mi, 0.0, mV, HNLtype="dirac"))

    # N -> nu gamma for L = d nubar_L sigma^{mu nu} N F_{mu nu} + h.c.: the textbook DIRAC
    # width is d^2 m^3 / 4pi, and a Majorana N decays twice as fast (nu and nubar final
    # states). DarkNews used to return d^2 m^3/8pi and d^2 m^3/4pi -- half of each -- and an
    # earlier version of this test matched the Majorana number against the Dirac formula.
    # d here is t = mu_tr/2, the coupling the production cross section uses.
    dirac_gamma = v**2 * mi**3 / (4 * np.pi)
    got_dirac = float(dr.gamma_Ni_to_Nj_gamma(v, mi, 0.0, HNLtype="dirac"))
    got_majorana = float(dr.gamma_Ni_to_Nj_gamma(v, mi, 0.0, HNLtype="majorana"))

    # S -> l+ l- for a scalar coupling: g^2 m_S beta^3 / 8pi
    g, mS, ml = 0.3, 1.0, 0.2
    textbook_S = g**2 * mS / (8 * np.pi) * (1 - 4 * ml**2 / mS**2) ** 1.5
    got_S = float(dr.gamma_S_to_ell_ell(g, mS, ml))

    with assert_all() as errors:
        errors.append(soft_assert(abs(got_V / textbook_V - 1.0) < 1e-9, f"N -> nu V width {got_V:.6e} != textbook {textbook_V:.6e}\n"))
        errors.append(soft_assert(abs(got_dirac / dirac_gamma - 1.0) < 1e-9, f"Dirac N -> nu gamma width {got_dirac:.6e} != d^2 m^3/4pi {dirac_gamma:.6e}\n"))
        errors.append(soft_assert(abs(got_majorana / (2 * dirac_gamma) - 1.0) < 1e-9, f"Majorana N -> nu gamma width {got_majorana:.6e} != d^2 m^3/2pi\n"))
        errors.append(soft_assert(abs(got_S / textbook_S - 1.0) < 1e-9, f"S -> l l width {got_S:.6e} != textbook {textbook_S:.6e}\n"))


# ---------------------------------------------------------------------------------------
# differential_width(momenta): the public "re-evaluate the rate from four-momenta" API
# ---------------------------------------------------------------------------------------
# Nothing above reaches FermionDileptonDecay.differential_width or
# FermionSinglePhotonDecay.differential_width: the generator never calls them (its
# integrand evaluates the rate straight from the sampled variables), so they are used
# only by external reweighting code -- and were wrong for a long time without any test
# noticing. The three-body branch had THREE separate errors:
#   * t = m23^2 and u = m24^2 were bare dot products, i.e. missing the masses and a
#     factor 2 (exactly half the right value for electrons; outside the physical region,
#     hence nan, for muons). Fixed upstream in PR #42;
#   * phi34 was the difference of the two azimuths about z rather than the azimuth of k4
#     about the k3 axis, which is what the matrix element is written in.
# The tests below close the loop: sample the generator's own variables, build momenta with
# the generator's own phase-space routine, boost them to an arbitrary lab frame, and
# require differential_width to return the rate the generator's integrand has at that
# point. Boosting loses a few digits, hence a tolerance looser than RTOL.
CLOSED_LOOP_RTOL = 1e-6
N_CLOSED_LOOP = 2000


def _random_boost(rng, n):
    return {"EP_LAB": 1.0 + rng.random(n), "costP_LAB": 2 * rng.random(n) - 1, "phiP_LAB": 2 * np.pi * rng.random(n)}


@pytest.mark.parametrize("hnltype", ["majorana", "dirac"])
@pytest.mark.parametrize("leptons, m4", [("ee", 0.150), ("mumu", 0.400)])
@pytest.mark.parametrize("h", [-1, +1])
def test_three_body_differential_width_matches_the_generator(hnltype, leptons, m4, h):
    from DarkNews import pdg, phase_space
    from DarkNews.model import ThreePortalModel
    from DarkNews.processes import FermionDileptonDecay

    lminus, lplus = (pdg.electron, pdg.positron) if leptons == "ee" else (pdg.muon, pdg.antimuon)
    model = ThreePortalModel(m4=m4, mzprime=1.25, epsilon=1e-3, Umu4=1e-3, gD=1.0, HNLtype=hnltype)
    case = FermionDileptonDecay(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=lminus, final_lepton2=lplus, TheoryModel=model, h_parent=h)
    assert case.vector_off_shell and case.scalar_off_shell, "benchmark must be a genuine three-body decay"

    rng = np.random.default_rng(20261202)
    n = N_CLOSED_LOOP
    masses = np.array([case.m_parent, case.mm, case.mp, case.m_daughter])

    # exactly the variables, and the limits, of integrands.HNLDecay
    tmin, tmax = phase_space.three_body_tmin(*masses), phase_space.three_body_tmax(*masses)
    t = tmin + (tmax - tmin) * rng.random(n)
    umin, umax = phase_space.three_body_umin(*masses, t), phase_space.three_body_umax(*masses, t)
    u = umin + (umax - umin) * rng.random(n)
    v = np.sum(masses**2) - t - u
    c3 = 2 * rng.random(n) - 1
    phi34 = 2 * np.pi * rng.random(n)
    expected = dr.diff_gamma_Ni_to_Nj_ell_ell([t, u, v, c3, phi34], case)

    # Ni, ell-, ell+, Nj -- the order three_body_decay returns and differential_width takes
    momenta = phase_space.three_body_decay(
        {"t": t, "u": u, "c3": c3, "phi34": phi34},
        boost=_random_boost(rng, n),
        m1=masses[0],
        m2=masses[1],
        m3=masses[2],
        m4=masses[3],
        rng=rng.random,
    )
    got = case.differential_width(list(momenta))

    assert np.all(np.isfinite(got)), "differential_width returned nan/inf inside the physical region"
    worst = float(np.max(np.abs(got / expected - 1.0)))
    assert worst < CLOSED_LOOP_RTOL, f"differential_width disagrees with the generator's integrand by up to {worst:.3e}"


# Two-body decays. The generator samples `cost` and phase_space.two_body_decay puts the
# DAUGHTER neutrino at that angle, with the photon/mediator back to back. The polarized
# rates in decay_rates.py and differential_width now all use that same angle. They did
# not: the scalar and photon rates were written in the boson angle, the vector rate in the
# daughter angle, and differential_width passed the boson angle to all three -- so for a
# Dirac HNL the generator mirrored the photon and scalar channels and differential_width
# mirrored the vector one. Which reading is PHYSICAL is settled against explicit spinors
# further down; this test only requires the two code paths to agree.
@pytest.mark.parametrize("hnltype", ["majorana", "dirac"])
@pytest.mark.parametrize("channel", ["photon", "on-shell vector"])
@pytest.mark.parametrize("h", [-1, +1])
def test_two_body_differential_width_matches_the_generator(hnltype, channel, h):
    from DarkNews import Cfourvec as Cfv
    from DarkNews import pdg, phase_space
    from DarkNews.model import ThreePortalModel
    from DarkNews.processes import FermionDileptonDecay, FermionSinglePhotonDecay

    rng = np.random.default_rng(20261202)
    n = N_CLOSED_LOOP
    cost = 2 * rng.random(n) - 1  # the generator's variable
    boost = _random_boost(rng, n)

    if channel == "photon":
        model = ThreePortalModel(m4=0.2, mu_tr_mu4=1e-6, epsilon=0.0, gD=0.0, Umu4=0.0, HNLtype=hnltype)
        case = FermionSinglePhotonDecay(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, TheoryModel=model, h_parent=h)
        expected = dr.diff_gamma_Ni_to_Nj_gamma(cost=cost, vertex_ij=case.Tih, mi=case.m_parent, mj=case.m_daughter, HNLtype=hnltype, h=h)
        parent, _, photon = phase_space.two_body_decay({"cost": cost}, boost=boost, m1=case.m_parent, m2=case.m_daughter, m3=0.0, rng=rng.random)
        got = case.differential_width([parent, photon])
    else:
        model = ThreePortalModel(m4=0.42, mzprime=0.03, epsilon=1e-3, Umu4=1e-3, gD=1.0, HNLtype=hnltype)
        case = FermionDileptonDecay(
            nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=pdg.electron, final_lepton2=pdg.positron, TheoryModel=model, h_parent=h
        )
        assert case.vector_on_shell and case.scalar_off_shell, "benchmark must have an on-shell vector mediator"
        expected = dr.diff_gamma_Ni_to_Nj_V(
            cost=cost, vertex_ij=case.Dih, mi=case.m_parent, mj=case.m_daughter, mV=case.mzprime, HNLtype=hnltype, h=h
        ) * dr.gamma_V_to_ell_ell(vertex=case.TheoryModel.deV, mV=case.mzprime, m_ell=case.mm)
        parent, daughter, mediator = phase_space.two_body_decay(
            {"cost": cost}, boost=boost, m1=case.m_parent, m2=case.m_daughter, m3=case.mzprime, rng=rng.random
        )
        boost_mediator = {"EP_LAB": mediator.T[0], "costP_LAB": Cfv.get_cosTheta(mediator), "phiP_LAB": np.arctan2(mediator.T[2], mediator.T[1])}
        _, lep_a, lep_b = phase_space.two_body_decay({}, boost=boost_mediator, m1=case.mzprime, m2=case.mp, m3=case.mm, rng=rng.random)
        got = case.differential_width([parent, lep_a, lep_b, daughter])

    worst = float(np.max(np.abs(got / expected - 1.0)))
    assert worst < CLOSED_LOOP_RTOL, f"differential_width disagrees with the generator's integrand by up to {worst:.3e}"


# ---------------------------------------------------------------------------------------
# Every decay formula against explicit Dirac spinors
# ---------------------------------------------------------------------------------------
# The reference values at the top of this file pin the formulas to themselves, and the
# closed-loop tests pin differential_width to the generator. Neither can tell whether the
# formulas describe the right Lagrangian. These do: tests/spinor_reference.py computes the
# same polarized rates from 4x4 gamma matrices and explicit spinors, with the decay vertices
# fixed as the hermitian conjugates of the production ones (which test_amplitudes.py checks
# against the same module). A ratio of exactly 1 at every phase-space point confirms the
# chirality and normalisation of each vertex, which particle carries which momentum, the
# helicity sign, and the Dirac/Majorana treatment.
SPINOR_RTOL = 1e-8


@pytest.mark.parametrize("channel", ["vector", "scalar", "photon"])
@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("h", [-1, +1])
@pytest.mark.parametrize("mi, mj, mX", [(0.42, 0.0, 0.03), (0.42, 0.0, 0.30), (0.42, 0.15, 0.10)])
def test_two_body_rates_match_explicit_spinors(channel, hnltype, h, mi, mj, mX):
    """dGamma/dcos(theta_daughter) for N -> N' + {Z', h', gamma}, shape and normalisation."""
    from . import spinor_reference as sr

    coupling = 0.7 * np.exp(0.6j)  # the rates depend on the phase for a Majorana HNL and a massive daughter
    costs = np.linspace(-0.9, 0.9, 7)
    if channel == "vector":
        got = dr.diff_gamma_Ni_to_Nj_V(costs, coupling, mi, mj, mX, HNLtype=hnltype, h=h)
        total = dr.gamma_Ni_to_Nj_V(coupling, mi, mj, mX, HNLtype=hnltype)
    elif channel == "scalar":
        got = dr.diff_gamma_Ni_to_Nj_S(costs, coupling, mi, mj, mX, HNLtype=hnltype, h=h)
        total = dr.gamma_Ni_to_Nj_S(coupling, mi, mj, mX, HNLtype=hnltype)
    else:
        mX = 0.0
        got = dr.diff_gamma_Ni_to_Nj_gamma(costs, coupling, mi, mj, HNLtype=hnltype, h=h)
        total = dr.gamma_Ni_to_Nj_gamma(coupling, mi, mj, HNLtype=hnltype)

    expected = np.array([sr.two_body_rate(channel, coupling, mi, mj, mX, c, h, hnltype == "majorana") for c in costs])
    worst = float(np.max(np.abs(np.real(got) / expected - 1.0)))
    assert worst < SPINOR_RTOL, f"{channel} ({hnltype}, h={h:+d}): differential rate differs from explicit spinors by up to {worst:.2e}"

    # the total is the integral of the differential; integrate the spinor result exactly
    # (it is linear in cost) and compare with the closed-form total
    lo, hi = (sr.two_body_rate(channel, coupling, mi, mj, mX, c, h, hnltype == "majorana") for c in (-0.5, 0.5))
    assert abs(float(np.real(total)) / (lo + hi) - 1.0) < SPINOR_RTOL, f"{channel} ({hnltype}): total width differs from the integrated spinor rate"


def test_scalar_to_leptons_matches_explicit_spinors():
    from . import spinor_reference as sr

    for mS, ml in ((1.0, 0.2), (0.3, 0.1057), (1.25, 0.000511)):
        got, expected = float(dr.gamma_S_to_ell_ell(0.3, mS, ml)), sr.scalar_to_leptons_width(0.3, mS, ml)
        assert abs(got / expected - 1.0) < SPINOR_RTOL, f"S -> l l (mS={mS}, ml={ml}): {got:.6e} vs spinors {expected:.6e}"


def _three_body_case(hnltype, h, leptons, m4, couplings, model_extra=None, m_daughter=None):
    """A FermionDileptonDecay with every coupling zeroed except the ones under test."""
    from DarkNews import pdg
    from DarkNews.model import ThreePortalModel
    from DarkNews.processes import FermionDileptonDecay

    lminus, lplus = (pdg.electron, pdg.positron) if leptons == "ee" else (pdg.muon, pdg.antimuon)
    model = ThreePortalModel(m4=m4, mzprime=1.25, epsilon=1e-3, Umu4=1e-3, gD=1.0, HNLtype=hnltype, **(model_extra or {}))
    case = FermionDileptonDecay(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=lminus, final_lepton2=lplus, TheoryModel=model, h_parent=h)
    for name in ("Cih", "Dih", "Sih", "Tih", "CC_mixing1", "CC_mixing2", "Cv", "Ca", "Dv", "Da", "Ds", "Dp"):
        setattr(case, name, 0.0)
    for name, value in couplings.items():
        setattr(case, name, value)
    if m_daughter is not None:
        case.m_daughter = m_daughter
    # one daughter state with the couplings under test. CC_mixing1 is the mixing product of the
    # lepton-number-conserving W diagram.
    case.daughter_states = [dict(c=case.Cih, d=case.Dih, s=case.Sih, t=case.Tih, cc_lnc=case.CC_mixing1, cc_lnv=0.0)]
    return case


def _three_body_amplitudes(name, case, majorana):
    from DarkNews import const

    from . import spinor_reference as sr

    # the Z' keeps the q_mu q_nu / M^2 term of its propagator. For the Z it is dropped (m_l m_N / M_Z^2).
    zprime = sr.amp_vector_exchange(case.Dih, case.mzprime, case.Dv, case.Da, majorana, longitudinal=True)
    zboson = sr.amp_vector_exchange(case.Cih, const.MZBOSON, case.Cv, case.Ca, majorana, longitudinal=False)
    scalar = sr.amp_scalar_exchange(case.Sih, case.mhprime, case.Ds, case.Dp, majorana)
    dipole = sr.amp_dipole(case.Tih, const.eQED, majorana)
    return {
        "zprime": [zprime],
        "zboson": [zboson],
        "wboson": [sr.amp_charged_current(const.gweak, const.MW)],
        "dipole": [dipole],
        "scalar": [scalar],
        "zprime+dipole": [zprime, dipole],
        "scalar+dipole": [scalar, dipole],
        "zprime+scalar+dipole": [zprime, scalar, dipole],
        "zprime+scalar": [zprime, scalar],
        "zboson+scalar": [zboson, scalar],
    }[name]


_SCALAR_MODEL = dict(s_mu4=1e-3, theta=1e-3, mhprime=1.25)
_DIPOLE_MODEL = dict(mu_tr_mu4=1e-6)
# label: (amplitudes, DarkNews diagram, couplings, leptons, m4, daughter mass, extra model kwargs)
_THREE_BODY_CASES = {
    "Z' exchange, vector coupling": ("zprime", "KinMix_SQR", dict(Dih=0.3, Dv=0.2), "ee", 0.150, None, None),
    "Z' exchange, V and A, muons, massive daughter": ("zprime", "KinMix_SQR", dict(Dih=0.3, Dv=0.2, Da=0.11), "mumu", 0.400, 0.05, None),
    "Z exchange (neutral current)": ("zboson", "NC_SQR", dict(Cih=0.3, Cv=0.2, Ca=0.11), "ee", 0.150, None, None),
    "W exchange (charged current)": ("wboson", "CC_SQR", dict(CC_mixing1=1.0), "mumu", 0.400, None, None),
    "dipole, electrons": ("dipole", "TMM_SQR", dict(Tih=0.3), "ee", 0.150, None, _DIPOLE_MODEL),
    "dipole, muons": ("dipole", "TMM_SQR", dict(Tih=0.3), "mumu", 0.400, None, _DIPOLE_MODEL),
    "dipole, muons, massive daughter": ("dipole", "TMM_SQR", dict(Tih=0.3), "mumu", 0.400, 0.05, _DIPOLE_MODEL),
    "Z' and dipole together, massive daughter": ("zprime+dipole", "total", dict(Dih=0.3, Dv=0.2, Da=0.11, Tih=0.02), "mumu", 0.400, 0.05, _DIPOLE_MODEL),
    "complex couplings, Z', scalar, and dipole together": (
        "zprime+scalar+dipole",
        "total",
        dict(Dih=0.3 * np.exp(0.7j), Dv=0.2, Da=0.11, Sih=0.3 * np.exp(-0.4j), Ds=0.2, Dp=0.13, Tih=0.02 * np.exp(1.9j)),
        "mumu",
        0.400,
        0.05,
        dict(mu_tr_mu4=1e-6, s_mu4=1e-3, theta=1e-3, mhprime=1.25),
    ),
    "scalar and dipole together": ("scalar+dipole", "total", dict(Sih=0.3, Ds=0.2, Tih=0.02), "mumu", 0.400, 0.05, dict(mu_tr_mu4=1e-6, **_SCALAR_MODEL)),
    "scalar exchange, S and P, massive daughter": ("scalar", "Scalar_SQR", dict(Sih=0.3, Ds=0.2, Dp=0.13), "mumu", 0.400, 0.05, _SCALAR_MODEL),
    "Z' and scalar together": ("zprime+scalar", "total", dict(Dih=0.3, Dv=0.2, Da=0.11, Sih=0.3, Ds=0.2, Dp=0.13), "mumu", 0.400, None, _SCALAR_MODEL),
    "Z' and scalar together, massive daughter": ("zprime+scalar", "total", dict(Dih=0.3, Dv=0.2, Da=0.11, Sih=0.3, Ds=0.2, Dp=0.13), "mumu", 0.400, 0.05, _SCALAR_MODEL),
    "Z and scalar together": ("zboson+scalar", "total", dict(Cih=30.0, Cv=20.0, Ca=11.0, Sih=3e-4, Ds=0.2, Dp=0.13), "ee", 0.150, 0.02, _SCALAR_MODEL),
}


def _three_body_worst(label, hnltype, h, n=10, cases=_THREE_BODY_CASES, amplitudes=None):
    from . import spinor_reference as sr

    amp_name, diagram, couplings, leptons, m4, m_daughter, model_extra = cases[label]
    case = _three_body_case(hnltype, h, leptons, m4, couplings, model_extra, m_daughter)
    masses = (case.m_parent, case.mm, case.mp, case.m_daughter)
    amps = amplitudes(case) if amplitudes else _three_body_amplitudes(amp_name, case, hnltype == "majorana")
    rng = np.random.default_rng(20261202)
    ratios = []
    for _ in range(n):
        k2, k3, k4 = sr.three_body_point(masses, rng)
        got = float(np.ravel(np.real(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k2, k3, k4), case, diagrams=[diagram])))[0])
        ratios.append(got / sr.three_body_rate(amps, masses, k2, k3, k4, h))
    return np.array(ratios)


@pytest.mark.parametrize("label", list(_THREE_BODY_CASES))
@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("h", [-1, +1])
def test_three_body_rates_match_explicit_spinors(label, hnltype, h):
    """N -> l- l+ N', diagram by diagram, at random phase-space points.

    The momenta come from an independent phase-space generator, and the variables DarkNews
    takes -- t = m23^2, u = m24^2, the l+ polar angle c3 and phi34 -- are MEASURED from them,
    so this also confirms the particle-to-momentum assignment (k2 = l-, k3 = l+, k4 = N').
    """
    ratios = _three_body_worst(label, hnltype, h)
    worst = float(np.max(np.abs(ratios - 1.0)))
    assert worst < SPINOR_RTOL, f"{label} ({hnltype}, h={h:+d}): DarkNews / explicit spinors = {ratios}"


# ---------------------------------------------------------------------------------------
# Internal conversion: a relation between two rates that no convention can move
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("mN", [0.05, 0.150, 0.40])
def test_dipole_internal_conversion_matches_kroll_wada(hnltype, mN):
    """Gamma(N -> nu e+ e- via gamma*) / Gamma(N -> nu gamma) is fixed by QED alone.

    The virtual photon of the dipole decay converts to a pair with the Kroll-Wada
    probability, for a sigma^{mu nu} q_nu vertex and a massless daughter:

        dGamma_ee/dq2 = Gamma_gamma * alpha/(3 pi q2) * sqrt(1 - 4 me^2/q2) (1 + 2 me^2/q2)
                                    * (1 - q2/mN^2)^2 (1 + q2/(2 mN^2))

    The dipole coupling, the Lagrangian normalisation and the Dirac/Majorana counting all
    cancel in the ratio, so this ties the three-body rate (vegas over
    diff_gamma_Ni_to_Nj_ell_ell) to the two-body one (gamma_Ni_to_Nj_gamma) with nothing
    left to choose. Before the decay sector was put on one Lagrangian the ratio was 0.50
    of this for a Dirac HNL and 0.25 for a Majorana one: the three-body vertex used half
    the coupling, and the Majorana three-body rate was the single-chirality Dirac one.
    """
    from scipy.integrate import quad

    from DarkNews import const, pdg
    from DarkNews.model import ThreePortalModel
    from DarkNews.processes import FermionDileptonDecay

    me, alpha = const.m_e, const.alphaQED

    def integrand(log_q2):
        q2 = np.exp(log_q2)
        return alpha / (3 * np.pi) * np.sqrt(1 - 4 * me**2 / q2) * (1 + 2 * me**2 / q2) * (1 - q2 / mN**2) ** 2 * (1 + q2 / (2 * mN**2))

    kroll_wada = quad(integrand, np.log(4 * me**2), np.log(mN**2), limit=400, epsrel=1e-10)[0]

    model = ThreePortalModel(m4=mN, mu_tr_mu4=2e-6, epsilon=0.0, gD=0.0, Umu4=0.0, HNLtype=hnltype)
    case = FermionDileptonDecay(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=pdg.electron, final_lepton2=pdg.positron, TheoryModel=model, h_parent=-1)
    np.random.seed(20261202)  # vegas draws from numpy's global stream here
    three_body = float(case.total_width(NINT=10, NEVAL=20000, NINT_warmup=10, NEVAL_warmup=5000))
    two_body = float(dr.gamma_Ni_to_Nj_gamma(case.Tih, mN, 0.0, HNLtype=hnltype))

    ratio = three_body / two_body / kroll_wada
    assert abs(ratio - 1.0) < 5e-3, f"Gamma_ee/Gamma_gamma = {three_body / two_body:.5e}, Kroll-Wada gives {kroll_wada:.5e} (ratio {ratio:.4f})"


# ---------------------------------------------------------------------------------------
# The HNL made by an antineutrino
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("h_physical", [-1, +1])
def test_dirac_antiparticle_decay_is_the_cp_conjugate(h_physical):
    """Nbar -> l- l+ nubar from the Hermitian-conjugate operators, against the rule DarkNews uses.

    DarkNews evaluates the expressions of the N at the helicity label h_parent = -h(Nbar), with the
    momenta of l- and l+ exchanged (FermionDileptonDecay with conjugate=True). The couplings are
    complex, the Z' has vector and axial lepton couplings, and the scalar is on, so that the
    lepton-charge asymmetry and the T-odd term are both exercised.
    """
    from . import spinor_reference as sr

    couplings = dict(Dih=0.3 * np.exp(0.7j), Dv=0.2, Da=0.11, Sih=0.3 * np.exp(-0.4j), Ds=0.2)
    case = _three_body_case("dirac", -h_physical, "mumu", 0.400, couplings, _SCALAR_MODEL, 0.05)
    masses = (case.m_parent, case.mm, case.mp, case.m_daughter)
    rng = np.random.default_rng(20261213)
    ratios, asymmetry = [], []
    for _ in range(8):
        k_minus, k_plus, k4 = sr.three_body_point(masses, rng)
        expected = sr.antiparticle_three_body_rate(case.Dih, case.mzprime, case.Dv, case.Da, case.Sih, case.mhprime, case.Ds, masses, k_minus, k_plus, k4, h_physical)
        # the positive lepton takes the place of l- in the expressions of the N, and vice versa
        got = float(np.ravel(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k_plus, k_minus, k4), case))[0])
        unswapped = float(np.ravel(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k_minus, k_plus, k4), case))[0])
        ratios.append(got / expected)
        asymmetry.append(unswapped / expected)
    assert np.max(np.abs(np.array(ratios) - 1)) < SPINOR_RTOL, f"Nbar decay (h={h_physical:+d}): DarkNews / explicit spinors = {ratios}"
    assert np.max(np.abs(np.array(asymmetry) - 1)) > 1e-2, "the test must be sensitive to the exchange of the leptons"


def test_majorana_decay_is_cp_symmetric():
    """A Majorana N made by an antineutrino has the opposite helicity. DarkNews keeps the label and
    exchanges the leptons, which must be the same thing: rate(h; l-, l+) = rate(-h; l+, l-)."""
    from . import spinor_reference as sr

    couplings = dict(Dih=0.3 * np.exp(0.7j), Dv=0.2, Da=0.11, Sih=0.3 * np.exp(-0.4j), Ds=0.2, Tih=0.02 * np.exp(1.9j))
    extra = dict(mu_tr_mu4=1e-6, **_SCALAR_MODEL)
    plus, minus = (_three_body_case("majorana", h, "mumu", 0.400, couplings, extra, 0.05) for h in (+1, -1))
    masses = (plus.m_parent, plus.mm, plus.mp, plus.m_daughter)
    rng = np.random.default_rng(20261213)
    for _ in range(8):
        k2, k3, k4 = sr.three_body_point(masses, rng)
        a = float(np.ravel(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k2, k3, k4), plus))[0])
        b = float(np.ravel(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k3, k2, k4), minus))[0])
        assert abs(a / b - 1) < SPINOR_RTOL


def test_majorana_w_exchange_matches_explicit_spinors():
    """Both W diagrams of a Majorana HNL: the lepton-number-conserving one and the violating one.

    Each is compared with explicit spinors. They reach opposite helicities of the daughter, so their
    rates add. The violating diagram does interfere with the right-handed part of the Majorana Z vertex,
    and CP fixes that sign: rate(h; l-, l+) = rate(-h; l+, l-) holds for the sign in the code and fails
    by O(1) for the opposite one.
    """
    from DarkNews import const

    from . import spinor_reference as sr

    mixing, cZ = 0.37, 0.21
    cases = {h: _three_body_case("majorana", h, "mumu", 0.400, dict(Cv=-0.04, Ca=-0.5)) for h in (+1, -1)}
    masses = (0.400, cases[1].mm, cases[1].mp, 0.0)

    def rate(h, k_minus, k_plus, k4, c=0.0, lnc=0.0, lnv=0.0):
        cases[h].daughter_states = [dict(c=c, d=0.0, s=0.0, t=0.0, cc_lnc=lnc, cc_lnv=lnv)]
        return float(np.ravel(dr.diff_gamma_Ni_to_Nj_ell_ell(sr.three_body_variables(masses, k_minus, k_plus, k4), cases[h]))[0])

    rng = np.random.default_rng(20261214)
    for _ in range(8):
        k2, k3, k4 = sr.three_body_point(masses, rng)
        for h in (+1, -1):
            conserving, violating = sr.majorana_charged_current_rates(const.gweak, const.MW, masses, k2, k3, k4, h)
            assert abs(rate(h, k2, k3, k4, lnc=mixing) / (mixing**2 * conserving) - 1) < SPINOR_RTOL
            assert abs(rate(h, k2, k3, k4, lnv=mixing) / (mixing**2 * violating) - 1) < SPINOR_RTOL
            assert abs(rate(h, k2, k3, k4, lnc=mixing, lnv=mixing) / (mixing**2 * (conserving + violating)) - 1) < SPINOR_RTOL
        # the two diagrams are distinct functions of the kinematics
        assert abs(conserving / violating - 1) > 1e-3
        symmetric = rate(+1, k2, k3, k4, cZ, mixing, mixing) / rate(-1, k3, k2, k4, cZ, mixing, mixing)
        opposite = rate(+1, k2, k3, k4, cZ, mixing, -mixing) / rate(-1, k3, k2, k4, cZ, mixing, -mixing)
        assert abs(symmetric - 1) < SPINOR_RTOL
        assert abs(opposite - 1) > 1e-2


def test_generator_exchanges_the_leptons_for_antineutrinos():
    """The event writer and differential_width must both apply the exchange, so that the momenta in
    the events and the density evaluated on them refer to the same charges."""
    from DarkNews import integrands, pdg
    from DarkNews.model import ThreePortalModel
    from DarkNews.processes import FermionDileptonDecay

    model = ThreePortalModel(m4=0.4, mzprime=1.25, epsilon=1e-3, Umu4=1e-3)
    kwargs = dict(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=pdg.muon, final_lepton2=pdg.antimuon, TheoryModel=model, h_parent=-1)
    normal, conjugate = FermionDileptonDecay(**kwargs), FermionDileptonDecay(conjugate=True, **kwargs)
    PN = np.array([[1.0, 0.0, 0.0, np.sqrt(1.0 - 0.4**2)]])
    samples = np.array([[0.3], [0.6], [0.2], [0.7]])
    a = integrands.get_decay_momenta_from_vegas_samples(samples, normal, PN)
    b = integrands.get_decay_momenta_from_vegas_samples(samples, conjugate, PN)
    # the azimuth about the flight direction is drawn at random, so we compare energies and p_z
    for i in (0, 3):
        assert np.allclose(a["P_decay_ell_minus"][:, i], b["P_decay_ell_plus"][:, i]) and np.allclose(a["P_decay_ell_plus"][:, i], b["P_decay_ell_minus"][:, i])
    assert not np.allclose(a["P_decay_ell_minus"][:, 0], a["P_decay_ell_plus"][:, 0]), "the two leptons must differ for the test to mean anything"
    momenta = lambda d: [d["P_decay_N_parent"], d["P_decay_ell_minus"], d["P_decay_ell_plus"], d["P_decay_N_daughter"]]  # noqa: E731
    assert np.allclose(normal.differential_width(momenta(a)), conjugate.differential_width(momenta(b)), rtol=1e-12)
