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

    # N -> nu gamma via a dipole d: Gamma = d^2 m^3 / 4pi, confirmed independently by
    # an explicit-spinor calculation (MINT physics_studies/validate_dipole_xsecs.py)
    anchor_gamma = v**2 * mi**3 / (4 * np.pi)
    got_gamma = float(dr.gamma_Ni_to_Nj_gamma(v, mi, 0.0, HNLtype="majorana"))

    with assert_all() as errors:
        errors.append(soft_assert(abs(got_V / textbook_V - 1.0) < 1e-9, f"N -> nu V width {got_V:.6e} != textbook {textbook_V:.6e}"))
        errors.append(soft_assert(abs(got_gamma / anchor_gamma - 1.0) < 1e-9, f"N -> nu gamma width {got_gamma:.6e} != d^2 m^3/4pi {anchor_gamma:.6e}"))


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


# Two-body decays. For a Majorana HNL the distributions are flat, so the loop closes
# trivially. For a Dirac HNL it does NOT, and this is recorded rather than papered over:
# the generator and differential_width disagree about which particle `cost` belongs to.
#   * integrands.py samples `cost` and phase_space.two_body_decay puts the DAUGHTER
#     neutrino (k2) at that angle, with the photon/mediator back to back at -cost;
#   * differential_width passes the cosine of the PHOTON/MEDIATOR direction, which is also
#     what the diff_gamma_Ni_to_Nj_V docstring says cost means.
# The two therefore differ by exactly cost -> -cost (verified to 1e-13), so one of them
# has the forward/backward asymmetry of a polarised Dirac HNL mirrored. A helicity
# argument for N_R -> nu_L gamma gives dGamma ~ (1 - h cos(theta_gamma)), which would make
# differential_width right and the GENERATED Dirac angular distributions mirrored -- but
# that is a physics call for the maintainers, and changing the generator moves every
# seeded Dirac reference. Marked strict so that whoever settles it is told to update this.
_DIRAC_ANGLE_CONVENTION = pytest.mark.xfail(
    strict=True, reason="open question: the generator takes cost as the daughter-neutrino angle, differential_width as the photon/mediator angle"
)


@pytest.mark.parametrize("hnltype", ["majorana", pytest.param("dirac", marks=_DIRAC_ANGLE_CONVENTION)])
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
