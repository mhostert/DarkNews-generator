#!/usr/bin/env python3
"""Platform-independent regression test for the scattering amplitudes.

Why this exists
---------------
test_physics.py pins seeded Monte-Carlo *integrals* -- whole event rates. Those are
reproducible (the generation is fully and portably seeded), but they are coarse: a
single number per configuration, dominated by whichever diagram happens to be largest.
A sign error in an interference term, or a broken form factor in one regime, can hide
inside a rate that still lands within tolerance.

This module is the fine-grained net. It evaluates dsigma/dQ2 at FIXED points in
(Enu, Q2) -- no sampling, no integrator, no adaptive state -- across every model,
target, regime and helicity, plus the DIS regime through dis_diff_xsec_total. The only
platform freedom is 1-2 ulp in the exp/sqrt inside the form factors (~1e-15 relative),
so it asserts at 1e-10: five orders tighter than the rate tests, and reproducible
anywhere. It is also fast (well under a second), because nothing is integrated.

Coverage is enforced, not assumed: test_every_diagram_is_exercised checks that each
implemented squared/interference term is actually non-zero somewhere in the reference
set.

Regenerating
------------
If a change is intended to move the amplitudes, regenerate the references with
``python tests/data/generate_amplitude_references.py`` and review the diff: every
number that moves is a physics change that should be explainable.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import DarkNews as dn
from DarkNews import phase_space

from .helpers import assert_all, soft_assert

REFERENCE_FILE = Path(__file__).parent / "data" / "amplitude_references.json"

# Comfortably above the ~1e-15 that differing libm implementations can produce, and far
# below anything a genuine physics change would cause.
RTOL = 1e-10

# The SUBDOMINANT helicity of each portal (flipping for the vector and neutral-current
# channels, conserving for the dipole) is a small remainder of large cancelling terms. At
# high energy it is pure round-off: at 1e5 GeV the flipping vector amplitude sits at 1e-16
# of the conserving one, comes out NEGATIVE at 40 of the reference points, and moves by
# O(1) under a one-ulp change of the input energy (by 5e-4 already at 20 GeV). Such values
# are reproducible on one machine but carry no physics and need not survive a different
# libm, so they are compared with an absolute floor tied to the other helicity: digits
# below FLOOR of the helicity-summed cross section are not tested.
FLOOR = 1e-12

# The dipole amplitudes on a neutron (F1 = 0, so the F2 term is all there is) are a difference of
# terms that cancel as M^2 / s. A 60-digit evaluation of the kernel shows that double precision
# keeps 1e-11 of the helicity-summed cross section at 20 GeV, 2e-6 at 500 GeV, and 2e-3 at 1e5 GeV,
# for the Python and for the compiled kernels alike. The two order the operations differently, so
# they differ from each other, and from the stored values, by that much. Digits below this
# accuracy are not tested at these points. A form of the amplitudes that is stable at high
# energy would remove the exception.
KERNEL_ROUNDOFF = {"500": 1e-5, "100000": 1e-2}


def _kernel_roundoff(case, regime, energy):
    return KERNEL_ROUNDOFF.get(energy, 0.0) if regime == "n-el" and case in ("dipole", "full_portal") else 0.0


# Must stay in sync with generate_amplitude_references.py.
CASES = {
    "dipole": dict(name="dipole", m4=0.200, mu_tr_mu4=2e-6),
    "vector_heavy": dict(name="vector_h", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=1.25),
    "vector_light": dict(name="vector_l", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=0.03),
    "scalar_heavy": dict(name="scalar_h", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0),
    "scalar_light": dict(name="scalar_l", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=0.03, epsilon=0.0, gD=0.0),
    "generic": dict(name="generic", m4=0.200, d_mu4=1e-3, c_mu4=1e-3, s_mu4=1e-3, mzprime=1.25, mhprime=1.25),
    # Z-Z' MASS mixing: gives the Z' an axial coupling to quarks, which kinetic mixing alone does not.
    "mass_mixed": dict(name="mass_mixed", m4=0.200, epsilon=1e-3, epsilonZ=1e-3, Umu4=1e-3, mzprime=1.25),
    # every portal on at once -- the interference terms need two portals simultaneously,
    # which the single-portal cases above switch off.
    "full_portal": dict(
        name="full_portal",
        m4=0.200,
        epsilon=1e-3,
        epsilonZ=1e-3,
        Umu4=1e-3,
        s_mu4=1e-3,
        theta=1e-3,
        mu_tr_mu4=2e-6,
        mzprime=1.25,
        mhprime=1.25,
    ),
}


def _load_references():
    if not REFERENCE_FILE.exists():
        pytest.skip(f"{REFERENCE_FILE} is missing; regenerate it with tests/data/generate_amplitude_references.py")
    with open(REFERENCE_FILE) as f:
        return json.load(f)


def _evaluate(case, target_name, regime, helicity, projectile, Enu, q2_fractions, limits=phase_space):
    """Recompute one reference point. Returns None if the point is not physical.

    The Q2 points are fractions of the range given by `limits`, the module with the Q2 limits.
    """
    model = dn.model.ThreePortalModel(**CASES[case])
    proc = dn.UpscatteringProcess(
        nu_projectile=getattr(dn.pdg, projectile),
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget(target_name),
        scattering_regime=regime,
        TheoryModel=model,
        helicity=helicity,
    )
    if Enu < proc.Ethreshold:
        return None
    M = proc.target.mass
    q2min = float(limits.upscattering_Q2min(Enu, proc.m_ups, M))
    q2max = float(limits.upscattering_Q2max(Enu, proc.m_ups, M))
    if not np.isfinite(q2min) or not np.isfinite(q2max) or q2max <= q2min:
        return None
    Q2 = np.array([q2min * (q2max / q2min) ** f for f in q2_fractions])
    return np.atleast_1d(np.asarray(proc.diff_xsec_Q2(Enu, Q2, diagrams=["total"]), dtype=float))


def _reference_toy_pdf():
    """Deterministic analytic PDF, so the DIS amplitudes get golden-value coverage
    without needing a downloaded grid set. MUST match the definition in
    tests/data/generate_amplitude_references.py."""
    from DarkNews.pdf import CallablePDF

    def xf(pid, x, Q2):
        xa = np.asarray(x, dtype=float)
        if abs(pid) in (1, 2):
            return 0.3 * (1.0 - xa) ** 3
        return 0.05 * (1.0 - xa) ** 5

    return CallablePDF(xf)


def _evaluate_dis(case, helicity, Enu, dis_xy):
    """Recompute one DIS reference point (summed over every DIS channel the model has)."""
    from DarkNews.integrands import dis_diff_xsec_total

    model = dn.model.ThreePortalModel(**CASES[case])
    proc = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("O16"),
        scattering_regime="DIS",
        TheoryModel=model,
        helicity=helicity,
        dis_pdf=_reference_toy_pdf(),
    )
    xs = np.array([p[0] for p in dis_xy])
    ys = np.array([p[1] for p in dis_xy])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.atleast_1d(np.asarray(dis_diff_xsec_total(np.full_like(xs, Enu), xs, ys, proc), dtype=float))


def test_dis_amplitudes_match_reference_values():
    """Golden-value coverage for the DIS regime, which diff_xsec_Q2 cannot reach.

    Covers the dipole, neutral-current and Z' DIS channels together via
    dis_diff_xsec_total, i.e. exactly what the generator sums.
    """
    data = _load_references()
    dis_xy = [tuple(p) for p in data.get("dis_xy", [])]
    references = data.get("dis_values", {})
    assert references, "reference file contains no DIS points"

    failures = []
    for key, expected in references.items():
        case, helicity, energy = key.split("|")
        got = _evaluate_dis(case, helicity, float(energy), dis_xy)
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

    assert not failures, f"{len(failures)} of {len(references)} DIS reference points changed:\n" + "\n".join(failures[:10])


# Every squared and interference term the amplitude code implements. If a new one is
# added, it belongs here and in a CASES entry that switches it on -- otherwise the
# golden-value net silently never touches it.
ALL_DIAGRAMS = (
    "TMM_SQR",
    "NC_SQR",
    "KinMix_SQR",
    "Scalar_SQR",
    "KinMix_NC_inter",
    "Scalar_NC_inter",
    "Scalar_KinMix_inter",
    "TMM_NC_inter",
    "TMM_KinMix_inter",
    "Scalar_TMM_inter",
)


def test_every_diagram_is_exercised():
    """Each implemented diagram must be non-zero for at least one reference case.

    A regression net that never evaluates a diagram cannot detect a bug in it. The
    interference terms need two portals switched on simultaneously, which the
    full_portal case provides.
    """
    target = dn.detector.NuclearTarget("C12")
    Enu = 20.0
    exercised = {}
    for case, kwargs in CASES.items():
        model = dn.model.ThreePortalModel(**kwargs)
        for regime in ("coherent", "p-el"):
            for helicity in ("conserving", "flipping"):
                proc = dn.UpscatteringProcess(
                    nu_projectile=dn.pdg.numu,
                    nu_upscattered=model.neutrino4,
                    nuclear_target=target,
                    scattering_regime=regime,
                    TheoryModel=model,
                    helicity=helicity,
                )
                M = proc.target.mass
                q2min = dn.phase_space.upscattering_Q2min(Enu, proc.m_ups, M)
                q2max = dn.phase_space.upscattering_Q2max(Enu, proc.m_ups, M)
                Q2 = np.geomspace(q2min, q2max, 4)
                s_mand = M**2 + 2 * Enu * M
                t = -Q2
                u = 2 * M**2 + proc.m_ups**2 - s_mand - t
                contributions = dn.amplitudes.upscattering_dxsec_dQ2([s_mand, t, u], proc, diagrams=["all"])
                if not isinstance(contributions, dict):
                    continue
                for name, value in contributions.items():
                    if name != "total" and np.any(np.abs(np.atleast_1d(value)) > 0):
                        exercised.setdefault(name, set()).add(case)

    with assert_all() as errors:
        for diagram in ALL_DIAGRAMS:
            errors.append(soft_assert(diagram in exercised, f"no reference case exercises the {diagram!r} diagram -- it is untested"))


def test_amplitudes_match_reference_values():
    """Every stored (model, target, regime, helicity, energy) point must reproduce.

    This is the regression net that test_physics.py's seeded event rates were meant to
    be, but which they cannot provide off a single machine.
    """
    data = _load_references()
    q2_fractions = data["q2_fractions"]
    references = data["values"]
    assert references, "reference file contains no points"

    failures = []
    checked = 0
    for key, expected in references.items():
        case, target_name, regime, helicity, projectile, energy = key.split("|")
        got = _evaluate(case, target_name, regime, helicity, projectile, float(energy), q2_fractions)
        if got is None:
            failures.append(f"{key}: point became unphysical (kinematic limits changed?)")
            continue
        expected_arr = np.asarray(expected, dtype=float)
        if got.shape != expected_arr.shape:
            failures.append(f"{key}: shape {got.shape} != reference {expected_arr.shape}")
            continue
        other = "flipping" if helicity == "conserving" else "conserving"
        partner = np.abs(np.asarray(references["|".join([case, target_name, regime, other, projectile, energy])], dtype=float))
        allowed = RTOL * np.abs(expected_arr) + (FLOOR + _kernel_roundoff(case, regime, energy)) * (np.abs(expected_arr) + partner)
        excess = np.abs(got - expected_arr) - allowed
        if not np.all(np.isfinite(got)):
            failures.append(f"{key}: produced non-finite values {got}")
        elif np.any(excess > 0):
            with np.errstate(invalid="ignore", divide="ignore"):
                worst = float(np.nanmax(np.abs(got / expected_arr - 1.0)))
            failures.append(f"{key}: max rel diff {worst:.3e} beyond RTOL={RTOL:.0e} and the round-off floor\n    got      {got}\n    expected {expected_arr}")
        # a cross section is positive wherever it is above the round-off floor
        if np.any(got < -FLOOR * (np.abs(got) + partner)):
            failures.append(f"{key}: negative differential cross section above the round-off floor: {got}")
        checked += 1

    assert checked > 0, "no reference points were actually evaluated"
    assert not failures, f"{len(failures)} of {len(references)} amplitude reference points changed:\n" + "\n".join(failures[:15])


def test_amplitude_evaluation_is_deterministic():
    """Evaluating the same point twice must give bit-identical results.

    Guards the property the whole approach rests on: no hidden RNG, no adaptive state.
    """
    data = _load_references()
    q2_fractions = data["q2_fractions"]
    key = next(iter(sorted(data["values"])))
    case, target_name, regime, helicity, projectile, energy = key.split("|")

    first = _evaluate(case, target_name, regime, helicity, projectile, float(energy), q2_fractions)
    second = _evaluate(case, target_name, regime, helicity, projectile, float(energy), q2_fractions)
    assert np.array_equal(first, second), f"repeated evaluation of {key} is not bit-identical: {first} vs {second}"


def test_reference_coverage():
    """The reference set must actually span the models and regimes we care about.

    Cheap insurance against a regeneration that silently drops most of the grid.
    """
    references = _load_references()["values"]
    seen_cases = {k.split("|")[0] for k in references}
    seen_regimes = {k.split("|")[2] for k in references}
    seen_helicities = {k.split("|")[3] for k in references}

    with assert_all() as errors:
        for case in CASES:
            errors.append(soft_assert(case in seen_cases, f"no reference points for the {case!r} model"))
        for regime in ("coherent", "p-el", "n-el"):
            errors.append(soft_assert(regime in seen_regimes, f"no reference points for the {regime!r} regime"))
        for projectile in ("numu", "numubar"):
            errors.append(soft_assert(projectile in {k.split("|")[4] for k in references}, f"no reference points for a {projectile} projectile"))
        for helicity in ("conserving", "flipping"):
            errors.append(soft_assert(helicity in seen_helicities, f"no reference points for {helicity!r} helicity"))
        errors.append(soft_assert(len(references) > 100, f"reference set looks truncated: only {len(references)} points"))


# ---------------------------------------------------------------------------------------
# The differential cross section must integrate to the total
# ---------------------------------------------------------------------------------------
# The golden values above pin diff_xsec_Q2 to itself, so they cannot tell a correct
# amplitude from a consistently wrong one -- and for a long time they pinned a wrong one.
# diff_xsec_Q2 built the Mandelstam u with m_ups where m_ups^2 belongs (fixed upstream in
# PR #43), while the generator's integrands compute u themselves and were always right.
# The two public routes to the same cross section therefore disagreed: mildly for the
# helicity-conserving channels (0.3-3%), and wildly for the helicity-flipping vector
# channels, where the old differential integrated to a NEGATIVE number hundreds of times
# the true total. Tying the differential to the vegas total closes that gap for good.
@pytest.mark.parametrize("case", ["dipole", "vector_heavy", "vector_light"])
@pytest.mark.parametrize("regime", ["coherent", "p-el"])
@pytest.mark.parametrize("helicity", ["conserving", "flipping"])
def test_differential_xsec_integrates_to_the_total(case, regime, helicity):
    from scipy.integrate import quad

    from DarkNews import phase_space

    Enu = 2.0
    model = dn.model.ThreePortalModel(**CASES[case])
    proc = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("C12"),
        scattering_regime=regime,
        TheoryModel=model,
        helicity=helicity,
    )

    q2min = phase_space.upscattering_Q2min(Enu, proc.m_ups, proc.MA)
    q2max = phase_space.upscattering_Q2max(Enu, proc.m_ups, proc.MA)

    def integrand(log_q2):
        q2 = np.exp(log_q2)
        return float(proc.diff_xsec_Q2(Enu, np.array([q2]))[0]) * q2

    # diff_xsec_Q2, scalar_total_xsec and total_xsec all carry the constituent multiplicity
    # (Z for p-el). scalar_total_xsec used not to, so this ratio came out as exactly Z.
    quadrature = quad(integrand, np.log(q2min), np.log(q2max), limit=400, epsrel=1e-8)[0]

    np.random.seed(20261202)  # vegas draws from numpy's global stream here
    total = proc.scalar_total_xsec(Enu, NINT=10, NEVAL=20000, NINT_warmup=5, NEVAL_warmup=2000)

    assert total > 0 and quadrature > 0, f"cross sections must be positive: quadrature {quadrature:.4e}, vegas {total:.4e}"
    assert abs(quadrature / total - 1.0) < 1e-3, f"integrated dsigma/dQ2 = {quadrature:.6e} but the vegas total is {total:.6e}"

    # the three public entry points agree on the multiplicity convention
    via_total_xsec = float(proc.total_xsec(Enu, NINT=10, NEVAL=20000, NINT_warmup=5, NEVAL_warmup=2000, seed=20261202))
    assert abs(via_total_xsec / total - 1.0) < 1e-3, f"total_xsec {via_total_xsec:.6e} and scalar_total_xsec {total:.6e} disagree"
    per_diagram = proc.diff_xsec_Q2(Enu, np.array([np.sqrt(q2min * q2max)]), diagrams=["all"])
    summed = float(proc.diff_xsec_Q2(Enu, np.array([np.sqrt(q2min * q2max)]))[0])
    assert abs(float(per_diagram["total"][0]) / summed - 1.0) < 1e-12, "diff_xsec_Q2 per-diagram and summed outputs differ in normalisation"


# ---------------------------------------------------------------------------------------
# The production vertices, against explicit spinors
# ---------------------------------------------------------------------------------------
def _point_target(mass, coupling):
    """A point-like spin-1/2 target of unit charge, with the same vector coupling to every mediator."""
    from DarkNews.amplitudes import PointLikeTarget

    return PointLikeTarget(mass, cV=coupling, dV=coupling, dS=coupling, charge=1.0)


_PRODUCTION_PORTALS = {
    # portal: (model kwargs, diagram, attribute holding the neutrino coupling)
    "dipole": (dict(mu_tr_mu4=1e-6, epsilon=0.0, gD=0.0, Umu4=0.0), "TMM_SQR", "Tij"),
    "vector": (dict(epsilon=1e-3, Umu4=1e-3, gD=1.0, mzprime=1.25), "KinMix_SQR", "Vij"),
    "scalar": (dict(s_mu4=1e-3, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0, Umu4=0.0), "Scalar_SQR", "Sij"),
    # SM Z exchange through active-heavy mixing: c Nbar gamma^mu P_L nu Z_mu
    "neutral current": (dict(Umu4=1e-2, epsilon=0.0, gD=0.0), "NC_SQR", "Cij"),
}


def _production_cases():
    for portal in _PRODUCTION_PORTALS:
        for hnltype in ("dirac", "majorana"):
            for helicity, h in (("conserving", -1), ("flipping", +1)):
                yield pytest.param(portal, hnltype, helicity, h, id=f"{portal}-{hnltype}-{helicity}")


@pytest.mark.parametrize("portal, hnltype, helicity, h", list(_production_cases()))
def test_production_amplitudes_match_explicit_spinors(portal, hnltype, helicity, h):
    """nu_L f -> N(h) f on a point-like target, per HNL helicity, from first principles.

    This pins the Lagrangian the scattering side uses -- chirality AND normalisation:

        t Nbar sigma^{mu nu} P_L nu F_{mu nu}  (t = mu_tr/2),   d Nbar gamma^mu P_L nu Z'_mu,   s Nbar P_L nu h'

    with the HNL helicity defined in the CM frame. The decay code must use the hermitian
    conjugates of these (tests/test_decays.py checks that it does), so production and decay
    of the same HNL share one coupling.
    """
    import copy

    from DarkNews import amplitudes as amps
    from DarkNews import const

    from . import spinor_reference as sr

    model_kwargs, diagram, nu_attr = _PRODUCTION_PORTALS[portal]
    M, mN = 0.938, 0.25
    model = dn.model.ThreePortalModel(m4=mN, HNLtype=hnltype, **model_kwargs)
    proc = copy.copy(
        dn.UpscatteringProcess(
            nu_projectile=dn.pdg.numu,
            nu_upscattered=model.neutrino4,
            nuclear_target=dn.detector.NuclearTarget("H1"),
            scattering_regime="p-el",
            TheoryModel=model,
            helicity=helicity,
        )
    )
    hadron_coupling = const.eQED if portal == "dipole" else 0.3
    proc.target = _point_target(M, 0.3)
    mediator_mass = {"dipole": 0.0, "vector": proc.mzprime, "scalar": proc.mhprime, "neutral current": const.MZBOSON}[portal]
    spinor_portal = "vector" if portal == "neutral current" else portal

    rng = np.random.default_rng(20261202)
    worst = 0.0
    for _ in range(8):
        Enu = rng.uniform(1.0, 5.0)
        s = M * M + 2 * M * Enu
        E1, E3 = (s - M * M) / (2 * np.sqrt(s)), (s + mN**2 - M * M) / (2 * np.sqrt(s))
        p3 = np.sqrt(E3**2 - mN**2)
        Q2 = rng.uniform(1.05 * (2 * E1 * (E3 - p3) - mN**2), 0.95 * (2 * E1 * (E3 + p3) - mN**2))
        u = 2 * M * M + mN**2 - s + Q2
        got = float(np.ravel(amps.upscattering_dxsec_dQ2([np.array([s]), np.array([-Q2]), np.array([u])], proc, diagrams=[diagram]))[0])
        expected = sr.upscattering_dsigma_dQ2(spinor_portal, getattr(proc, nu_attr), hadron_coupling, mediator_mass, Enu, M, mN, Q2, h) * const.invGeV2_to_cm2
        worst = max(worst, abs(got / expected - 1.0))
    assert worst < 1e-9, f"{portal} ({hnltype}, {helicity}): DarkNews and the explicit-spinor cross section differ by up to {worst:.2e}"


# ---------------------------------------------------------------------------------------
# The neutral-current family: Z, Z' through kinetic mixing, Z' through mass mixing
# ---------------------------------------------------------------------------------------
_NC_FORM_FACTORS = dict(F1_EM=0.9, F2_EM=1.6, F1_NC=0.4, F2_NC=1.1, F3_NC=0.63)
_CHAD, _VHAD, _CPRIMEHAD = 0.3, 0.2, 0.15


class _FormFactorTarget:
    """Target with constant, mutually different EM-like and NC-like form factors.

    The Z couples to the NC-like set. The Z' couples to the EM-like set with coupling `kinetic` and
    to the NC-like set, which has an axial term, with coupling `mass`.
    """

    def __init__(self, mass, kinetic, mass_mixing):
        self.mass = mass
        self.kinetic, self.mass_mixing = kinetic, mass_mixing

    def currents(self, Q2):
        ff = _NC_FORM_FACTORS
        em = np.array([ff["F1_EM"], ff["F2_EM"], 0.0, 0.0])
        nc = np.array([ff["F1_NC"], ff["F2_NC"], ff["F3_NC"], 0.0])
        return {"Z": tuple(_CHAD * nc), "Zprime": tuple(self.kinetic * em + self.mass_mixing * nc), "scalar": (0.0, 0.0), "photon": (0.0, 0.0)}


_NC_DIAGRAM_SETS = {
    # name: (diagrams, Z' coupling to the EM-like current, Z' coupling to the NC-like current)
    "Z": (["NC_SQR"], _VHAD, _CPRIMEHAD),
    "Z' vector": (["KinMix_SQR"], _VHAD, 0.0),
    "Z' vector and axial": (["KinMix_SQR"], _VHAD, _CPRIMEHAD),
    "Z + Z' vector": (["NC_SQR", "KinMix_SQR", "KinMix_NC_inter"], _VHAD, 0.0),
    "Z + Z' axial": (["NC_SQR", "KinMix_SQR", "KinMix_NC_inter"], 0.0, _CPRIMEHAD),
    "all three": (["NC_SQR", "KinMix_SQR", "KinMix_NC_inter"], _VHAD, _CPRIMEHAD),
}


@pytest.mark.parametrize("diagram_set", list(_NC_DIAGRAM_SETS))
@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("projectile", ["numu", "numubar"])
@pytest.mark.parametrize("helicity, h", [("conserving", -1), ("flipping", +1)])
def test_neutral_current_family_matches_explicit_spinors(diagram_set, hnltype, projectile, helicity, h):
    """Z exchange, Z' exchange with vector and axial couplings, and their interference, per helicity.

    The target carries Pauli (F2) and axial (F3) form factors, different for the two currents, so
    every structure is exercised. For an antineutrino the cross section DarkNews labels
    "conserving" is the one for an antiparticle of helicity +1, hence the flipped h.
    """
    import copy

    from DarkNews import amplitudes as amps
    from DarkNews import const

    from . import spinor_reference as sr

    diagrams, kinetic, mass_mixing = _NC_DIAGRAM_SETS[diagram_set]
    anti = projectile == "numubar"
    M, mN = 0.938, 0.25
    # a light Z', where the longitudinal term is large, and complex couplings of the neutral leptons
    model = dn.model.ThreePortalModel(m4=mN, HNLtype=hnltype, epsilon=1e-3, Umu4=1e-3, mzprime=0.1)
    proc = copy.copy(
        dn.UpscatteringProcess(
            nu_projectile=getattr(dn.pdg, projectile),
            nu_upscattered=model.neutrino4,
            nuclear_target=dn.detector.NuclearTarget("H1"),
            scattering_regime="p-el",
            TheoryModel=model,
            helicity=helicity,
        )
    )
    proc.target = _FormFactorTarget(M, kinetic, mass_mixing)
    proc.Cij, proc.Vij = proc.Cij * np.exp(0.4j), proc.Vij * np.exp(-1.1j)

    terms = []
    if "NC_SQR" in diagrams:
        terms.append((proc.Cij, const.MZBOSON, _CHAD, "NC"))
    if "KinMix_SQR" in diagrams:
        # the Z' keeps the q_mu q_nu / M^2 term of its propagator, which the axial coupling feeds
        terms.append((proc.Vij, proc.mzprime, kinetic, "EM", True))
        terms.append((proc.Vij, proc.mzprime, mass_mixing, "NC", True))

    rng = np.random.default_rng(20261202)
    worst = 0.0
    for _ in range(5):
        Enu = rng.uniform(1.0, 4.0)
        s = M * M + 2 * M * Enu
        E1, E3 = (s - M * M) / (2 * np.sqrt(s)), (s + mN**2 - M * M) / (2 * np.sqrt(s))
        p3 = np.sqrt(E3**2 - mN**2)
        Q2 = rng.uniform(1.1 * (2 * E1 * (E3 - p3) - mN**2), 0.9 * (2 * E1 * (E3 + p3) - mN**2))
        every = amps.upscattering_dxsec_dQ2([np.array([s]), np.array([-Q2]), np.array([2 * M * M + mN**2 - s + Q2])], proc, diagrams=["all"])
        got = sum(float(np.ravel(every[d])[0]) for d in diagrams)
        expected = sr.upscattering_vector_sum(terms, _NC_FORM_FACTORS, Enu, M, mN, Q2, -h if anti else h, antineutrino=anti) * const.invGeV2_to_cm2
        worst = max(worst, abs(got / expected - 1.0))
    assert worst < 1e-9, f"{diagram_set} ({hnltype}, {projectile}, {helicity}): DarkNews / explicit spinors - 1 = {worst:.2e}"


def test_majorana_and_dirac_hnls_are_produced_at_the_same_rate():
    """A left-handed beam cannot tell a Majorana HNL from a Dirac one: every diagram must agree."""
    full = dict(m4=0.200, epsilon=1e-3, epsilonZ=1e-3, Umu4=1e-3, s_mu4=1e-3, theta=1e-3, mu_tr_mu4=2e-6, mzprime=1.25, mhprime=1.25)
    worst = {}
    for regime in ("coherent", "p-el", "n-el"):
        for helicity in ("conserving", "flipping"):
            out = {}
            for hnltype in ("dirac", "majorana"):
                model = dn.model.ThreePortalModel(HNLtype=hnltype, **full)
                proc = dn.UpscatteringProcess(
                    nu_projectile=dn.pdg.numu,
                    nu_upscattered=model.neutrino4,
                    nuclear_target=dn.detector.NuclearTarget("C12"),
                    scattering_regime=regime,
                    TheoryModel=model,
                    helicity=helicity,
                )
                Enu = 2.0
                from DarkNews import phase_space

                lo, hi = phase_space.upscattering_Q2min(Enu, proc.m_ups, proc.MA), phase_space.upscattering_Q2max(Enu, proc.m_ups, proc.MA)
                out[hnltype] = proc.diff_xsec_Q2(Enu, np.geomspace(1.2 * lo, 0.8 * hi, 4), diagrams=["all"])
            for diagram, dirac in out["dirac"].items():
                dirac, majorana = np.asarray(dirac, float), np.asarray(out["majorana"][diagram], float)
                scale = np.abs(out["dirac"]["total"]) + np.abs(dirac)
                worst[diagram] = max(worst.get(diagram, 0.0), float(np.max(np.abs(majorana - dirac) / np.where(scale > 0, scale, 1.0))))
    offenders = {k: v for k, v in worst.items() if v > 1e-9}
    assert not offenders, f"Majorana and Dirac production differ: {offenders}"


# ---------------------------------------------------------------------------------------
# Neutrinos versus antineutrinos
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("projectile", ["numu", "numubar"])
@pytest.mark.parametrize("helicity, h_label", [("conserving", -1), ("flipping", +1)])
def test_all_portals_together_match_explicit_spinors_for_both_projectiles(projectile, helicity, h_label):
    """Z, Z', scalar, and dipole exchange on a point-like target with vector, axial, scalar, and
    pseudoscalar couplings, all at once and with complex neutrino couplings.

    The reference builds the antineutrino amplitude from the Hermitian-conjugate operators and v
    spinors. DarkNews obtains it from the neutrino expressions by a set of sign changes, which this
    test pins: every interference term must come out right for both projectiles. The helicity
    label of DarkNews is the helicity of the N, and minus the helicity of the Nbar.
    """
    import copy

    from DarkNews import amplitudes as amps
    from DarkNews import const

    from . import spinor_reference as sr

    anti = projectile == "numubar"
    M, mN = 0.938, 0.25
    model = dn.model.ThreePortalModel(m4=mN, epsilon=1e-3, Umu4=1e-3, mzprime=0.4, s_mu4=1e-3, theta=1e-3, mhprime=0.3, mu_tr_mu4=1e-6)
    proc = copy.copy(
        dn.UpscatteringProcess(
            nu_projectile=getattr(dn.pdg, projectile),
            nu_upscattered=model.neutrino4,
            nuclear_target=dn.detector.NuclearTarget("H1"),
            scattering_regime="p-el",
            TheoryModel=model,
            helicity=helicity,
        )
    )
    # the Z' is given no axial coupling, so that its longitudinal term vanishes
    target = dict(cV=0.3, cA=0.17, dV=0.21, dA=0.0, dS=0.12, dP=0.09, charge=1.0)
    proc.target = amps.PointLikeTarget(M, **target)
    lepton = dict(c=40.0 * np.exp(0.3j), d=0.02 * np.exp(-0.8j), s=0.03 * np.exp(1.2j), t=0.05 * np.exp(0.5j))
    proc.Cij, proc.Vij, proc.Sij, proc.Tij = lepton["c"], lepton["d"], lepton["s"], lepton["t"]
    masses = dict(Z=const.MZBOSON, Zprime=proc.mzprime, scalar=proc.mhprime)

    rng = np.random.default_rng(20261213)
    worst = 0.0
    for _ in range(6):
        Enu = rng.uniform(1.0, 4.0)
        s = M * M + 2 * M * Enu
        E1, E3 = (s - M * M) / (2 * np.sqrt(s)), (s + mN**2 - M * M) / (2 * np.sqrt(s))
        p3 = np.sqrt(E3**2 - mN**2)
        Q2 = rng.uniform(1.1 * (2 * E1 * (E3 - p3) - mN**2), 0.9 * (2 * E1 * (E3 + p3) - mN**2))
        got = float(np.ravel(amps.upscattering_dxsec_dQ2([np.array([s]), np.array([-Q2]), np.array([2 * M * M + mN**2 - s + Q2])], proc))[0])
        h_physical = -h_label if anti else h_label
        expected = sr.upscattering_all_portals(lepton, target, masses, Enu, M, mN, Q2, h_physical, antineutrino=anti, e=const.eQED) * const.invGeV2_to_cm2
        worst = max(worst, abs(got / expected - 1.0))
    assert worst < 1e-9, f"all portals ({projectile}, {helicity}): DarkNews / explicit spinors - 1 = {worst:.2e}"


# ---------------------------------------------------------------------------------------
# The limits of Q2
# ---------------------------------------------------------------------------------------
def _exact_q2_limits(Enu, mN, M):
    """Q2 at theta = 0 and pi from the CM-frame definition, in 60-digit arithmetic."""
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    Enu, mN, M = Decimal(Enu), Decimal(mN), Decimal(M)
    s = 2 * Enu * M + M**2
    E1, E3 = (s - M**2) / (2 * s.sqrt()), (s + mN**2 - M**2) / (2 * s.sqrt())
    p3 = (E3**2 - mN**2).sqrt()
    return float(2 * E1 * (E3 - p3) - mN**2), float(2 * E1 * (E3 + p3) - mN**2)


@pytest.mark.parametrize("M", [0.000511, 0.938, 11.2, 37.2])
@pytest.mark.parametrize("mN", [1e-3, 0.05, 0.42, 1.0])
def test_q2_limits_are_the_forward_and_backward_scattering_points(M, mN):
    """Q2min is a difference that cancels to order mN^4 M^2 / s^2. The limits must keep their digits anyway.

    The closed form of version 1.0 lost them: it was off by 74% for a 1 MeV HNL on argon at
    threshold, and by 1e-8 at high energy. The grid goes from 0.1% above threshold to 10^6 times it.
    """
    threshold = mN + mN**2 / (2 * M)
    energies = threshold * np.array([1.001, 1.01, 1.5, 10.0, 1e3, 1e6])
    exact = np.array([_exact_q2_limits(float(E), mN, M) for E in energies])

    q2min = phase_space.upscattering_Q2min(energies, mN, M)
    q2max = phase_space.upscattering_Q2max(energies, mN, M)
    assert q2min.shape == energies.shape
    np.testing.assert_allclose(q2min, exact[:, 0], rtol=1e-9)
    np.testing.assert_allclose(q2max, exact[:, 1], rtol=1e-9)
    # numbers in, numbers out, with the same values
    assert phase_space.upscattering_Q2min(float(energies[2]), mN, M) == q2min[2]
    assert np.ndim(phase_space.upscattering_Q2min(float(energies[2]), mN, M)) == 0
    np.testing.assert_array_equal(phase_space.upscattering_Q2min_of_s(2 * energies * M + M**2, mN, M), q2min)


def test_amplitudes_and_phase_space_share_the_q2_limit(monkeypatch):
    """The scattering angle in the amplitudes is measured from the same Q2min that bounds the integration.

    At Q2 = Q2min the HNL goes forward and the half-angle sine vanishes exactly, so the cross section
    there is finite and positive, and the amplitudes obtain Q2min from phase_space.
    """
    calls = []
    original = phase_space.upscattering_Q2min_of_s
    monkeypatch.setattr(phase_space, "upscattering_Q2min_of_s", lambda s, mN, M: calls.append(1) or original(s, mN, M))

    model = dn.model.ThreePortalModel(**CASES["vector_heavy"])
    proc = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("C12"),
        scattering_regime="coherent",
        TheoryModel=model,
        helicity="conserving",
    )
    M, mN = proc.target.mass, proc.m_ups
    Enu = np.array([0.5, 5.0, 500.0])
    s = M**2 + 2 * M * Enu
    t = -phase_space.upscattering_Q2min(Enu, mN, M)
    n_before = len(calls)
    value = dn.amplitudes.upscattering_dxsec_dQ2([s, t, 2 * M**2 + mN**2 - s - t], proc)
    assert len(calls) == n_before + 1
    assert np.all(np.isfinite(value)) and np.all(value > 0)
    # one ulp inside the boundary changes nothing: the angle is not clipped from a negative value
    inside = dn.amplitudes.upscattering_dxsec_dQ2([s, t * (1 + 1e-12), 2 * M**2 + mN**2 - s - t * (1 + 1e-12)], proc)
    np.testing.assert_allclose(inside, value, rtol=1e-6)
