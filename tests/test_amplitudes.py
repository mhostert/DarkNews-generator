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
set. Six of the eleven were dead until the mass_mixed and full_portal cases were added.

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

# Must stay in sync with generate_amplitude_references.py.
CASES = {
    "dipole": dict(name="dipole", m4=0.200, mu_tr_mu4=2e-6),
    "vector_heavy": dict(name="vector_h", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=1.25),
    "vector_light": dict(name="vector_l", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=0.03),
    "scalar_heavy": dict(name="scalar_h", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0),
    "scalar_light": dict(name="scalar_l", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=0.03, epsilon=0.0, gD=0.0),
    "generic": dict(name="generic", m4=0.200, d_mu4=1e-3, c_mu4=1e-3, s_mu4=1e-3, mzprime=1.25, mhprime=1.25),
    # Z-Z' MASS mixing: the only way to reach MassMix_SQR / MassMix_NC_inter /
    # KinMix_MassMix_inter, which epsilonZ = 0 leaves identically zero.
    "mass_mixed": dict(name="mass_mixed", m4=0.200, epsilon=1e-3, epsilonZ=1e-3, Umu4=1e-3, mzprime=1.25),
    # every portal on at once -- the scalar interference terms (Scalar_NC_inter,
    # Scalar_KinMix_inter, Scalar_MassMix_inter) need a scalar coupling AND a
    # vector/NC partner simultaneously, which the scalar-only cases above switch off.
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


def _evaluate(case, target_name, regime, helicity, projectile, Enu, q2_fractions):
    """Recompute one reference point. Returns None if the point is not physical."""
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
    q2min = dn.phase_space.upscattering_Q2min(Enu, proc.m_ups, M)
    q2max = dn.phase_space.upscattering_Q2max(Enu, proc.m_ups, M)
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
    "MassMix_SQR",
    "Scalar_SQR",
    "KinMix_NC_inter",
    "MassMix_NC_inter",
    "KinMix_MassMix_inter",
    "Scalar_NC_inter",
    "Scalar_KinMix_inter",
    "Scalar_MassMix_inter",
)


def test_every_diagram_is_exercised():
    """Each implemented diagram must be non-zero for at least one reference case.

    A regression net that never evaluates a diagram cannot detect a bug in it. Six of
    these were dead before the mass_mixed and full_portal cases were added: the
    MassMix terms need epsilonZ != 0, and the Scalar interference terms need a scalar
    coupling and a vector/NC partner switched on simultaneously.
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
        allowed = RTOL * np.abs(expected_arr) + FLOOR * (np.abs(expected_arr) + partner)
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
class _PointTarget:
    """A point-like, unit-charge spin-1/2 target: no form factors, nothing to hide behind."""

    Z = 1
    is_nucleus, is_nucleon, is_proton, is_neutron = False, True, True, False

    def __init__(self, mass):
        self.mass = mass

    def F1_EM(self, Q2):
        return 1.0

    def F2_EM(self, Q2):
        return 0.0

    def F1_NC(self, Q2):
        return 1.0

    def F2_NC(self, Q2):
        return 0.0

    def F3_NC(self, Q2):
        return 0.0


_PRODUCTION_PORTALS = {
    # portal: (model kwargs, diagram, attribute holding the neutrino coupling, hadronic coupling attribute)
    "dipole": (dict(mu_tr_mu4=1e-6, epsilon=0.0, gD=0.0, Umu4=0.0), "TMM_SQR", "Tij", None),
    "vector": (dict(epsilon=1e-3, Umu4=1e-3, gD=1.0, mzprime=1.25), "KinMix_SQR", "Vij", "Vhad"),
    "scalar": (dict(s_mu4=1e-3, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0, Umu4=0.0), "Scalar_SQR", "Sij", "Shad"),
    # SM Z exchange through active-heavy mixing: c Nbar gamma^mu P_L nu Z_mu
    "neutral current": (dict(Umu4=1e-2, epsilon=0.0, gD=0.0), "NC_SQR", "Cij", "Chad"),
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

    model_kwargs, diagram, nu_attr, had_attr = _PRODUCTION_PORTALS[portal]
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
    proc.target = _PointTarget(M)
    hadron_coupling = const.eQED
    if had_attr is not None:
        hadron_coupling = 0.3
        setattr(proc, had_attr, hadron_coupling)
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


class _FormFactorTarget:
    """Point-like target with constant, mutually different EM and NC form factors."""

    Z = 1
    is_nucleus, is_nucleon, is_proton, is_neutron = False, True, True, False

    def __init__(self, mass):
        self.mass = mass


for _name, _value in _NC_FORM_FACTORS.items():
    setattr(_FormFactorTarget, _name, (lambda value: (lambda self, Q2: value))(_value))

_NC_DIAGRAM_SETS = {
    "Z": ["NC_SQR"],
    "Z' mass mixing": ["MassMix_SQR"],
    "Z + Z' kinetic": ["NC_SQR", "KinMix_SQR", "KinMix_NC_inter"],
    "Z + Z' mass": ["NC_SQR", "MassMix_SQR", "MassMix_NC_inter"],
    "Z' kinetic + Z' mass": ["KinMix_SQR", "MassMix_SQR", "KinMix_MassMix_inter"],
    "all three": ["NC_SQR", "KinMix_SQR", "KinMix_NC_inter", "MassMix_SQR", "MassMix_NC_inter", "KinMix_MassMix_inter"],
}


@pytest.mark.parametrize("diagram_set", list(_NC_DIAGRAM_SETS))
@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("projectile", ["numu", "numubar"])
@pytest.mark.parametrize("helicity, h", [("conserving", -1), ("flipping", +1)])
def test_neutral_current_family_matches_explicit_spinors(diagram_set, hnltype, projectile, helicity, h):
    """Z exchange, the two kinds of Z' exchange and all their interference, per helicity.

    Three errors lived here, all invisible to golden values:

    * for a MAJORANA HNL the five terms built on the hadronic neutral-current vertex had
      their own expressions, in which the helicity-flipping piece equalled the Dirac
      helicity-conserving one. Summing the two helicity cases counted Z-mediated
      upscattering twice (2.000 x for coherent scattering). A nu_L beam produces Majorana
      and Dirac HNLs at the same rate, so the terms are now defined once;
    * the kinetic-mixing x mass-mixing interference carried the Z lepton coupling Cij in
      place of a Z' coupling Vij, a constant factor Cij/Vij;
    * the Z x mass-mixing interference mixed the EM and NC form factors.

    The target carries Pauli (F2) and axial (F3) form factors, different for the EM and NC
    currents, so every structure is exercised. For an antineutrino the cross section DarkNews
    labels "conserving" is the one for an antiparticle of helicity +1, hence the flipped h.
    """
    import copy

    from DarkNews import amplitudes as amps
    from DarkNews import const

    from . import spinor_reference as sr

    diagrams = _NC_DIAGRAM_SETS[diagram_set]
    anti = projectile == "numubar"
    M, mN = 0.938, 0.25
    model = dn.model.ThreePortalModel(m4=mN, HNLtype=hnltype, epsilon=1e-3, epsilonZ=1e-3, Umu4=1e-3, mzprime=1.25)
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
    proc.target = _FormFactorTarget(M)
    proc.Chad, proc.Vhad, proc.Cprimehad = 0.3, 0.2, 0.15

    terms = []
    if any(d.startswith("NC") or d.endswith("NC_inter") for d in diagrams):
        terms.append((proc.Cij, const.MZBOSON, proc.Chad, "NC"))
    if any("KinMix" in d for d in diagrams):
        terms.append((proc.Vij, proc.mzprime, proc.Vhad, "EM"))
    if any("MassMix" in d for d in diagrams):
        terms.append((proc.Vij, proc.mzprime, proc.Cprimehad, "NC"))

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
