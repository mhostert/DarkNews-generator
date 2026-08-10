#!/usr/bin/env python3
"""Platform-independent regression test for the scattering amplitudes.

Why this exists
---------------
The physics regression tests in test_physics.py pin Monte-Carlo *integrals* --
seeded event rates -- to 16 significant digits. That cannot hold across machines.
The fixtures use neval=100, whose seed-to-seed spread is about 10% (1 sigma), so the
stored value is one draw from a wide distribution: a 1-ulp difference in libm's exp()
on another platform reshuffles which samples land where, vegas adapts its grid
differently, and the answer moves by orders of magnitude more than the 1e-3 tolerance.
That is why those tests are gated to a single macOS version -- which in practice
disables all physics regression coverage everywhere else, including CI.

This module tests the same physics without the integrator. It evaluates
dsigma/dQ2 at FIXED points in (Enu, Q2), so there is no sampling and no vegas
adaptation to amplify anything. The only platform freedom left is 1-2 ulp in the
exp/sqrt inside the form factors, i.e. ~1e-15 relative -- so the tolerance below is
still around five orders of magnitude tighter than the integral-based tests, while
being reproducible anywhere.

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

# Must stay in sync with generate_amplitude_references.py.
CASES = {
    "dipole": dict(name="dipole", m4=0.200, mu_tr_mu4=2e-6),
    "vector_heavy": dict(name="vector_h", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=1.25),
    "vector_light": dict(name="vector_l", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=0.03),
    "scalar_heavy": dict(name="scalar_h", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0),
    "scalar_light": dict(name="scalar_l", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=0.03, epsilon=0.0, gD=0.0),
    "generic": dict(name="generic", m4=0.200, d_mu4=1e-3, c_mu4=1e-3, s_mu4=1e-3, mzprime=1.25, mhprime=1.25),
}


def _load_references():
    if not REFERENCE_FILE.exists():
        pytest.skip(f"{REFERENCE_FILE} is missing; regenerate it with tests/data/generate_amplitude_references.py")
    with open(REFERENCE_FILE) as f:
        return json.load(f)


def _evaluate(case, target_name, regime, helicity, Enu, q2_fractions):
    """Recompute one reference point. Returns None if the point is not physical."""
    model = dn.model.ThreePortalModel(**CASES[case])
    proc = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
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
        case, target_name, regime, helicity, energy = key.split("|")
        got = _evaluate(case, target_name, regime, helicity, float(energy), q2_fractions)
        if got is None:
            failures.append(f"{key}: point became unphysical (kinematic limits changed?)")
            continue
        expected_arr = np.asarray(expected, dtype=float)
        if got.shape != expected_arr.shape:
            failures.append(f"{key}: shape {got.shape} != reference {expected_arr.shape}")
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.abs(got / expected_arr - 1.0)
        worst = float(np.nanmax(rel))
        if not np.all(np.isfinite(got)):
            failures.append(f"{key}: produced non-finite values {got}")
        elif worst > RTOL:
            failures.append(f"{key}: max rel diff {worst:.3e} > {RTOL:.0e}\n    got      {got}\n    expected {expected_arr}")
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
    case, target_name, regime, helicity, energy = key.split("|")

    first = _evaluate(case, target_name, regime, helicity, float(energy), q2_fractions)
    second = _evaluate(case, target_name, regime, helicity, float(energy), q2_fractions)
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
        for helicity in ("conserving", "flipping"):
            errors.append(soft_assert(helicity in seen_helicities, f"no reference points for {helicity!r} helicity"))
        errors.append(soft_assert(len(references) > 100, f"reference set looks truncated: only {len(references)} points"))
