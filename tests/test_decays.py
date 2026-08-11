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


# NOTE: an internal-consistency check that integrating dGamma/dcos(theta) reproduces
# the total width is NOT included here, because the relationship between the
# per-helicity differential functions and the helicity-summed totals is not uniform
# across channels: a naive helicity-average reproduces gamma(dirac) and both scalar
# channels, but is off by exactly 2 for gamma(majorana) and by ~278 for the vector
# channels. That may be a convention difference (what the `vertex` argument means, or
# whether the mediator branching is folded in) rather than a bug, but it was not
# resolved, so no assertion is made about it. Worth pinning down -- if it IS a
# convention mismatch it is the kind that silently propagates into event weights.
