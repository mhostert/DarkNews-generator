"""Regenerate the golden reference values used by tests/test_decays.py.

Run from the repository root:  python tests/data/generate_decay_references.py

Only run this when a change is INTENDED to move the decay rates, and review the diff:
every number that moves is a physics change that should be explainable. The grids here
must stay in sync with test_decays.py.
"""

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from DarkNews import decay_rates as dr

# (m_parent, m_daughter, m_mediator) benchmarks: on-shell mediator, off-shell mediator,
# nearly-degenerate parent/daughter, and a massless daughter.
MASS_POINTS = (
    (0.500, 0.100, 0.030),
    (0.500, 0.100, 1.250),
    (0.500, 0.450, 0.030),
    (0.500, 0.000, 0.030),
    (1.500, 0.200, 0.300),
)
COSTHETAS = (-0.9, -0.3, 0.0, 0.3, 0.9)
HNL_TYPES = ("dirac", "majorana")
HELICITIES = (-1, +1)
VERTEX = 1e-3

refs = {}


def _store(key, value):
    # ravel: some entries stack both helicities, giving a 2-D array
    value = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if np.all(np.isfinite(value)) and not np.all(value == 0):
        refs[key] = [float(v) for v in value]


for mi, mj, mmed in MASS_POINTS:
    for hnltype in HNL_TYPES:
        # two-body radiative decay N_i -> N_j gamma (the single-photon channel)
        _store(
            f"diff_Ni_Nj_gamma|{mi:g}|{mj:g}|{hnltype}",
            [dr.diff_gamma_Ni_to_Nj_gamma(np.array(COSTHETAS), VERTEX, mi, mj, HNLtype=hnltype, h=h) for h in HELICITIES],
        )
        _store(f"total_Ni_Nj_gamma|{mi:g}|{mj:g}|{hnltype}", dr.gamma_Ni_to_Nj_gamma(VERTEX, mi, mj, HNLtype=hnltype))

        # two-body decays through an on/off-shell vector and scalar mediator
        for label, diff_fn, total_fn in (
            ("V", dr.diff_gamma_Ni_to_Nj_V, dr.gamma_Ni_to_Nj_V),
            ("S", dr.diff_gamma_Ni_to_Nj_S, dr.gamma_Ni_to_Nj_S),
        ):
            for h in HELICITIES:
                _store(
                    f"diff_Ni_Nj_{label}|{mi:g}|{mj:g}|{mmed:g}|{hnltype}|{h:+d}",
                    diff_fn(np.array(COSTHETAS), VERTEX, mi, mj, mmed, HNLtype=hnltype, h=h),
                )
            _store(f"total_Ni_Nj_{label}|{mi:g}|{mj:g}|{mmed:g}|{hnltype}", total_fn(VERTEX, mi, mj, mmed, HNLtype=hnltype))

# mediator decays to a lepton pair
for mmed in (0.030, 0.300, 1.250):
    for m_ell in (0.000511, 0.10566):
        _store(f"V_to_ell_ell|{mmed:g}|{m_ell:g}", dr.gamma_V_to_ell_ell(VERTEX, mmed, m_ell))
        _store(f"S_to_ell_ell|{mmed:g}|{m_ell:g}", dr.gamma_S_to_ell_ell(VERTEX, mmed, m_ell))

print(f"generated {len(refs)} decay reference entries")
with open(Path(__file__).parent / "decay_references.json", "w") as f:
    json.dump(
        {
            "mass_points": [list(p) for p in MASS_POINTS],
            "costhetas": list(COSTHETAS),
            "hnl_types": list(HNL_TYPES),
            "helicities": list(HELICITIES),
            "vertex": VERTEX,
            "values": refs,
        },
        f,
        indent=1,
        sort_keys=True,
    )
