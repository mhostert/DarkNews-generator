"""Regenerate the golden reference values used by tests/test_amplitudes.py.

Run from the repository root:  python tests/data/generate_amplitude_references.py

Only run this when a change is INTENDED to move the amplitudes, and review the
resulting diff: every number that moves is a physics change that should be
explainable. The CASES/grid here must stay in sync with test_amplitudes.py.

Deterministic: evaluates dsigma/dQ2 at fixed (s, t, u) rather than integrating, so
there is no sampling and no vegas adaptation to amplify floating-point differences.
"""

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import DarkNews as dn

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

REGIMES = ("coherent", "p-el", "n-el")
# nu and nubar differ by the sign of the parity-odd vector x axial interference.
PROJECTILES = ("numu", "numubar")
HELICITIES = ("conserving", "flipping")
TARGETS = ("C12", "Ar40")
ENERGIES = (0.5, 2.0, 20.0, 500.0, 1e5)
# fractions of the physical Q2 range, chosen to probe forward, mid and backward
Q2_FRACTIONS = (0.01, 0.25, 0.75, 0.99)

refs = {}
for case, kwargs in CASES.items():
    model = dn.model.ThreePortalModel(**kwargs)
    for target_name in TARGETS:
        target = dn.detector.NuclearTarget(target_name)
        for regime in REGIMES:
            for helicity in HELICITIES:
                for projectile in PROJECTILES:
                    proc = dn.UpscatteringProcess(
                        nu_projectile=getattr(dn.pdg, projectile),
                        nu_upscattered=model.neutrino4,
                        nuclear_target=target,
                        scattering_regime=regime,
                        TheoryModel=model,
                        helicity=helicity,
                    )
                    M = proc.target.mass
                    for Enu in ENERGIES:
                        if Enu < proc.Ethreshold:
                            continue
                        q2min = dn.phase_space.upscattering_Q2min(Enu, proc.m_ups, M)
                        q2max = dn.phase_space.upscattering_Q2max(Enu, proc.m_ups, M)
                        if not np.isfinite(q2min) or not np.isfinite(q2max) or q2max <= q2min:
                            continue
                        # geometric placement inside the physical range
                        Q2 = np.array([q2min * (q2max / q2min) ** f for f in Q2_FRACTIONS])
                        s = M**2 + 2 * Enu * M
                        t = -Q2
                        u = 2 * M**2 + proc.m_ups**2 - s - t
                        val = proc.diff_xsec_Q2(Enu, Q2, diagrams=["total"])
                        val = np.atleast_1d(np.asarray(val, dtype=float))
                        if not np.all(np.isfinite(val)) or np.all(val == 0):
                            continue
                        key = f"{case}|{target_name}|{regime}|{helicity}|{projectile}|{Enu:g}"
                        refs[key] = [float(v) for v in val]

# ---- DIS regime -----------------------------------------------------------------
# Uses a deterministic analytic toy PDF rather than a real grid set, so the DIS
# amplitudes get the same golden-value coverage without requiring a PDF download.
# The definition here MUST match _reference_toy_pdf() in test_amplitudes.py.
from DarkNews.integrands import dis_diff_xsec_total
from DarkNews.pdf import CallablePDF


def _reference_toy_pdf():
    def xf(pid, x, Q2):
        xa = np.asarray(x, dtype=float)
        if abs(pid) in (1, 2):
            return 0.3 * (1.0 - xa) ** 3
        return 0.05 * (1.0 - xa) ** 5

    return CallablePDF(xf)


DIS_ENERGIES = (50.0, 1000.0, 1e5)
DIS_XY = ((0.05, 0.2), (0.2, 0.5), (0.5, 0.8))

dis_refs = {}
toy = _reference_toy_pdf()
for case, kwargs in CASES.items():
    model = dn.model.ThreePortalModel(**kwargs)
    for helicity in HELICITIES:
        proc = dn.UpscatteringProcess(
            nu_projectile=dn.pdg.numu,
            nu_upscattered=model.neutrino4,
            nuclear_target=dn.detector.NuclearTarget("O16"),
            scattering_regime="DIS",
            TheoryModel=model,
            helicity=helicity,
            dis_pdf=toy,
        )
        for Enu in DIS_ENERGIES:
            xs = np.array([p[0] for p in DIS_XY])
            ys = np.array([p[1] for p in DIS_XY])
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                val = np.atleast_1d(np.asarray(dis_diff_xsec_total(np.full_like(xs, Enu), xs, ys, proc), dtype=float))
            if not np.all(np.isfinite(val)) or np.all(val == 0):
                continue
            dis_refs[f"{case}|{helicity}|{Enu:g}"] = [float(v) for v in val]

print(f"generated {len(refs)} elastic + {len(dis_refs)} DIS reference points")
with open(Path(__file__).parent / "amplitude_references.json", "w") as f:
    json.dump({"q2_fractions": list(Q2_FRACTIONS), "values": refs, "dis_xy": list(DIS_XY), "dis_values": dis_refs}, f, indent=1, sort_keys=True)
