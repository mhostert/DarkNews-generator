#!/usr/bin/env python3
"""The kernel-based matrix elements of version 1.1, against version 1.0 and against known results.

In version 1.1 the pasted expressions of amplitudes.py and decay_rates.py were replaced by the
kernels exported by mathematica/Upscattering.nb and mathematica/DecayRates.nb. This module is the
record that the port left the physics unchanged where it was meant to, and changed it only where
listed in CHANGELOG.md:

  * tests/legacy holds the unedited modules of version 1.0. Every squared and interference term is
    compared with them at random phase-space points, with a table of the terms that agree, the
    terms that change sign, and the terms that were rebuilt.
  * tests/data/amplitude_references_v1_0.json holds the golden values of version 1.0 on real
    targets. The cases that the corrections do not touch must still reproduce them.
  * The new pieces (nucleon currents, neutral-current normalization, electron targets,
    N -> nu nu nu) are checked against textbook formulas.
"""

import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import pytest

import DarkNews as dn
from DarkNews import amplitudes as amps
from DarkNews import const, decay_rates

from .legacy import amplitudes_v1_0, decay_rates_v1_0, phase_space_v1_0

REPO = Path(__file__).parent.parent
MATHEMATICA_OUTPUT = REPO / "mathematica" / "output"
needs_mathematica_output = pytest.mark.skipif(not MATHEMATICA_OUTPUT.exists(), reason="mathematica/output is not part of this installation")


# ---------------------------------------------------------------------------------------
# The generated files
# ---------------------------------------------------------------------------------------
@needs_mathematica_output
@pytest.mark.parametrize("name", ["upscattering_helicity_amplitudes.py", "decay_kernel.py"])
def test_package_kernels_are_the_notebook_output(name):
    """src/DarkNews/kernels holds copies of the notebook output. They must not drift apart."""
    packaged = (REPO / "src" / "DarkNews" / "kernels" / name).read_text()
    assert packaged == (MATHEMATICA_OUTPUT / name).read_text(), f"{name} differs from mathematica/output: evaluate the notebook and copy its output"


def _cm_point(rng, M, mN, Enu):
    s = M**2 + 2 * M * Enu
    rs = np.sqrt(s)
    E1, E3 = (s - M**2) / (2 * rs), (s + mN**2 - M**2) / (2 * rs)
    p3 = np.sqrt(E3**2 - mN**2)
    t = mN**2 - 2 * E1 * (E3 - p3 * rng.uniform(-1, 1))
    return s, t, 2 * M**2 + mN**2 - s - t


@needs_mathematica_output
def test_helicity_amplitudes_square_to_the_trace_kernel():
    """Two independent derivations: explicit spinors (the package) and Dirac traces (the notebook)."""
    spec = importlib.util.spec_from_file_location("upscattering_kernel", MATHEMATICA_OUTPUT / "upscattering_kernel.py")
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)

    rng = np.random.default_rng(20261212)
    worst = 0.0
    for _ in range(100):
        M, mN = rng.uniform(5e-4, 40), rng.uniform(0.01, 0.6)
        s, t, _ = _cm_point(rng, M, mN, (mN + mN**2 / 2 / M) * 1.05 + rng.uniform(0.01, 50))
        for h in (-1, 1):
            basis = amps._basis_amplitudes(s, t, M, mN, h)
            from_helicities = sum(np.outer(config, config) for config in np.array(basis, dtype=float))
            from_traces = np.array(trace.kernel(s, t, M, mN, h), dtype=float)
            worst = max(worst, np.max(np.abs(from_helicities - from_traces)) / np.max(np.abs(from_traces)))
    assert worst < 1e-8, f"helicity amplitudes and traces differ by {worst:.1e}"


# ---------------------------------------------------------------------------------------
# Upscattering, term by term, against version 1.0
# ---------------------------------------------------------------------------------------
# +1: unchanged. -1: sign corrected. Scalar exchange has the opposite sign to vector exchange, which
# version 1.0 did not carry. For antineutrinos the scalar form factor changes sign as well, and the
# two corrections cancel.
_UPSCATTERING_TERMS = {
    "NC_SQR": (+1, +1),
    "KinMix_SQR": (+1, +1),
    "TMM_SQR": (+1, +1),
    "Scalar_SQR": (+1, +1),
    "KinMix_NC_inter": (+1, +1),
    "Scalar_NC_inter": (-1, +1),
    "Scalar_KinMix_inter": (-1, +1),
}


@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("antineutrino", [False, True])
def test_upscattering_terms_match_version_1_0(hnltype, antineutrino):
    """The same couplings and form factors, fed to the old expressions and to the new kernels."""
    rng = np.random.default_rng(20261212)
    worst = {name: 0.0 for name in _UPSCATTERING_TERMS}
    for _ in range(150):
        M, mN = rng.uniform(0.5, 40), rng.uniform(0.01, 0.6)
        s, t, u = _cm_point(rng, M, mN, (mN + mN**2 / 2 / M) * 1.05 + 10 ** rng.uniform(-2, 2))
        ff = {name: rng.uniform(-1, 1) for name in ("F1_EM", "F2_EM", "F1_NC", "F2_NC", "F3_NC")}
        c = {name: rng.uniform(0.2, 1) for name in ("Chad", "Vhad", "Shad", "Cij", "Vij", "Sij", "Tij")}
        Z = 3
        model = types.SimpleNamespace(HNLtype=hnltype, has_vector_coupling=True, is_mass_mixed=False, has_TMM=True, has_scalar_coupling=True)
        common = dict(
            m_ups=mN,
            mzprime=rng.uniform(0.05, 2),
            mhprime=rng.uniform(0.05, 2),
            TheoryModel=model,
            h_upscattered=None,
            projectile_axial_sign=-1.0 if antineutrino else 1.0,
            Cji=c["Cij"],
            Vji=c["Vij"],
            Sji=c["Sij"],
            Cprimehad=0.0,
            **c,
        )
        old_target = types.SimpleNamespace(
            mass=M, Z=Z, is_nucleus=False, is_nucleon=True, **{name: (lambda value: lambda Q2: value)(value) for name, value in ff.items()}
        )
        new_target = types.SimpleNamespace(
            mass=M,
            currents=lambda Q2: {
                "Z": (c["Chad"] * ff["F1_NC"], c["Chad"] * ff["F2_NC"], c["Chad"] * ff["F3_NC"], 0.0),
                "Zprime": (c["Vhad"] * ff["F1_EM"], c["Vhad"] * ff["F2_EM"], 0.0, 0.0),
                "scalar": (c["Shad"] * ff["F1_EM"], 0.0),
                "photon": (Z * ff["F1_EM"], Z * ff["F2_EM"]),
            },
        )
        x = [s, np.array([t]), np.array([u])]
        old, new = {}, {}
        for h in (-1, 1):
            common["h_upscattered"] = h
            old[h] = amplitudes_v1_0.upscattering_dxsec_dQ2(x, types.SimpleNamespace(target=old_target, **common), diagrams=["all"])
            new[h] = amps.upscattering_dxsec_dQ2(x, types.SimpleNamespace(target=new_target, **common), diagrams=["all"])
        for name, signs in _UPSCATTERING_TERMS.items():
            # The suppressed helicity of the old expressions is a small remainder of large terms, so
            # we measure each helicity against the sum of the two.
            scale = sum(abs(float(np.ravel(old[h][name])[0])) for h in (-1, 1))
            for h in (-1, 1):
                difference = float(np.ravel(new[h][name])[0]) - signs[antineutrino] * float(np.ravel(old[h][name])[0])
                worst[name] = max(worst[name], abs(difference) / scale)
    # the tolerance is set by the round-off of the old expressions
    offenders = {name: value for name, value in worst.items() if value > 1e-6}
    assert not offenders, f"terms that moved with respect to version 1.0: {offenders}"


def test_scalar_cases_reproduce_the_golden_values_of_version_1_0():
    """Real targets, form factors, and couplings: the scalar-only models are untouched by the
    corrections of version 1.1 and must reproduce the stored cross sections in every regime."""
    from .test_amplitudes import _evaluate

    data = json.loads((Path(__file__).parent / "data" / "amplitude_references_v1_0.json").read_text())
    q2_fractions = data["q2_fractions"]
    checked, worst = 0, 0.0
    for key, expected in data["values"].items():
        case, target, regime, helicity, projectile, energy = key.split("|")
        if not case.startswith("scalar") or float(energy) > 20:
            continue
        # at the Q2 points of version 1.0, which used its own, less accurate limits
        got = _evaluate(case, target, regime, helicity, projectile, float(energy), q2_fractions, limits=phase_space_v1_0)
        worst = max(worst, float(np.max(np.abs(got / np.asarray(expected) - 1.0))))
        checked += 1
    assert checked > 50, "the reference file has no scalar cases"
    assert worst < 1e-6, f"scalar upscattering moved by {worst:.1e} with respect to version 1.0"


def test_only_documented_regimes_move_with_respect_to_version_1_0():
    """Light dark photon on real targets, at forward angles, where the rate is. Coherent and
    proton-elastic scattering are dominated by Z' exchange. They must reproduce version 1.0 up to
    the one intended change of normalization, the charge in e * epsilon (alpha(0) in place of the
    tree-level g^2 s_W^2 / 4 pi of the on-shell scheme of 1.0, a factor 0.9628 in the rate), and up
    to the Z-Z' interference, whose sign was corrected (0.1% and below). At backward angles Z
    exchange is comparable and the cross section moves by O(1). Neutron-elastic scattering is new:
    the Z' couples to the magnetic moment of the neutron."""
    from .test_amplitudes import _evaluate

    data = json.loads((Path(__file__).parent / "data" / "amplitude_references_v1_0.json").read_text())
    q2_fractions = data["q2_fractions"]
    worst = {"coherent": 0.0, "p-el": 0.0}
    neutron_ratios = []
    # version 1.0: e_tree = g sin(theta_W) with g from (G_F, m_W) and the on-shell sin^2(theta_W) = 0.22343
    e_v1_0 = np.sqrt(8 * const.Gf * const.m_W**2 / np.sqrt(2) * 0.22343)
    charge_ratio = (const.eQED / e_v1_0) ** 2
    assert charge_ratio == pytest.approx(0.9628, abs=2e-4)
    for key, expected in data["values"].items():
        case, target, regime, helicity, projectile, energy = key.split("|")
        if case != "vector_light" or helicity != "conserving" or float(energy) > 20:
            continue
        got = _evaluate(case, target, regime, helicity, projectile, float(energy), q2_fractions)
        ratio = got / (charge_ratio * np.asarray(expected))
        if regime == "n-el":
            neutron_ratios.append(float(ratio[0]))
        else:
            worst[regime] = max(worst[regime], abs(float(ratio[0]) - 1.0))
    assert worst["coherent"] < 1e-3 and worst["p-el"] < 1e-3, f"light dark photon moved by {worst}"
    assert min(neutron_ratios) > 100, "the neutron should now scatter through its magnetic moment"


# ---------------------------------------------------------------------------------------
# Three-body decays, term by term, against version 1.0
# ---------------------------------------------------------------------------------------
# "same": unchanged. "flip": sign change, since Cih and Dih are now the coefficients of the Lagrangian
# with the same sign convention as the mixing in the W diagram. "rebuilt": the term of version 1.0
# was incomplete (scalar chirality in the W-scalar interference, lepton-number-violating W diagram,
# Majorana dipole decay to a massive daughter) and was never reachable or was pinned as approximate.
_DECAY_TERMS = {
    # name: (dirac, majorana with a massless daughter, majorana with a massive daughter)
    "NC_SQR": ("same", "same", "same"),
    "KinMix_SQR": ("same", "same", "same"),
    "Scalar_SQR": ("same", "same", "same"),
    "KinMix_NC_inter": ("same", "same", "same"),
    "Scalar_NC_inter": ("same", "same", "same"),
    "KinMix_Scalar_inter": ("same", "same", "same"),
    "TMM_SQR": ("same", "same", "rebuilt"),
    "CC_SQR": ("same", "rebuilt", "rebuilt"),
    "CC_NC_inter": ("flip", "rebuilt", "rebuilt"),
    "CC_KinMix_inter": ("flip", "rebuilt", "rebuilt"),
    "CC_Scalar_inter": ("rebuilt", "rebuilt", "rebuilt"),
}


@pytest.mark.parametrize("hnltype", ["dirac", "majorana"])
@pytest.mark.parametrize("massless_daughter", [True, False])
def test_decay_terms_match_version_1_0(hnltype, massless_daughter, monkeypatch):
    # version 1.0 dropped the q_mu q_nu / M^2 term of the Z' propagator
    monkeypatch.setattr(decay_rates, "LONGITUDINAL_ZPRIME", False)
    rng = np.random.default_rng(20261212)
    column = 0 if hnltype == "dirac" else (1 if massless_daughter else 2)
    worst = {name: 0.0 for name in _DECAY_TERMS}
    for _ in range(100):
        m1, m2 = rng.uniform(0.3, 3), rng.uniform(0.0005, 0.12)
        m3 = m2 if rng.uniform() < 0.5 else rng.uniform(0.0005, 0.12)
        m4 = 0.0 if massless_daughter else rng.uniform(0.01, 0.5) * (m1 - m2 - m3)
        m23 = rng.uniform(m2 + m3, m1 - m4)
        t = m23**2
        E2, E4 = (t - m3**2 + m2**2) / 2 / m23, (m1**2 - t - m4**2) / 2 / m23
        P2, P4 = np.sqrt(max(E2**2 - m2**2, 0)), np.sqrt(max(E4**2 - m4**2, 0))
        u = rng.uniform((E2 + E4) ** 2 - (P2 + P4) ** 2, (E2 + E4) ** 2 - (P2 - P4) ** 2)
        PS = [np.array([x]) for x in (t, u, m1**2 + m2**2 + m3**2 + m4**2 - t - u, rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi))]
        model = types.SimpleNamespace(has_vector_coupling=True, has_scalar_coupling=True, has_TMM=True)
        c = dict(Cih=rng.uniform(0.2, 1), Dih=rng.uniform(0.2, 1), Sih=rng.uniform(0.2, 1), Tih=rng.uniform(0.2, 1))
        mixing = rng.uniform(0.2, 1)
        case = types.SimpleNamespace(
            m_parent=m1,
            mm=m2,
            mp=m3,
            m_daughter=m4,
            CC_mixing1=mixing,
            CC_mixing2=-mixing,
            Cv=rng.uniform(-1, 1),
            Ca=rng.uniform(-1, 1),
            Dv=rng.uniform(-1, 1),
            Da=rng.uniform(-1, 1),
            Ds=rng.uniform(-1, 1),
            Dp=0.0,
            h_parent=int(rng.choice([-1, 1])),
            mzprime=rng.uniform(3.5, 6),
            mhprime=rng.uniform(3.5, 6),
            HNLtype=hnltype,
            TheoryModel=model,
            daughter_states=[dict(c=c["Cih"], d=c["Dih"], s=c["Sih"], t=c["Tih"], cc_lnc=mixing, cc_lnv=mixing)],
            **c,
        )
        old = decay_rates_v1_0.diff_gamma_Ni_to_Nj_ell_ell(PS, case, diagrams=["all"])
        new = decay_rates.diff_gamma_Ni_to_Nj_ell_ell(PS, case, diagrams=["all"])
        assert abs(float(decay_rates.diff_gamma_Ni_to_Nj_ell_ell(PS, case)[0]) / float(new["total"][0]) - 1) < 1e-10, (
            "the fast total differs from the sum of terms"
        )
        for name, status in _DECAY_TERMS.items():
            if status[column] == "rebuilt":
                continue
            ratio = float(np.ravel(new[name])[0] / np.ravel(old[name])[0])
            worst[name] = max(worst[name], abs(ratio - (1 if status[column] == "same" else -1)))
    offenders = {name: value for name, value in worst.items() if value > 1e-7}
    assert not offenders, f"decay terms that moved with respect to version 1.0: {offenders}"


# ---------------------------------------------------------------------------------------
# Nucleon currents and the normalization of the neutral current
# ---------------------------------------------------------------------------------------
def _process(model, regime, projectile=None, target="C12", helicity="conserving"):
    return dn.UpscatteringProcess(
        nu_projectile=projectile or dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget(target),
        scattering_regime=regime,
        TheoryModel=model,
        helicity=helicity,
    )


# Textbook inputs, written here independently of nuclear_tools: anomalous magnetic moments, the
# axial charge, and the dipole form factor with M_V = 0.843 GeV.
_KAPPA_P, _KAPPA_N, _G_AXIAL = 1.792, -1.913, 1.26


def _dipole(Q2):
    return (1 + Q2 / 0.843**2) ** -2


@pytest.mark.parametrize("regime, tau3", [("p-el", +1), ("n-el", -1)])
def test_nucleon_currents_carry_the_charges_and_moments_of_the_nucleon(regime, tau3):
    """The currents of the Z and of the photon on a nucleon, against textbook numbers.

    At Q2 = 0 the Z current must have the weak charge, F1 = tau3 (1/2 - s_W^2) - s_W^2, the weak
    magnetism, F2 = tau3 (1/2 - s_W^2) (kappa_p - kappa_n) - s_W^2 (kappa_p + kappa_n), and the axial
    charge tau3 g_A / 2 with its pion pole, all times g / 2 c_W and nothing else. The photon current must reproduce the
    Sachs form factors, G_E = D or 0 and G_M = mu D.
    """
    model = dn.model.ThreePortalModel(m4=0.1, Umu4=1e-2, epsilon=0.0, gD=0.0)
    proc = _process(model, regime)
    weak, s2w = const.gZ / 2, const.s2w

    F1, F2, GA, GP = (np.ravel(x)[0] / weak for x in amps.target_currents(proc, np.array([0.0]))["Z"])
    assert abs(F1 - (tau3 * (0.5 - s2w) - s2w)) < 1e-12
    assert abs(F2 - (tau3 * (0.5 - s2w) * (_KAPPA_P - _KAPPA_N) - s2w * (_KAPPA_P + _KAPPA_N))) < 1e-12
    assert abs(GA - tau3 * _G_AXIAL / 2) < 1e-12
    # pion-pole dominance: the divergence of the axial current vanishes in the chiral limit
    assert abs(GP / GA - 2 * const.m_proton**2 / const.m_charged_pion**2) < 1e-12

    Q2 = np.geomspace(1e-3, 3.0, 20)
    tau = Q2 / (4 * const.m_proton**2)
    F1, F2 = amps.target_currents(proc, Q2)["photon"]
    charge, moment = (1.0, 1 + _KAPPA_P) if tau3 > 0 else (0.0, _KAPPA_N)
    assert np.allclose(F1 - tau * F2, charge * _dipole(Q2), rtol=1e-12, atol=1e-15), "electric Sachs form factor"
    assert np.allclose(F1 + F2, moment * _dipole(Q2), rtol=1e-12), "magnetic Sachs form factor"


def test_dark_photon_sees_the_neutron_through_its_magnetic_moment():
    """A dark photon couples to electric charge: on the neutron, F1(0) = 0 and F2(0) = -e epsilon kappa_n."""
    model = dn.model.ThreePortalModel(m4=0.1, Umu4=1e-3, epsilon=1e-3, mzprime=0.03)
    F1, F2, _, _ = (np.ravel(x)[0] for x in amps.target_currents(_process(model, "n-el"), np.array([0.0]))["Zprime"])
    assert abs(F1) < 1e-3 * abs(model.dprotonV), "the neutron has no dark charge"
    assert abs(F2 / (model.dprotonV * _KAPPA_N) - 1) < 1e-3
    assert abs(model.dprotonV / (-const.eQED * 1e-3) - 1) < 0.03, "the proton couples with -e epsilon"


@pytest.mark.parametrize("regime, tau3", [("p-el", +1), ("n-el", -1)])
def test_neutral_current_elastic_matches_llewellyn_smith(regime, tau3):
    """nu N -> nu N in the Standard Model: a light N with the coupling of a neutrino, against
    dsigma/dQ2 = G_F^2 M^2 / (8 pi E^2) [A + B (s - u) / M^2 + C (s - u)^2 / M^4].

    The form factors are those of the previous test. This one checks the matrix element: its
    dependence on F1, F2, and G_A, on the kinematics, and its normalization."""
    weak = const.gZ / 2
    model = dn.model.GenericHNLModel(
        m4=1e-5, c_mu4=weak, cuV=weak * (0.5 - 4 * const.s2w / 3), cdV=weak * (-0.5 + 2 * const.s2w / 3), cuA=weak / 2, cdA=-weak / 2
    )
    proc = _process(model, regime)
    M, Enu = proc.target.mass, 1.0
    Q2 = np.geomspace(1e-3, 1.0, 12)
    got = proc.diff_xsec_Q2(Enu, Q2, diagrams=["NC_SQR"]) / proc.target_multiplicity

    F1, F2, G, _ = (x / weak for x in amps.target_currents(proc, Q2)["Z"])
    tau, su = Q2 / (4 * M**2), 4 * M * Enu - Q2
    A = Q2 / M**2 * ((1 + tau) * G**2 - (1 - tau) * F1**2 + tau * (1 - tau) * F2**2 + 4 * tau * F1 * F2)
    B = Q2 / M**2 * G * (F1 + F2)
    C = (G**2 + F1**2 + tau * F2**2) / 4
    contact = (const.MZBOSON**2 / (Q2 + const.MZBOSON**2)) ** 2
    expected = const.Gf**2 * M**2 / (8 * np.pi * Enu**2) * (A + B * su / M**2 + C * su**2 / M**4) * contact * const.invGeV2_to_cm2
    # no other factor: the Z coupling is normalized to G_F with rho = 1 (const.gZ)
    assert np.allclose(got, expected, rtol=1e-6), f"NC elastic / Llewellyn Smith = {got / expected}"


# ---------------------------------------------------------------------------------------
# Electron targets
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("projectile, gL", [("nue", 0.5 + const.s2w), ("numu", -0.5 + const.s2w)])
def test_neutrino_electron_scattering_matches_the_standard_model(projectile, gL):
    """nu e -> nu e: dsigma/dy = (2 G_F^2 m_e E / pi) [gL^2 + gR^2 (1 - y)^2 - gL gR m_e y / E].

    For nu_e the W diagram turns gL = -1/2 + s_W^2 into 1/2 + s_W^2, which tests its sign."""
    mixing = {"nue": dict(Ue4=1.0, Umu4=0.0), "numu": dict(Ue4=0.0, Umu4=1.0)}[projectile]
    model = dn.model.ThreePortalModel(m4=1e-7, epsilon=0.0, gD=0.0, **mixing)
    proc = _process(model, "electron", projectile=getattr(dn.pdg, projectile))
    assert proc.target_multiplicity == 6 and proc.target.mass == const.m_e
    me, Enu, gR = const.m_e, 0.05, const.s2w
    y = np.linspace(0.05, 0.9, 8)
    got = 2 * me * Enu * proc.diff_xsec_Q2(Enu, 2 * me * Enu * y, diagrams=["total"]) / proc.target_multiplicity
    expected = 2 * const.Gf**2 * me * Enu / np.pi * (gL**2 + gR**2 * (1 - y) ** 2 - gL * gR * me * y / Enu) * const.invGeV2_to_cm2
    assert np.allclose(got, expected, rtol=2e-3), f"nu e scattering / SM = {got / expected}"


# ---------------------------------------------------------------------------------------
# N -> nu nu nu
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("hnltype, factor", [("dirac", 1.0), ("majorana", 2.0)])
def test_three_neutrino_width_matches_the_standard_model(hnltype, factor):
    model = dn.model.ThreePortalModel(m4=0.3, Ue4=0.01, Umu4=0.02, Utau4=0.005, epsilon=0.0, gD=0.0, HNLtype=hnltype)
    expected = factor * const.Gf**2 * 0.3**5 * (0.01**2 + 0.02**2 + 0.005**2) / (192 * np.pi**3)
    assert abs(decay_rates.gamma_Ni_to_nu_nu_nu(model, model.neutrino4) / expected - 1) < 1e-3
