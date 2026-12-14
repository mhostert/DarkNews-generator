"""Model-level checks: couplings derived from the Lagrangian parameters."""

import numpy as np
import pytest

import DarkNews as dn
from DarkNews import const
from DarkNews.model import GenericHNLModel, ThreePortalModel


# ---------------------------------------------------------------------------------------
# Z-Z' mixing angle (GitHub issue #40)
# ---------------------------------------------------------------------------------------
def _zzprime_mass_matrix(model):
    """(Z0, X) mass matrix in units of mZ^2, after the kinetic term is made canonical."""
    sw, t, c = const.sw, np.tan(model.chi), np.cos(model.chi)
    m12 = sw * t + model.epsilonZ / c
    m22 = sw**2 * t**2 + (model.mzprime / const.m_Z) ** 2 / c**2 + 2 * model.epsilonZ * sw * t / c
    return np.array([[1.0, m12], [m12, m22]])


@pytest.mark.parametrize("epsilonZ", [0.0, 1e-3])
@pytest.mark.parametrize("epsilon", [1e-3, -1e-3])
@pytest.mark.parametrize("mzprime", [0.03, 1.25, 50.0, 91.0, 91.3, 150.0, 1000.0])
def test_zzprime_mixing_angle_matches_exact_diagonalization(mzprime, epsilon, epsilonZ):
    """sin(beta) is the X component of the Z-like eigenvector, for mzprime below and above mZ."""
    model = ThreePortalModel(mzprime=mzprime, epsilon=epsilon, epsilonZ=epsilonZ, m4=0.1)
    _, vecs = np.linalg.eigh(_zzprime_mass_matrix(model))
    z_like = vecs[:, np.argmax(np.abs(vecs[0]))]
    z_like = z_like * np.sign(z_like[0])
    assert model.cbeta == pytest.approx(z_like[0], rel=1e-9)
    assert model.sbeta == pytest.approx(z_like[1], rel=1e-6, abs=1e-15)
    assert model.cbeta >= 1 / np.sqrt(2)
    assert model.tbeta == pytest.approx(model.sbeta / model.cbeta)


@pytest.mark.parametrize("mzprime", [0.03, 1.25, 50.0, 150.0, 1000.0])
def test_zzprime_mixing_angle_matches_curtin_et_al(mzprime):
    """|tan(beta)| equals Eq. (2.7) of arXiv:1412.0018, whose Sign(1 - delta^2) picks our branch."""
    model = ThreePortalModel(mzprime=mzprime, epsilon=1e-3, m4=0.1)
    eta, sw = np.tan(model.chi), const.sw
    delta2 = (mzprime / const.m_Z) ** 2 / np.cos(model.chi) ** 2
    diag = 1 - eta**2 * sw**2 - delta2
    # Eq. (2.7), rationalized to avoid the cancellation between its two terms
    tan_alpha = -2 * eta * sw / (diag + np.sign(1 - delta2) * np.hypot(2 * eta * sw, diag))
    assert abs(model.tbeta) == pytest.approx(abs(tan_alpha), rel=1e-6)


@pytest.mark.parametrize("mzprime", [200.0, 1000.0, 1e4])
def test_heavy_zprime_decouples_from_the_Z(mzprime):
    """Above mZ the Z keeps its SM couplings, and the Z' couples to hypercharge."""
    model = ThreePortalModel(mzprime=mzprime, epsilon=1e-3, m4=0.1)
    sm = ThreePortalModel(mzprime=mzprime, epsilon=0.0, m4=0.1)
    for name in ("ceV", "ceA", "cuV", "cuA", "cdV", "cdA"):
        assert getattr(model, name) == pytest.approx(getattr(sm, name), rel=1e-4), name
    # sin(beta) -> -sw*chi/(mzprime^2/mZ^2 - 1)
    assert model.sbeta == pytest.approx(-const.sw * model.chi / ((mzprime / const.m_Z) ** 2 - 1), rel=1e-3)
    # hypercharge: gA/gV = (Y_L - Y_R)/(Y_L + Y_R) = -1/3 for the electron
    assert model.deA / model.deV == pytest.approx(-1 / 3, abs=0.5 * (const.m_Z / mzprime) ** 2 + 1e-4)


def test_light_zprime_couples_to_electric_charge():
    """Below mZ the kinetically-mixed Z' is a dark photon: vector, with strength e*epsilon."""
    model = ThreePortalModel(mzprime=0.03, epsilon=1e-3, m4=0.1)
    assert model.sbeta == pytest.approx(const.sw * model.chi, rel=1e-3)
    assert abs(model.deA / model.deV) < 1e-6
    # the photon-like coupling carries the low-energy charge, sqrt(4 pi alpha(0))
    assert abs(model.deV) == pytest.approx(const.eQED * 1e-3, rel=1e-5)
    assert model.chi == pytest.approx(1e-3 / const.cw * const.eQED / const.e_tree, rel=1e-12)
    # coupling proportional to the electric charge, sign included
    assert model.duV / model.deV == pytest.approx(-2 / 3, rel=1e-3)
    assert model.ddV / model.deV == pytest.approx(1 / 3, rel=1e-3)
    assert model.dprotonV / model.deV == pytest.approx(-1, rel=1e-3)
    assert abs(model.dneutronV / model.deV) < 1e-6


def _curtin_couplings(alpha, eta, t3, charge):
    """(gV, gA) of the Z and Z_D from Eqs. (2.9) and (2.10) of arXiv:1412.0018.

    The equations hold per chirality: the left-handed field has (t3, Y = Q - t3) and the
    right-handed one (0, Y = Q). We return them as fbar gamma^mu (gV - gA gamma5) f.
    """
    # the tree-level parameters of the mixing algebra: g / cw = const.gZ
    sw, cw, g = const.sw, const.cw, const.gZ * const.cw
    out = {}
    for boson, (c_sm, c_y) in {"Z": (np.cos(alpha), np.sin(alpha)), "ZD": (-np.sin(alpha), np.cos(alpha))}.items():

        def chiral(t, hypercharge, c_sm=c_sm, c_y=c_y):
            return g / cw * (c_sm * (t * cw**2 - hypercharge * sw**2) + eta * c_y * sw * hypercharge)

        g_left, g_right = chiral(t3, charge - t3), chiral(0.0, charge)
        out[boson] = ((g_left + g_right) / 2, (g_left - g_right) / 2)
    return out


@pytest.mark.parametrize("epsilon", [1e-3, -1e-2])
@pytest.mark.parametrize("mzprime", [0.03, 1.25, 50.0, 300.0])
def test_fermion_couplings_match_curtin_et_al(mzprime, epsilon):
    """All Z couplings equal Eq. (2.9), and all Z' couplings equal Eq. (2.10) times ONE sign.

    The sign of the Z' field is a convention, but it must be the same for every fermion and
    for the vector and axial couplings. The quark vector couplings duV and ddV used to carry
    the opposite sign to deV, duA, and ddA.
    """
    model = ThreePortalModel(mzprime=mzprime, epsilon=epsilon, m4=0.1)
    # their mass matrix has the opposite off-diagonal sign to ours, so alpha = -beta
    alpha, eta = -np.arcsin(model.sbeta), np.tan(model.chi)
    fermions = {"e": (-0.5, -1.0), "u": (0.5, 2 / 3), "d": (-0.5, -1 / 3)}
    zprime_ratios = []
    for name, (t3, charge) in fermions.items():
        ref = _curtin_couplings(alpha, eta, t3, charge)
        assert getattr(model, f"c{name}V") == pytest.approx(ref["Z"][0], rel=1e-9), name
        assert getattr(model, f"c{name}A") == pytest.approx(ref["Z"][1], rel=1e-9), name
        zprime_ratios += [getattr(model, f"d{name}V") / ref["ZD"][0], getattr(model, f"d{name}A") / ref["ZD"][1]]
    assert zprime_ratios == pytest.approx([zprime_ratios[0]] * 6, rel=1e-6)
    assert abs(zprime_ratios[0]) == pytest.approx(1.0, rel=1e-6)


def test_generic_model_defaults_to_standard_model_z_couplings():
    """A generic model with only neutrino couplings must scatter and decay through the Standard Model Z:
    its default couplings of charged leptons and quarks are those of the three-portal model without mixing."""
    generic = GenericHNLModel(m4=0.1)
    reference = ThreePortalModel(m4=0.1, epsilon=0.0, gD=0.0)
    for name in ("ceV", "ceA", "cuV", "cuA", "cdV", "cdA", "cprotonV", "cneutronV"):
        assert abs(getattr(generic, name) / getattr(reference, name) - 1) < 1e-12, name
    # user input still overrides the default
    assert GenericHNLModel(m4=0.1, cuV=0.0, cdV=0.0).cprotonV == 0.0


# ---------------------------------------------------------------------------------------
# The three-portal model, from its Lagrangian
# ---------------------------------------------------------------------------------------
def _diagonalized_gauge_sector(chi, epsilonZ, mzprime, gD):
    """Couplings of the Z and Z' mass eigenstates, from an explicit diagonalization of

        L = -1/4 B^2 - 1/4 W3^2 - 1/4 X^2 - (sin(chi)/2) B_{mu nu} X^{mu nu}
            + 1/2 mZ^2 Z0^2 + 1/2 mX^2 X^2 + epsilonZ mZ^2 Z0.X
            + g' B.J_Y + g W3.J_3 + gD X.J_D ,        Z0 = cW W3 - sW B .

    Returns, for each of Z and Z', the coefficients of (J_3, J_EM, J_D) and the squared mass.
    """
    # the tree-level parameters of the mixing algebra: g / cw = const.gZ and e_tree = g sw
    sw, cw = const.sw, const.cw
    g = const.gZ * cw
    gp, mZ = g * sw / cw, const.m_Z
    # kinetic matrix in (B, W3, X) and K = S^-T S^-1 with fields = S . canonical fields
    K = np.array([[1, 0, np.sin(chi)], [0, 1, 0], [np.sin(chi), 0, 1]])
    L = np.linalg.cholesky(K)
    S = np.linalg.inv(L.T)
    z0 = np.array([-sw, cw, 0.0])
    x = np.array([0.0, 0.0, 1.0])
    M2 = mZ**2 * np.outer(z0, z0) + mzprime**2 * np.outer(x, x) + epsilonZ * mZ**2 * (np.outer(z0, x) + np.outer(x, z0))
    masses2, vectors = np.linalg.eigh(S.T @ M2 @ S)
    # interaction vector per current in (B, W3, X): J_Y = J_EM - J_3
    currents = {"J3": np.array([-gp, g, 0.0]), "JEM": np.array([gp, 0.0, 0.0]), "JD": np.array([0.0, 0.0, gD])}
    out = {}
    photon, heavy = 0, sorted((1, 2), key=lambda i: abs(masses2[i] - mZ**2))
    for name, i in (("Z", heavy[0]), ("Zprime", heavy[1])):
        v = S @ vectors[:, i]
        out[name] = {k: float(c @ v) for k, c in currents.items()} | {"mass2": float(masses2[i])}
    # the photon couples to e J_EM only, which fixes the overall sign of its eigenvector
    out["photon"] = {k: float(c @ (S @ vectors[:, photon])) for k, c in currents.items()} | {"mass2": float(masses2[photon])}
    return out


@pytest.mark.parametrize("mzprime, epsilon, epsilonZ", [(0.03, 1e-3, 0.0), (1.25, 1e-2, 0.0), (1.25, 5e-2, 2e-4), (40.0, 5e-2, 1e-3), (300.0, 0.1, -2e-3)])
def test_three_portal_gauge_couplings_follow_from_the_lagrangian(mzprime, epsilon, epsilonZ):
    """Kinetic mixing -(sin(chi)/2) B X and mass mixing, diagonalized numerically, against the model.

    The eigenvectors fix every coupling up to the sign of each mass eigenstate. We orient the Z along
    the SM Z and the Z' along the dark current. Then the Z' couples to the electromagnetic current
    with the sign opposite to the photon's: -e epsilon Q for a light Z'.
    """
    gD = 0.7
    model = dn.model.ThreePortalModel(m4=0.2, mzprime=mzprime, epsilon=epsilon, epsilonZ=epsilonZ, gD=gD, Umu4=1e-3, UD4=1.0)
    exact = _diagonalized_gauge_sector(model.chi, epsilonZ, mzprime, gD)

    # massless photon, coupled to e_tree J_EM alone. e_tree = g sin(theta_W) is internal to the
    # algebra: the model converts epsilon to chi so that the physical coupling is eQED * epsilon.
    e_tree = const.e_tree
    assert abs(exact["photon"]["mass2"]) < 1e-8 * const.m_Z**2
    assert abs(abs(exact["photon"]["JEM"]) - e_tree) < 1e-10 and abs(exact["photon"]["J3"]) < 1e-10 and abs(exact["photon"]["JD"]) < 1e-10

    for boson, prefix, orient in (("Z", "c", "J3"), ("Zprime", "d", "JD")):
        sign = np.sign(exact[boson][orient])
        a3, aem, aD = (sign * exact[boson][k] for k in ("J3", "JEM", "JD"))
        # f fbar gamma^mu (gV - gA gamma5) f, with J_3 = T3 fbar gamma P_L f and J_EM = Q fbar gamma f
        for name, T3, Q in (("e", -0.5, -1.0), ("u", 0.5, 2 / 3), ("d", -0.5, -1 / 3)):
            assert getattr(model, f"{prefix}{name}V") == pytest.approx(a3 * T3 / 2 + aem * Q, rel=1e-9, abs=1e-14), (boson, name)
            assert getattr(model, f"{prefix}{name}A") == pytest.approx(a3 * T3 / 2, rel=1e-9, abs=1e-14), (boson, name)
        # neutral leptons: active flavors couple through J_3 (T3 = 1/2), the dark flavor through J_D
        matrix = model.c_aj if prefix == "c" else model.d_aj
        expected_heavy = a3 / 2 * model.C_weak[3, 3] + aD * model.D_dark[3, 3]
        assert matrix[3, 3] == pytest.approx(expected_heavy, rel=1e-9)
        # light-heavy: C_{mu 4} = +U and D_{mu 4} = -U |U_D4|^2 to leading order in the mixing (unitarity)
        assert matrix[1, 3] == pytest.approx(a3 / 2 * 1e-3 - aD * 1e-3, rel=5e-3)

    # the propagator masses are the Lagrangian parameters up to O(beta^2)
    assert exact["Z"]["mass2"] == pytest.approx(const.m_Z**2, rel=max(10 * model.sbeta**2, 1e-9))
    if mzprime < 1.0:
        e_eps = const.eQED * epsilon
        assert model.deV == pytest.approx(+e_eps, rel=1e-2) and model.dprotonV == pytest.approx(-e_eps, rel=1e-2)
        assert abs(model.dneutronV) < 1e-3 * e_eps and abs(model.deA) < 1e-3 * e_eps


def test_three_portal_scalar_couplings_follow_from_the_higgs_portal():
    """h0 = cos(theta) h + sin(theta) h', with the SM coupling -(m_f / v) h0 fbar f and v = 246 GeV."""
    theta = 0.02
    model = dn.model.ThreePortalModel(m4=0.3, mhprime=0.5, theta=theta, s_mu4=1e-3, epsilon=0.0, gD=0.0, Umu4=0.0)
    assert const.vev_EW == pytest.approx(246.22, rel=1e-4)
    assert model.deS == pytest.approx(-np.sin(theta) * const.m_e / const.vev_EW, rel=1e-12)
    assert model.dmuS == pytest.approx(-np.sin(theta) * const.m_mu / const.vev_EW, rel=1e-12)
    assert model.dmuS / model.deS == pytest.approx(const.m_mu / const.m_e)
    # the nucleon: f_N m_N / v with f_N = 2/9 + 7/9 sum_q f_q, about 0.3
    f_N = -model.dprotonS * const.vev_EW / (np.sin(theta) * const.m_avg)
    assert 0.25 < f_N < 0.40 and model.dneutronS == model.dprotonS
    assert model.deP == 0.0 and model.dmuP == 0.0

    # the decay to muons uses the muon coupling, the decay to electrons the electron coupling
    kwargs = dict(nu_parent=dn.pdg.neutrino4, nu_daughter=dn.pdg.nulight, TheoryModel=model)
    to_ee = dn.processes.FermionDileptonDecay(final_lepton1=dn.pdg.electron, final_lepton2=dn.pdg.electron, **kwargs)
    to_mumu = dn.processes.FermionDileptonDecay(final_lepton1=dn.pdg.muon, final_lepton2=dn.pdg.muon, **kwargs)
    assert to_ee.Ds == model.deS and to_mumu.Ds == model.dmuS
    # the width of h' -> l l is the SM Higgs formula times sin^2(theta)
    width = dn.decay_rates.gamma_S_to_ell_ell(vertex=to_mumu.Ds, mS=0.5, m_ell=const.m_mu)
    beta = np.sqrt(1 - 4 * const.m_mu**2 / 0.5**2)
    assert width == pytest.approx(np.sin(theta) ** 2 * const.Gf * const.m_mu**2 * 0.5 * beta**3 / (4 * np.sqrt(2) * np.pi), rel=1e-9)


def test_generic_model_muons_take_the_electron_scalar_couplings_unless_given():
    model = dn.model.GenericHNLModel(m4=0.3, mhprime=0.5, s_mu4=1e-3, deS=2e-4, deP=1e-4)
    assert model.dmuS == 2e-4 and model.dmuP == 1e-4
    model = dn.model.GenericHNLModel(m4=0.3, mhprime=0.5, s_mu4=1e-3, deS=2e-4, dmuS=5e-3)
    assert model.dmuS == 5e-3 and model.deS == 2e-4
