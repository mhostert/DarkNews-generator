"""Model-level checks: couplings derived from the Lagrangian parameters."""

import numpy as np
import pytest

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
    assert abs(model.deV) == pytest.approx(const.eQED * 1e-3, rel=0.03)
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
    sw, cw, g = const.sw, const.cw, const.gweak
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
