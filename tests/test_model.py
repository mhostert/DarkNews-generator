"""Model-level checks: couplings derived from the Lagrangian parameters."""

import numpy as np
import pytest

from DarkNews import const
from DarkNews.model import ThreePortalModel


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
    assert abs(model.duV / model.deV) == pytest.approx(2 / 3, rel=1e-3)
    assert abs(model.ddV / model.deV) == pytest.approx(1 / 3, rel=1e-3)
