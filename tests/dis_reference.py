"""Independent reference for the dipole portal in the deep-inelastic regime.

The closed form of Huang, Jana, Lindner, and Rodejohann, arXiv:2204.10347, Eqs. (A16) and (A17),
summed over the helicity of the HNL. DarkNews does not use it: the two helicities of the TMM_SQR
term of amplitudes.dis_diff_xsec_dxdy_terms must add up to it (tests/test_dis.py).
"""

import numpy as np

from DarkNews import const
from DarkNews.pdf import DIS_FLAVORS, _neutron_from_proton

# Squared electric charges of the quarks, keyed by |PDG id|.
QUARK_CHARGE2 = {1: 1.0 / 9.0, 2: 4.0 / 9.0, 3: 1.0 / 9.0, 4: 4.0 / 9.0, 5: 1.0 / 9.0}


def em_structure_function(pdf, x, Q2, Z, N):
    """sum_q e_q^2 [Z (q_p + qbar_p) + N (q_n + qbar_n)](x, Q2), with the neutron from isospin."""
    x = np.asarray(x, dtype=float)
    Q2 = np.asarray(Q2, dtype=float)
    total = np.zeros(np.broadcast(x, Q2).shape)
    for q in DIS_FLAVORS:
        fp = pdf.fxQ2(q, x, Q2) + pdf.fxQ2(-q, x, Q2)
        fn = pdf.fxQ2(_neutron_from_proton(q), x, Q2) + pdf.fxQ2(_neutron_from_proton(-q), x, Q2)
        total = total + QUARK_CHARGE2[q] * (Z * fp + N * fn)
    return total


def dipole_dis_diff_xsec_dxdy(Enu, x, y, process):
    """Dipole-portal d^2sigma/dx dy in cm^2 per nucleus, summed over the HNL helicity.

        d^2sigma/dx dy = 2 M Enu x * dsigma_parton/dt * sum_i e_i^2 q_i(x, Q2)

        dsigma_parton/dt = (2 alpha mu^2) / (t^2 (x^2 M^2 - shat)^2)
            * [ -2 x^2 M^2 mHNL^4
                - t^2 (2 shat - 2 x^2 M^2 - mHNL^2)
                - t   (2 shat^2 - 4 x^2 M^2 shat - 2 mHNL^2 shat + 2 x^4 M^4 + mHNL^4) ]

    Here mu = process.Tij = mu_tr / 2.
    """
    target = process.target
    M = target.mass
    mHNL = process.m_ups
    mu = process.Tij

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx2 = (M * x) ** 2

    num = -2 * Mx2 * mHNL**4 - t**2 * (2 * shat - 2 * Mx2 - mHNL**2) - t * (2 * shat**2 - 4 * Mx2 * shat - 2 * mHNL**2 * shat + 2 * Mx2**2 + mHNL**4)
    den = t**2 * (Mx2 - shat) ** 2
    dsigma_dt_parton = 2 * const.alphaQED * mu**2 / den * num

    structure = em_structure_function(target.pdf, x, Q2, target.Z, target.N)
    return 2 * M * Enu * x * dsigma_dt_parton * structure * const.invGeV2_to_cm2
