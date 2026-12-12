import logging

import numpy as np

# import numpy.ma as ma
from DarkNews import Cfourvec as Cfv
from DarkNews.const import rng_interval

logger = logging.getLogger("logger." + __name__)


########################################################
# Kinematical limits


# 2 --> 2 scattering
def upscattering_Q2max(Enu, mHNL, M):
    s = 2 * Enu * M + M**2
    return (
        1
        / 2
        * (s) ** (-1)
        * (
            (M) ** (4)
            + (
                -1 * (mHNL) ** (2) * s
                + (
                    (s) ** (2)
                    + (
                        -1 * (M) ** (2) * ((mHNL) ** (2) + 2 * s)
                        + (-1 * (M) ** (2) + s) * ((M) ** (4) + (((mHNL) ** (2) + -1 * s) ** (2) + -2 * (M) ** (2) * ((mHNL) ** (2) + s))) ** (1 / 2)
                    )
                )
            )
        )
    )


# def upscattering_Q2min(Enu, mHNL, M):
#     s = 2 * Enu * M + M**2
#     r = mHNL / np.sqrt(s)
#     m = M / np.sqrt(s)

#     # large cancellations at play -- expanding for small r
#     q2min = ma.masked_array(
#         data=1
#         / 2
#         * (
#             1
#             + (
#                 (m) ** (4)
#                 + (
#                     -1 * (r) ** (2)
#                     + (
#                         -1 * ((((-1 + (m) ** (2))) ** (2) + (-2 * (1 + (m) ** (2)) * (r) ** (2) + (r) ** (4)))) ** (1 / 2)
#                         + (m) ** (2) * (-2 + (-1 * (r) ** (2) + ((((-1 + (m) ** (2))) ** (2) + (-2 * (1 + (m) ** (2)) * (r) ** (2) + (r) ** (4)))) ** (1 / 2)))
#                     )
#                 )
#             )
#         )
#         * s,
#         mask=(r < 1e-3),
#         fill_value=(m) ** (2) * ((-1 + (m) ** (2))) ** (-2) * (r) ** (4) * s,
#     )
#     return q2min.filled()


# q2min = np.piecewise(r, [r>=1e-3, r<1e-3], \
# 						[lambda r: 1/2 * ( 1 + ( ( m )**( 4 ) + ( -1 * ( r )**( 2 ) + ( -1 * ( ( ( ( -1 + ( m )**( 2 ) ) )**( 2 ) + ( -2 * ( 1 + ( m )**( 2 ) ) * ( r )**( 2 ) + ( r )**( 4 ) ) ) )**( 1/2 ) + ( m )**( 2 ) * ( -2 + ( -1 * ( r )**( 2 ) + ( ( ( ( -1 + ( m )**( 2 ) ) )**( 2 ) + ( -2 * ( 1 + ( m )**( 2 ) ) * ( r )**( 2 ) + ( r )**( 4 ) ) ) )**( 1/2 ) ) ) ) ) ) ) * s,\
# 						 lambda r: ( m )**( 2 ) * ( ( -1 + ( m )**( 2 ) ) )**( -2 ) * ( r )**( 4 ) * s])
# return q2min


def upscattering_Q2min_s(Enu, mHNL, M):
    s = 2 * Enu * M + M**2
    r = mHNL / np.sqrt(s)
    m = M / np.sqrt(s)

    # For small r values, expand using series
    if r < 1e-3:
        return (m) ** (2) * (-1 + (m) ** (2)) ** (-2) * (r) ** (4) * s

    # Otherwise, compute the full expression
    q2min = (
        1
        / 2
        * (
            1
            + (
                (m) ** (4)
                + (
                    -1 * (r) ** (2)
                    + (
                        -1 * ((-1 + (m) ** (2)) ** (2) + (-2 * (1 + (m) ** (2)) * (r) ** (2) + (r) ** (4))) ** (1 / 2)
                        + (m) ** (2) * (-2 + (-1 * (r) ** (2) + ((-1 + (m) ** (2)) ** (2) + (-2 * (1 + (m) ** (2)) * (r) ** (2) + (r) ** (4))) ** (1 / 2)))
                    )
                )
            )
        )
        * s
    )

    return q2min


# Vectorize the function to handle arrays
upscattering_Q2min = np.vectorize(upscattering_Q2min_s)


# ######################
# Deep inelastic scattering (DIS) kinematics
#
# Conventions and limits follow the appendix of Huang, Jana, Lindner, Rodejohann,
# "Probing Heavy Sterile Neutrinos at Ultrahigh Energy Neutrino Telescopes via the
# Dipole Portal" (arXiv:2204.xxxx). For nu -> N conversion off a parton carrying
# momentum fraction x of a nucleon of mass M:
#
#   shat = 2 M Enu x + M^2 x^2          (parton-level Mandelstam s)
#   Q2   = 2 M Enu x y                  (y = inelasticity / energy-loss fraction)
#
# x is the Bjorken variable, y the inelasticity. The paper further imposes a hard
# cut Q2 > Q2_DIS_MIN to stay in the DIS regime; that cut is applied by the
# integrand, not by the kinematic-limit helpers here.

# Minimum Q2 [GeV^2] defining the DIS regime, following arXiv:2204.10347 Appendix A.3.
Q2_DIS_MIN = 2.0


def dis_shat(Enu, x, M):
    """Parton-level Mandelstam s-hat = 2 M Enu x + (M x)^2."""
    return 2 * M * Enu * x + (M * x) ** 2


def dis_Q2(Enu, x, y, M):
    """Momentum transfer Q2 = 2 M Enu x y in the DIS regime."""
    return 2 * M * Enu * x * y


def dis_xmin(Enu, mHNL, M, exact=True):
    """Lower limit on the Bjorken x for nu -> N conversion.

    Exact:        x_min = (Enu - sqrt(Enu^2 - mHNL^2)) / M
    Approximate:  x_min = mHNL^2 / (2 M Enu)   (valid for mHNL^2 << 2 M Enu << Enu^2)
    """
    if exact:
        # guard the sqrt: below threshold there is no allowed phase space
        disc = Enu**2 - mHNL**2
        return (Enu - np.sqrt(np.where(disc > 0, disc, 0.0))) / M
    return mHNL**2 / (2 * M * Enu)


def dis_ylimits(Enu, x, mHNL, M, exact=True):
    """Return (y_min, y_max) for a given Bjorken x.

    Exact limits (paper appendix), with lam = kallen(shat, mHNL, M x):

        y_pm = [ (shat - M^2 x^2)(shat -/+ sqrt(lam) - M^2 x^2)
                 - mHNL^2 (M^2 x^2 + shat) ] / [ 2 shat (shat - M^2 x^2) ]

    Approximate limits (paper appendix):

        y_min = mHNL^4 / (8 M Enu^3 x),   y_max = 1
    """
    if not exact:
        return mHNL**4 / (8 * M * Enu**3 * x), np.ones_like(x)

    shat = dis_shat(Enu, x, M)
    Mx2 = (M * x) ** 2
    # Kallen function lambda(shat, mHNL^2, (M x)^2); guard against tiny negatives
    lam = (shat - (mHNL - M * x) ** 2) * (shat - (mHNL + M * x) ** 2)
    sqrt_lam = np.sqrt(np.where(lam > 0, lam, 0.0))

    denom = 2 * shat * (shat - Mx2)
    ymin = ((shat - Mx2) * (shat - sqrt_lam - Mx2) - mHNL**2 * (Mx2 + shat)) / denom
    ymax = ((shat - Mx2) * (shat + sqrt_lam - Mx2) - mHNL**2 * (Mx2 + shat)) / denom
    return ymin, ymax


def dis_scatter(Enu, x, y, mHNL, M, rng=np.random.random):
    """Lab-frame four-momenta for DIS upscattering nu N_target -> N_HNL X.

    Built directly rather than through :func:`two_to_two_scatter`, which assumes an
    intact recoiling target of fixed mass. Here the struck parton carries a fraction
    x of the nucleon momentum and the recoil is a hadronic system X of invariant mass
    W^2 = M^2 + Q^2 (1 - x) / x -- so the target mass is not a constant and the
    elastic 2->2 helper does not apply (it would also fail outright on array-valued
    masses).

    With the nucleon at rest and the neutrino along +z, the kinematics are fixed
    exactly by (Enu, x, y):

        Q^2   = 2 M Enu x y                (the DIS definition, Eq. A12 of 2204.10347)
        E_N   = Enu (1 - y)                (y is the fractional energy loss)
        cos(theta_N) = (2 Enu E_N - mHNL^2 - Q^2) / (2 Enu p_N)

    Only the azimuth is random. The hadronic system is then obtained from exact
    four-momentum conservation, so it automatically carries mass W.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        mHNL (float): mass of the upscattered HNL [GeV].
        M (float): nucleon mass [GeV].
        rng (callable): random stream used for the azimuth.

    Returns:
        tuple: (P_projectile, P_target, P_HNL, P_recoil), each (N, 4) with the
        components ordered (E, px, py, pz). P_target is the nucleon at rest and
        P_recoil is the hadronic system X.
    """
    Enu = np.asarray(Enu, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    Q2 = 2 * M * Enu * x * y
    E_N = Enu * (1.0 - y)
    p_N = np.sqrt(np.clip(E_N**2 - mHNL**2, 0.0, None))

    # cos(theta) of the HNL relative to the beam, from t = -Q2
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = (2 * Enu * E_N - mHNL**2 - Q2) / (2 * Enu * p_N)
    cost = np.clip(np.nan_to_num(cost, nan=1.0), -1.0, 1.0)
    sint = np.sqrt(np.clip(1.0 - cost**2, 0.0, None))
    phi = 2 * np.pi * rng(np.shape(Enu)[0])

    zeros = np.zeros_like(Enu)
    P_projectile = np.stack([Enu, zeros, zeros, Enu], axis=-1)
    P_target = np.stack([np.full_like(Enu, M), zeros, zeros, zeros], axis=-1)
    P_HNL = np.stack([E_N, p_N * sint * np.cos(phi), p_N * sint * np.sin(phi), p_N * cost], axis=-1)
    # hadronic system X: whatever balances the event, hence invariant mass W
    P_recoil = P_projectile + P_target - P_HNL

    return P_projectile, P_target, P_HNL, P_recoil


# 1 --> 3 decays (decay mandelstam)
def three_body_umax(m1, m2, m3, m4, t):
    return 1 / 4 * ((m1) ** (2) + ((m2) ** (2) + (-1 * (m3) ** (2) + -1 * (m4) ** (2)))) ** (2) * (t) ** (-1) + -1 * (
        (-1 * (m2) ** (2) + 1 / 4 * (t) ** (-1) * ((m2) ** (2) + (-1 * (m3) ** (2) + t)) ** (2)) ** (1 / 2)
        + -1 * (-1 * (m4) ** (2) + 1 / 4 * (t) ** (-1) * (-1 * (m1) ** (2) + ((m4) ** (2) + t)) ** (2)) ** (1 / 2)
    ) ** (2)


def three_body_umin(m1, m2, m3, m4, t):
    return 1 / 4 * ((m1) ** (2) + ((m2) ** (2) + (-1 * (m3) ** (2) + -1 * (m4) ** (2)))) ** (2) * (t) ** (-1) + -1 * (
        (-1 * (m2) ** (2) + 1 / 4 * (t) ** (-1) * ((m2) ** (2) + (-1 * (m3) ** (2) + t)) ** (2)) ** (1 / 2)
        + (-1 * (m4) ** (2) + 1 / 4 * (t) ** (-1) * (-1 * (m1) ** (2) + ((m4) ** (2) + t)) ** (2)) ** (1 / 2)
    ) ** (2)


def three_body_tmax(m1, m2, m3, m4):
    return (m1 - m4) ** 2


def three_body_tmin(m1, m2, m3, m4):
    return (m2 + m3) ** 2


# ######################
# 2 -> 2 scattering
# Ni(k1) target(k2) -->  Nj(k3) target(k4)
def two_to_two_scatter(samples, m1=1.0, m2=0.0, m3=1.0, m4=0.0, rng=np.random.random):

    if "Eprojectile" in samples.keys():
        Eprojectile = samples["Eprojectile"]
        s = m2**2 + 2 * Eprojectile * m2 + m1**2
        sample_size = np.shape(Eprojectile)[0]
    else:
        logger.error("Error! Could not determine the projectile energy")

    E1CM = (s + m1**2 - m2**2) / 2.0 / np.sqrt(s)
    E2CM = (s - m1**2 + m2**2) / 2.0 / np.sqrt(s)
    E3CM = (s + m3**2 - m4**2) / 2.0 / np.sqrt(s)
    E4CM = (s - m3**2 + m4**2) / 2.0 / np.sqrt(s)

    p1CM = np.sqrt(E1CM**2 - m1**2)
    p2CM = np.sqrt(E2CM**2 - m2**2)
    p3CM = np.sqrt(E3CM**2 - m3**2)
    # p4CM = np.sqrt(E4CM**2 - m4**2)

    # if massless proj and elastic in one, watch out for cancellations
    if m1 == 0 and m2 == m4:
        Q2min = upscattering_Q2min(Enu=(s - m2**2) / 2 / m2, mHNL=m3, M=m2)
        Q2max = upscattering_Q2max(Enu=(s - m2**2) / 2 / m2, mHNL=m3, M=m2)
    else:
        # general case
        Q2min = -(m1**2 + m3**2 - 2 * (E1CM * E3CM - p1CM * p3CM))
        Q2max = -(m1**2 + m3**2 - 2 * (E1CM * E3CM + p1CM * p3CM))

    if "unit_Q2" in samples.keys():
        Q2l = (np.log(Q2max) - np.log(Q2min)) * samples["unit_Q2"] + np.log(Q2min)
        Q2 = np.exp(Q2l)
    elif "Q2" in samples.keys():
        Q2 = samples["Q2"]
    else:
        logger.debug("DEBUG: Could not find Q2 samples, using uniform distribution instead.")
        Q2 = rng_interval(sample_size, Q2min, Q2max, rng=rng)

    # KINEMATICS TO LAB FRAME
    costN = (-Q2 - m1**2 - m3**2 + 2 * E1CM * E3CM) / (2 * p1CM * p3CM)
    beta = -p2CM / E2CM  # MINUS SIGN -- from CM to LAB
    # gamma = 1.0 / np.sqrt(1.0 - beta * beta)

    if "unit_phi3" in samples.keys():
        phi3 = 2 * np.pi * samples["unit_phi3"]
    elif "phi3" in samples.keys():
        phi3 = samples["phi3"]
    else:
        phi3 = rng_interval(sample_size, 0.0, 2 * np.pi, rng=rng)

    P1CM = Cfv.build_fourvec(E1CM, p1CM, np.full_like(costN, 1.0), np.full_like(phi3, 0))
    P2CM = Cfv.build_fourvec(E2CM, -p1CM, np.full_like(costN, 1.0), np.full_like(phi3, 0))
    P3CM = Cfv.build_fourvec(E3CM, p3CM, costN, phi3)
    P4CM = Cfv.build_fourvec(E4CM, -p3CM, costN, phi3)

    # incoming neutrino
    P1LAB = Cfv.L(P1CM, beta)
    # incoming Hadron
    P2LAB = Cfv.L(P2CM, beta)
    # outgoing neutrino
    P3LAB = Cfv.L(P3CM, beta)
    # outgoing Hadron
    P4LAB = Cfv.L(P4CM, beta)

    return P1LAB, P2LAB, P3LAB, P4LAB


# Two body decay
# p1 (k1) --> p2(k2) p3(k3)
def two_body_decay(samples, boost=False, m1=1, m2=0, m3=0, rng=np.random.random):

    if not samples:
        logger.debug("DEBUG: No samples were passed to two_body_decay. Assuming uniform phase space.")
        sample_size = np.shape(list(boost.values())[0])[0]
    else:
        # get sample size of the first item
        sample_size = np.shape(list(samples.values())[0])[0]

    # cosine of the angle between k2 and z axis
    if "unit_cost" in samples.keys():
        cost = 2 * samples["unit_cost"] - 1
    elif "cost" in samples.keys():
        cost = samples["cost"]
    else:
        logger.debug("DEBUG: Could not find cost samples, using uniform distribution instead.")
        cost = rng_interval(sample_size, -1, 1, rng=rng)

    E1CM_decay = np.full_like(cost, m1)
    E2CM_decay = np.full_like(cost, (m1**2 + m2**2 - m3**2) / 2.0 / m1)
    E3CM_decay = np.full_like(cost, (m1**2 - m2**2 + m3**2) / 2.0 / m1)

    p2CM_decay = np.full_like(cost, np.sqrt(E2CM_decay**2 - m2**2))
    # p3CM_decay = np.full_like(cost, np.sqrt(E3CM_decay**2 - m3**2))

    # azimuthal angle of k2
    if "unit_phiz" in samples.keys():
        phiz = 2 * samples["unit_phiz"] - 1
    elif "phiz" in samples.keys():
        phiz = samples["phiz"]
    else:
        logger.debug("DEBUG: Could not find phiz samples, using uniform distribution instead.")
        phiz = rng_interval(sample_size, 0.0, 2 * np.pi, rng=rng)

    P1CM_decay = Cfv.build_fourvec(E1CM_decay, p2CM_decay * 0.0, cost / cost, phiz * 0)
    P2CM_decay = Cfv.build_fourvec(E2CM_decay, p2CM_decay, cost, phiz)
    P3CM_decay = Cfv.build_fourvec(E3CM_decay, -p2CM_decay, cost, phiz)

    # four-momenta in the LAB frame
    if boost:
        EP_LAB = boost["EP_LAB"]
        p1_LAB = np.sqrt(EP_LAB**2 - m1**2)
        costP_LAB = boost["costP_LAB"]
        phiP_LAB = boost["phiP_LAB"]

        # Transform P2_CM into the LAB frame (determined by the PN vector)

        P1LAB_decay = Cfv.build_fourvec(EP_LAB, p1_LAB, costP_LAB, phiP_LAB)

        P2LAB_decay = Cfv.Tinv(P2CM_decay, -p1_LAB / EP_LAB, costP_LAB, phiP_LAB)
        P3LAB_decay = Cfv.Tinv(P3CM_decay, -p1_LAB / EP_LAB, costP_LAB, phiP_LAB)

        return P1LAB_decay, P2LAB_decay, P3LAB_decay

    else:
        return P1CM_decay, P2CM_decay, P3CM_decay


# Three body decay
# p1 (k1) --> p2(k2) p3(k3) p4(k4)
def three_body_decay(samples, boost=False, m1=1, m2=0, m3=0, m4=0, rng=np.random.random):

    if not samples:
        logger.error("Error! No samples were passed to three_body_decay.")
    else:
        # get sample size of the first item
        sample_size = np.shape(list(samples.values())[0])[0]

    # Mandelstam t = m23^2
    tminus = (m2 + m3) ** 2
    tplus = (m1 - m4) ** 2
    if "unit_t" in samples.keys():
        t = (tplus - tminus) * samples["unit_t"] + tminus
    elif "t" in samples.keys():
        t = samples["t"]
    else:
        logger.debug("DEBUG: Could not find t samples, using uniform distribution instead.")
        t = rng_interval(sample_size, tminus, tplus, rng=rng)

    # Mandelstam u = m_24^2
    # from MATHEMATICA
    uplus = 1 / 4 * ((m1) ** (2) + ((m2) ** (2) + (-1 * (m3) ** (2) + -1 * (m4) ** (2)))) ** (2) * (t) ** (-1) + -1 * (
        (-1 * (m2) ** (2) + 1 / 4 * (t) ** (-1) * ((m2) ** (2) + (-1 * (m3) ** (2) + t)) ** (2)) ** (1 / 2)
        + -1 * (-1 * (m4) ** (2) + 1 / 4 * (t) ** (-1) * (-1 * (m1) ** (2) + ((m4) ** (2) + t)) ** (2)) ** (1 / 2)
    ) ** (2)
    # from MATHEMATICA
    uminus = 1 / 4 * ((m1) ** (2) + ((m2) ** (2) + (-1 * (m3) ** (2) + -1 * (m4) ** (2)))) ** (2) * (t) ** (-1) + -1 * (
        (-1 * (m2) ** (2) + 1 / 4 * (t) ** (-1) * ((m2) ** (2) + (-1 * (m3) ** (2) + t)) ** (2)) ** (1 / 2)
        + (-1 * (m4) ** (2) + 1 / 4 * (t) ** (-1) * (-1 * (m1) ** (2) + ((m4) ** (2) + t)) ** (2)) ** (1 / 2)
    ) ** (2)
    if "unit_u" in samples.keys():
        u = (uplus - uminus) * samples["unit_u"] + uminus
    elif "u" in samples.keys():
        u = samples["u"]
    else:
        logger.debug("DEBUG: Could not find u samples, using uniform distribution instead.")
        u = rng_interval(sample_size, uminus, uplus, rng=rng)

    # Mandelstam v = m_34^2
    # v = m1**2 + m2**2 + m3**2 + m4**2 - u - t

    # E2CM_decay = (m1**2 + m2**2 - v) / 2.0 / m1
    E3CM_decay = (m1**2 + m3**2 - u) / 2.0 / m1
    E4CM_decay = (m1**2 + m4**2 - t) / 2.0 / m1

    # p2CM_decay = np.sqrt(E2CM_decay * E2CM_decay - m2**2)
    p3CM_decay = np.sqrt(E3CM_decay * E3CM_decay - m3**2)
    p4CM_decay = np.sqrt(E4CM_decay * E4CM_decay - m4**2)

    # Polar angle of P_3
    if "unit_c3" in samples.keys():
        c_theta3 = 2 * samples["unit_c3"] - 1
    elif "c3" in samples.keys():
        c_theta3 = samples["c3"]
    else:
        logger.debug("DEBUG: Could not find c3 samples, using uniform distribution instead.")
        c_theta3 = rng_interval(sample_size, -1, 1, rng=rng)

    phi3 = rng_interval(sample_size, 0.0, 2 * np.pi, rng=rng)

    # Azimuthal angle of P_4 wrt to P_3 (phi_34)
    if "unit_phi34" in samples.keys():
        phi34 = 2 * np.pi * samples["unit_phi34"]
    elif "phi34" in samples.keys():
        phi34 = samples["phi34"]
    else:
        logger.debug("DEBUG: Could not find phi34 samples, using uniform distribution instead.")
        phi34 = rng_interval(sample_size, 0, 2 * np.pi, rng=rng)

    # polar angle of P_4 wrt to P_3 is a known function of u and v
    c_theta34 = (t + u - m2**2 - m1**2 + 2 * E3CM_decay * E4CM_decay) / (2 * p3CM_decay * p4CM_decay)

    # p1
    P1CM_decay = Cfv.build_fourvec(m1 * np.ones(sample_size), np.zeros(sample_size), np.ones(sample_size), np.zeros(sample_size))
    # p3
    P3CM_decay = Cfv.build_fourvec(E3CM_decay, p3CM_decay, c_theta3, phi3)
    # p4 -- first in p3 along Z, then rotated to CM frame
    P4CM_decay = Cfv.rotationz(Cfv.rotationy_cos(Cfv.build_fourvec(E4CM_decay, p4CM_decay, c_theta34, phi34), c_theta3, sign=-1), phi3)
    # p2
    P2CM_decay = P1CM_decay - P4CM_decay - P3CM_decay

    # four-momenta in the LAB frame
    if boost:
        EN_LAB = boost["EP_LAB"]
        costN_LAB = boost["costP_LAB"]
        phiN_LAB = boost["phiP_LAB"]

        # Transform from CM into the LAB frame
        # Decaying neutrino
        P1LAB_decay = Cfv.Tinv(P1CM_decay, -np.sqrt(EN_LAB**2 - m1**2) / EN_LAB, costN_LAB, phiN_LAB)
        # Outgoing neutrino
        P2LAB_decay = Cfv.Tinv(P2CM_decay, -np.sqrt(EN_LAB**2 - m1**2) / EN_LAB, costN_LAB, phiN_LAB)
        # Outgoing lepton minus (3)
        P3LAB_decay = Cfv.Tinv(P3CM_decay, -np.sqrt(EN_LAB**2 - m1**2) / EN_LAB, costN_LAB, phiN_LAB)
        # Outgoing lepton plus (4)
        P4LAB_decay = Cfv.Tinv(P4CM_decay, -np.sqrt(EN_LAB**2 - m1**2) / EN_LAB, costN_LAB, phiN_LAB)

        return P1LAB_decay, P2LAB_decay, P3LAB_decay, P4LAB_decay

    # four-momenta in the parent particle rest frame
    else:
        return P1CM_decay, P2CM_decay, P3CM_decay, P4CM_decay
