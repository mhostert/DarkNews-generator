import copy
import logging

import numpy as np

logger = logging.getLogger("logger." + __name__)

from DarkNews import const
from DarkNews.const import MZBOSON, Sqrt, eQED


def upscattering_dxsec_dQ2(x_phase_space, process, diagrams=["total"]):
    """
    Computes the differential cross section for upscattering in cm2

    Args:
        x_phase_space (list): a list of arrays with [s,t,u] variables
        process (DarkNews.processes.UpscatteringProcess): object reprensenting a given upscattering process.
        diagrams (list, optional): specify what diagrams to include.
                                    all -- returns a dictionary with all the separate contributions to the xsecs
                                    separating diagrams with Z', Z, S, etc.

                                    NC_SQR

                                    KinMix_SQR
                                    KinMix_NC_inter

                                    MassMix_SQR
                                    MassMix_NC_inter
                                    KinMix_MassMix_inter

                                    TMM_SQR

                                    Scalar_SQR
                                    Scalar_NC_inter
                                    Scalar_KinMix_inter
                                    Scalar_MassMix_inter

                                    total

    Raises:
        ValueError: if HNL type not recognized

    Returns:
        numpy.ndarray or dict: either an array with the differential xsec in cm2 at each phase-space point
                or a dictioary of such values for each diagram.
    """

    # kinematics
    s, t, u = x_phase_space
    Q2 = -t

    # hadronic target
    target = process.target

    # masses
    M = process.target.mass
    Z = target.Z
    mHNL = process.m_ups
    mzprime = process.mzprime
    MSCALAR = process.mhprime

    k1k2 = (s - M**2) / 2
    k1k3 = -(t - mHNL**2) / 2
    k1k4 = (-u + M**2) / 2
    k2k3 = (-u + M**2 + mHNL**2) / 2
    k2k4 = (-t + M**2 + M**2) / 2
    k3k4 = (s - M**2 - mHNL**2) / 2

    # Numerically stable rewrites of dot-product combinations that appear throughout
    # the (machine-generated) amplitudes below. Each individual term is O(s), while the
    # combination is only O(t) or O(mHNL^2). At high energy and small momentum transfer
    # -- s ~ 1e8 GeV^2 with Q2 ~ 1e-17 GeV^2 -- evaluating them literally loses every
    # significant digit and the cross section can even come out negative. The
    # identities follow from s + t + u = 2 M^2 + mHNL^2 for a massless projectile:
    #     k1k2 - k1k4 - k2k3 + k3k4       == -t
    #     -k1k2 + k1k4 + k2k3 - k3k4      == t
    #     2 k1k2 - 2 k1k4 - k2k3 + k3k4   == mHNL^2 / 2 - 3 t / 2
    comb_mt = -t
    comb_t = t
    comb_2 = mHNL**2 / 2 - 1.5 * t

    k1vec = np.sqrt(s) / 2 * const.kallen_sqrt(1, 0.0, M**2 / s)
    k3vec = np.sqrt(s) / 2 * const.kallen_sqrt(1, mHNL**2 / s, M**2 / s)
    E1 = (s - M**2) / (2 * np.sqrt(s))
    E2 = (s + M**2) / (2 * np.sqrt(s))
    E3 = (s + mHNL**2 - M**2) / (2 * np.sqrt(s))
    # E4 = (s + M**2 - mHNL**2)/(2*np.sqrt(s))
    c3 = (t - (mHNL**2 - 2 * E1 * E3)) / (2 * k1vec * k3vec)

    # upscattered HNL helicity
    # k3s = 0
    k2s = E2 * k3vec / mHNL + k1vec * E3 / mHNL * c3
    # k1s literally reads E1*k3vec/mHNL - k1vec*E3*c3/mHNL. Because the projectile is
    # massless, k1vec == E1 exactly, so this is (E1/mHNL) * (k3vec - E3 c3) -- and for a
    # relativistic HNL k3vec -> E3 and c3 -> 1, so the bracket is a near-total
    # cancellation. Substituting c3 and using k3vec^2 - E3^2 = -mHNL^2 gives the
    # algebraically identical but well-conditioned form below.
    k1s = -(mHNL**2 * (2 * E1 - E3) + E3 * t) / (2 * mHNL * k3vec)
    k4s = k3vec / mHNL * (E1 + E2)

    # if projectile helicity is included
    # (currently assuming massless projectiles, so no need)
    # k1s1 = 0
    # k2s1 = k1vec/m1*(E1 + E2)
    # k3s1 = E3*k1vec/m1 - k3vec*E1/m1*c3
    # k4s1 = k1vec/m1*E4 + E1/m1*k3vec*c3

    # vertices
    Chad = process.Chad
    Cprimehad = process.Cprimehad
    Vhad = process.Vhad
    Shad = process.Shad
    Cij = process.Cij
    Cji = process.Cji
    Vij = process.Vij
    Vji = process.Vji
    Sij = process.Sij
    Sji = process.Sji
    Tij = process.Tij
    # Tji = process.Tji
    # legacy!
    dip = process.Tij

    h = process.h_upscattered

    # Form factors
    if target.is_nucleus:
        FFf1 = target.F1_EM(Q2)
        FFf2 = 0.0
        FFga = 0.0  # noqa: F841  (EM axial FF is identically zero; kept for documentation)
        FFgp = 0.0  # noqa: F841  (EM pseudoscalar FF is identically zero; kept for documentation)

        FFNCf1 = target.F1_NC(Q2)
        FFNCf2 = 0.0
        FFNCga = 0.0
        FFNCgp = 0.0

        FFscalar = FFf1

    elif target.is_nucleon:
        FFf1 = target.F1_EM(Q2)
        FFf2 = target.F2_EM(Q2)
        FFga = 0.0  # noqa: F841  (EM axial FF is identically zero; kept for documentation)
        FFgp = 0.0  # noqa: F841  (EM pseudoscalar FF is identically zero; kept for documentation)

        FFNCf1 = target.F1_NC(Q2)
        FFNCf2 = target.F2_NC(Q2)
        # Antineutrino projectiles: |M|^2 = L_{mu nu} H^{mu nu}, and going nu -> nubar
        # flips the sign of the ANTISYMMETRIC (epsilon-tensor) part of the leptonic
        # tensor. Contracting, that flips exactly the terms linear in the hadronic axial
        # current -- the parity-odd F1 x F3 interference -- while leaving F1^2 and F3^2
        # alone. Flipping the hadronic axial current instead is therefore equivalent, and
        # is a single sign here rather than a second set of amplitudes. This also covers
        # the DIS regime, whose struck quark reaches the same expressions through
        # _StruckQuark.F3_NC.
        FFNCga = target.F3_NC(Q2) * process.projectile_axial_sign
        FFNCgp = 0.0

        FFscalar = FFf1

    else:
        logger.error("upscattering on a lepton not implemented.")

    ## Spin summed (but not averaged) matrix elements from MATHEMATICA
    # |M|^2 = | M_SM + M_kinmix + M_massmix|^2
    if process.TheoryModel.HNLtype == "majorana":
        # SM NC SQR
        def Lmunu_Hmunu_NC_SQR():
            return (
                Chad
                * Chad
                * Cij
                * Cji
                * (
                    16 * FFNCga * FFNCgp * (mHNL * mHNL) * (-(mHNL * mHNL) + t)
                    + (4 * (FFNCgp * FFNCgp) * (mHNL * mHNL) * t * (-(mHNL * mHNL) + t)) / (M * M)
                    - 8 * FFNCf1 * FFNCf2 * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                    + 8 * (FFNCf1 * FFNCf1) * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                    + 8
                    * (FFNCga * FFNCga)
                    * (2 * (M * M * M * M) + 2 * (s * s) + 4 * (M * M) * (mHNL * mHNL - s - t) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                    - (
                        FFNCf2
                        * FFNCf2
                        * (
                            4 * (M * M * M * M) * t
                            + 4 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * t * (s + t))
                            + t * (mHNL * mHNL * mHNL * mHNL + 4 * s * (s + t) - mHNL * mHNL * (4 * s + t))
                        )
                    )
                    / (M * M)
                    + (
                        16
                        * FFNCf1
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    / (s * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s)))
                    + (
                        16
                        * FFNCf2
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    / (s * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s)))
                )
            ) / (2.0 * ((MZBOSON * MZBOSON - t) * (MZBOSON * MZBOSON - t)))

        # kinetic mixing term SQR
        def Lmunu_Hmunu_KinMix_SQR():
            # return ((-8*FFf1*FFf2*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + 8*(FFf1*FFf1)*(M*M)*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) - FFf2*FFf2*(4*(M*M*M*M)*t + 4*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*t*(s + t)) + t*(mHNL*mHNL*mHNL*mHNL + 4*s*(s + t) - mHNL*mHNL*(4*s + t))))*(Vhad*Vhad)*Vij*Vji)/(2.*(M*M)*((mzprime*mzprime - t)*(mzprime*mzprime - t)))
            return (
                (
                    -(
                        FFf2
                        * FFf2
                        * (
                            s
                            * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                            * (
                                4 * (M * M) * (mHNL * mHNL * mHNL * mHNL)
                                + (2 * (M * M) + mHNL * mHNL - 2 * s) * (2 * (M * M) + mHNL * mHNL - 2 * s) * t
                                - (8 * (M * M) + mHNL * mHNL - 4 * s) * (t * t)
                            )
                            + h
                            * (
                                4 * (M * M) * (mHNL * mHNL * mHNL * mHNL) * (M * M + mHNL * mHNL - s)
                                + (2 * (M * M) - 4 * M * mHNL + mHNL * mHNL - 2 * s)
                                * (2 * (M * M) + 4 * M * mHNL + mHNL * mHNL - 2 * s)
                                * (M * M + mHNL * mHNL - s)
                                * t
                                - (
                                    8 * (M * M * M * M)
                                    + mHNL * mHNL * mHNL * mHNL
                                    - 3 * (mHNL * mHNL) * s
                                    + 4 * (s * s)
                                    - 3 * (M * M) * (3 * (mHNL * mHNL) + 4 * s)
                                )
                                * (t * t)
                            )
                        )
                    )
                    - 8
                    * FFf1
                    * FFf2
                    * (M * M)
                    * (
                        s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                        + h * (mHNL * mHNL - 2 * t) * (mHNL * mHNL * mHNL * mHNL - s * t + M * M * (mHNL * mHNL + t) - mHNL * mHNL * (s + t))
                    )
                    + 8
                    * (FFf1 * FFf1)
                    * (M * M)
                    * (
                        s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                        + h
                        * (
                            2 * (M * M * M * M * M * M)
                            - 2 * ((mHNL * mHNL - s) * (mHNL * mHNL - s)) * s
                            - 2 * (M * M * M * M) * (mHNL * mHNL + 3 * s)
                            + (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * s - 2 * (s * s)) * t
                            - (mHNL * mHNL + s) * (t * t)
                            + M * M * (6 * (s * s) + 2 * s * t + t * t + mHNL * mHNL * (-2 * s + t))
                        )
                    )
                )
                * (Vhad * Vhad)
                * Vij
                * Vji
            ) / (
                4.0
                * (M * M)
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * ((mzprime * mzprime - t) * (mzprime * mzprime - t))
            )

        # kinetic mixing + SM NC interference
        def Lmunu_Hmunu_KinMix_NC_inter():
            return (
                Chad
                * (
                    4
                    * FFf1
                    * (M * M)
                    * (
                        s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (
                            -(FFNCf2 * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t)))
                            + 2 * FFNCf1 * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                        )
                        + 2
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    + FFf2
                    * (
                        8
                        * FFNCga
                        * h
                        * (M * M)
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                        - s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (
                            4 * FFNCf1 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                            + FFNCf2
                            * (
                                4 * (M * M * M * M) * t
                                + 4 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * t * (s + t))
                                + t * (mHNL * mHNL * mHNL * mHNL + 4 * s * (s + t) - mHNL * mHNL * (4 * s + t))
                            )
                        )
                    )
                )
                * Vhad
                * (Cji * Vij + Cij * Vji)
            ) / (
                M
                * M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * (MZBOSON * MZBOSON - t)
                * (-(mzprime * mzprime) + t)
            )

        # mass mixing + SM NC interference
        def Lmunu_Hmunu_MassMix_NC_inter():
            return -(
                (
                    Sqrt(Chad * Cprimehad)
                    * (
                        4
                        * FFf1
                        * (M * M)
                        * (
                            s
                            * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                            * (
                                -(FFNCf2 * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t)))
                                + 2 * FFNCf1 * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                            )
                            + 2
                            * FFNCga
                            * h
                            * (
                                2 * (M * M * M * M) * t
                                + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                                + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                            )
                        )
                        + FFf2
                        * (
                            8
                            * FFNCga
                            * h
                            * (M * M)
                            * (
                                2 * (M * M * M * M) * t
                                + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                                + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                            )
                            - s
                            * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                            * (
                                4 * FFNCf1 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                                + FFNCf2
                                * (
                                    4 * (M * M * M * M) * t
                                    + 4 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * t * (s + t))
                                    + t * (mHNL * mHNL * mHNL * mHNL + 4 * s * (s + t) - mHNL * mHNL * (4 * s + t))
                                )
                            )
                        )
                    )
                    * Vhad
                    * (Cji * Vij + Cij * Vji)
                )
                / (
                    M
                    * M
                    * s
                    * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                    * (MZBOSON * MZBOSON - t)
                    * (-(mzprime * mzprime) + t)
                )
            )

        # kinetic mixing + mass mixing interference
        def Lmunu_Hmunu_KinMix_MassMix_inter():
            return (
                Cprimehad
                * (
                    4
                    * FFf1
                    * (M * M)
                    * (
                        s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (
                            -(FFNCf2 * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t)))
                            + 2 * FFNCf1 * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                        )
                        + 2
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    + FFf2
                    * (
                        8
                        * FFNCga
                        * h
                        * (M * M)
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                        - s
                        * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                        * (
                            4 * FFNCf1 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                            + FFNCf2
                            * (
                                4 * (M * M * M * M) * t
                                + 4 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * t * (s + t))
                                + t * (mHNL * mHNL * mHNL * mHNL + 4 * s * (s + t) - mHNL * mHNL * (4 * s + t))
                            )
                        )
                    )
                )
                * Vhad
                * Vij
                * Vji
            ) / (
                M
                * M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * ((mzprime * mzprime - t) * (mzprime * mzprime - t))
            )

        # mass mixing term SQR
        def Lmunu_Hmunu_MassMix_SQR():
            return (
                Cprimehad
                * Cprimehad
                * (
                    16 * FFNCga * FFNCgp * (mHNL * mHNL) * (-(mHNL * mHNL) + t)
                    + (4 * (FFNCgp * FFNCgp) * (mHNL * mHNL) * t * (-(mHNL * mHNL) + t)) / (M * M)
                    - 8 * FFNCf1 * FFNCf2 * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * (t * t))
                    + 8 * (FFNCf1 * FFNCf1) * (2 * (M * M * M * M) - 4 * (M * M) * s + 2 * (s * s) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                    + 8
                    * (FFNCga * FFNCga)
                    * (2 * (M * M * M * M) + 2 * (s * s) + 4 * (M * M) * (mHNL * mHNL - s - t) + 2 * s * t + t * t - mHNL * mHNL * (2 * s + t))
                    - (
                        FFNCf2
                        * FFNCf2
                        * (
                            4 * (M * M * M * M) * t
                            + 4 * (M * M) * (mHNL * mHNL * mHNL * mHNL + mHNL * mHNL * t - 2 * t * (s + t))
                            + t * (mHNL * mHNL * mHNL * mHNL + 4 * s * (s + t) - mHNL * mHNL * (4 * s + t))
                        )
                    )
                    / (M * M)
                    + (
                        16
                        * FFNCf1
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    / (s * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s)))
                    + (
                        16
                        * FFNCf2
                        * FFNCga
                        * h
                        * (
                            2 * (M * M * M * M) * t
                            + t * (-(mHNL * mHNL * mHNL * mHNL) + mHNL * mHNL * (-s + t) + s * (2 * s + t))
                            + M * M * (4 * (mHNL * mHNL * mHNL * mHNL) - 3 * (mHNL * mHNL) * t - t * (4 * s + t))
                        )
                    )
                    / (s * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s)))
                )
                * Vij
                * Vji
            ) / (2.0 * ((mzprime * mzprime - t) * (mzprime * mzprime - t)))

        # transition magnetic moment
        def Lmunu_Hmunu_TMM_SQR():
            return (
                (dip) ** (2)
                * (eQED) ** (2)
                * (M) ** (-2)
                * ((M) ** (4) + (((mHNL) ** (2) + -1 * s) ** (2) + -2 * (M) ** (2) * ((mHNL) ** (2) + s))) ** (-1 / 2)
                * (t) ** (-2)
                * (
                    (FFf2) ** (2)
                    * t
                    * (
                        ((M) ** (4) + (((mHNL) ** (2) + -1 * s) ** (2) + -2 * (M) ** (2) * ((mHNL) ** (2) + s))) ** (1 / 2)
                        * (
                            -4 * (M) ** (2) * (mHNL) ** (4)
                            + (
                                4 * ((M) ** (2) + -1 * s) * ((M) ** (2) + ((mHNL) ** (2) + -1 * s)) * t
                                + (-1 * ((mHNL) ** (2) + -4 * s) * (t) ** (2) + (t) ** (3))
                            )
                        )
                        + h
                        * (
                            4 * (M) ** (2) * (mHNL) ** (4) * ((M) ** (2) + ((mHNL) ** (2) + -1 * s))
                            + (
                                -4 * ((M) ** (2) + -1 * s) * ((M + -1 * mHNL) ** (2) + -1 * s) * ((M + mHNL) ** (2) + -1 * s) * t
                                + (
                                    -1 * ((M) ** (2) + ((mHNL) ** (2) + -1 * s)) * ((mHNL) ** (2) + 4 * s) * (t) ** (2)
                                    + (-1 * (M) ** (2) + ((mHNL) ** (2) + s)) * (t) ** (3)
                                )
                            )
                        )
                    )
                    + (
                        8
                        * FFf1
                        * FFf2
                        * (M) ** (2)
                        * t
                        * (
                            ((M) ** (4) + (((mHNL) ** (2) + -1 * s) ** (2) + -2 * (M) ** (2) * ((mHNL) ** (2) + s))) ** (1 / 2)
                            * (-2 * (mHNL) ** (4) + ((mHNL) ** (2) * t + (t) ** (2)))
                            + h
                            * (2 * (mHNL) ** (2) + -1 * t)
                            * ((mHNL) ** (4) + (-1 * s * t + ((M) ** (2) * ((mHNL) ** (2) + t) + -1 * (mHNL) ** (2) * (s + t))))
                        )
                        + 8
                        * (FFf1) ** (2)
                        * (M) ** (2)
                        * (
                            h
                            * (
                                2 * (M) ** (2) * (mHNL) ** (4) * ((M) ** (2) + ((mHNL) ** (2) + -1 * s))
                                + (
                                    ((M) ** (2) + ((mHNL) ** (2) + -1 * s))
                                    * (2 * (M) ** (4) + ((mHNL) ** (4) + (-2 * (mHNL) ** (2) * s + (2 * (s) ** (2) + -4 * (M) ** (2) * ((mHNL) ** (2) + s)))))
                                    * t
                                    + (
                                        -2 * (M) ** (4)
                                        + (-1 * (mHNL) ** (4) + ((mHNL) ** (2) * s + (-2 * (s) ** (2) + (M) ** (2) * (3 * (mHNL) ** (2) + 4 * s))))
                                    )
                                    * (t) ** (2)
                                )
                            )
                            + ((M) ** (4) + (((mHNL) ** (2) + -1 * s) ** (2) + -2 * (M) ** (2) * ((mHNL) ** (2) + s))) ** (1 / 2)
                            * (
                                -2 * (M) ** (4) * t
                                + (
                                    t * (-1 * (mHNL) ** (4) + (-2 * s * (s + t) + (mHNL) ** (2) * (2 * s + t)))
                                    + 2 * (M) ** (2) * (-1 * (mHNL) ** (4) + t * (2 * s + t))
                                )
                            )
                        )
                    )
                )
                * (Z) ** (2)
            )

        # scalar term SQR ########FIX-ME THESE ARE ALL STILL DIRAC vvvvvvv ########
        def Lmunu_Hmunu_Scalar_SQR():
            return (
                FFscalar
                * FFscalar
                * (Shad * Shad)
                * Sij
                * Sji
                * (4 * (M * M) - t)
                * (
                    s * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s)) * (mHNL * mHNL - t)
                    + h * (mHNL * mHNL * mHNL * mHNL - s * t + M * M * (mHNL * mHNL + t) - mHNL * mHNL * (s + t))
                )
            ) / (
                s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * ((MSCALAR * MSCALAR - t) * (MSCALAR * MSCALAR - t))
            )

        # scalar + SM NC term
        def Lmunu_Hmunu_Scalar_NC_inter():
            return (
                Chad
                * Cij
                * FFscalar
                * mHNL
                * Shad
                * Sij
                * (4 * FFNCf1 * (M * M) + FFNCf2 * t)
                * (
                    s
                    * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                    * (2 * (M * M) + mHNL * mHNL - 2 * s - t)
                    + h
                    * (2 * (M * M * M * M) + mHNL * mHNL * mHNL * mHNL + M * M * (-(mHNL * mHNL) - 4 * s + t) - mHNL * mHNL * (3 * s + t) + s * (2 * s + 3 * t))
                )
            ) / (
                M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * (MSCALAR * MSCALAR - t)
                * (-(MZBOSON * MZBOSON) + t)
            )

        # scalar + kinetic mixing interference
        def Lmunu_Hmunu_Scalar_KinMix_inter():
            return (
                FFscalar
                * mHNL
                * Shad
                * Sij
                * (4 * FFf1 * (M * M) + FFf2 * t)
                * (
                    s
                    * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                    * (2 * (M * M) + mHNL * mHNL - 2 * s - t)
                    + h
                    * (2 * (M * M * M * M) + mHNL * mHNL * mHNL * mHNL + M * M * (-(mHNL * mHNL) - 4 * s + t) - mHNL * mHNL * (3 * s + t) + s * (2 * s + 3 * t))
                )
                * Vhad
                * Vij
            ) / (
                M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * (MSCALAR * MSCALAR - t)
                * (-(mzprime * mzprime) + t)
            )

        # scalar + mass mixing interference
        def Lmunu_Hmunu_Scalar_MassMix_inter():
            return (
                Cprimehad
                * Cij
                * FFscalar
                * mHNL
                * Shad
                * Sij
                * (4 * FFNCf1 * (M * M) + FFNCf2 * t)
                * (
                    s
                    * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                    * (2 * (M * M) + mHNL * mHNL - 2 * s - t)
                    + h
                    * (2 * (M * M * M * M) + mHNL * mHNL * mHNL * mHNL + M * M * (-(mHNL * mHNL) - 4 * s + t) - mHNL * mHNL * (3 * s + t) + s * (2 * s + 3 * t))
                )
            ) / (
                M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * (MSCALAR * MSCALAR - t)
                * (-(MZBOSON * MZBOSON) + t)
            )

    elif process.TheoryModel.HNLtype == "dirac":
        # SM NC SQR
        def Lmunu_Hmunu_NC_SQR():
            return -(
                (
                    Chad
                    * Chad
                    * Cij
                    * Cji
                    * (
                        -8 * ((FFNCf1 - FFNCga) * (FFNCf1 - FFNCga) * k1k4 * k2k3 + (FFNCf1 + FFNCga) * (FFNCf1 + FFNCga) * k1k2 * k3k4) * (M * M)
                        + 8 * (FFNCf1 - FFNCga) * (FFNCf1 + FFNCga) * k1k3 * (M * M * M * M)
                        + 8
                        * h
                        * (M * M)
                        * (
                            FFNCga * (-2 * FFNCf1 * k1k4 * k2s + FFNCgp * k1s * (k2k3 - k3k4) + 2 * FFNCf1 * k1k2 * k4s + FFNCgp * k1k3 * (-k2s + k4s))
                            + FFNCf1 * FFNCf1 * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M))
                            + FFNCga * FFNCga * (k1k4 * k2s + k1k2 * k4s + k1s * (M * M))
                        )
                        * mHNL
                        + 4 * FFNCgp * (2 * FFNCga * (k1k2 - k1k4) * (M * M) + FFNCgp * k1k3 * (-k2k4 + M * M)) * (mHNL * mHNL)
                        + 4 * (FFNCgp * FFNCgp) * h * k1s * (-k2k4 + M * M) * (mHNL * mHNL * mHNL)
                        + FFNCf2
                        * FFNCf2
                        * (
                            -4 * k1k3 * (k1k2 * k1k4 + k2k3 * k3k4 + k1k3 * (M * M))
                            + 2
                            * h
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                            * mHNL
                            + (4 * k1k2 * k1k4 + k1k3 * (k2k4 + 3 * (M * M))) * (mHNL * mHNL)
                            - h * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)) * (mHNL * mHNL * mHNL)
                        )
                        + 4
                        * FFNCf2
                        * (
                            FFNCf1 * (M * M) * (2 * k1k3 * (comb_t) + h * (k1s * (comb_2) + k1k3 * (-k2s + k4s)) * mHNL + (k1k2 - k1k4) * (mHNL * mHNL))
                            + 2
                            * FFNCga
                            * (M * M)
                            * (-(k1k3 * (k1k2 + k1k4 + k2k3 + k3k4)) + h * ((k1k2 + k1k4) * k1s + k1k3 * (k2s + k4s)) * mHNL + (k1k2 + k1k4) * (mHNL * mHNL))
                            + FFNCgp
                            * h
                            * mHNL
                            * (
                                k1k4 * k1s * k2k3
                                - k1k3 * k1k4 * k2s
                                - k1k2 * k1s * k3k4
                                - k1k3 * k2s * k3k4
                                + k1k2 * k1k3 * k4s
                                + k1k3 * k2k3 * k4s
                                + (k1k4 * k2s - k1k2 * k4s) * (mHNL * mHNL)
                            )
                        )
                    )
                )
                / (M * M * ((MZBOSON * MZBOSON - t) * (MZBOSON * MZBOSON - t)))
            )

        # kinetic mixing term SQR
        def Lmunu_Hmunu_KinMix_SQR():
            # return ((-(FFf2*FFf2*(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(4*(M*M)*(mHNL*mHNL*mHNL*mHNL) + (2*(M*M) + mHNL*mHNL - 2*s)*(2*(M*M) + mHNL*mHNL - 2*s)*t - (8*(M*M) + mHNL*mHNL - 4*s)*(t*t)) + h*(4*(M*M)*(mHNL*mHNL*mHNL*mHNL)*(M*M + mHNL*mHNL - s) + (2*(M*M) - 4*M*mHNL + mHNL*mHNL - 2*s)*(2*(M*M) + 4*M*mHNL + mHNL*mHNL - 2*s)*(M*M + mHNL*mHNL - s)*t - (8*(M*M*M*M) + mHNL*mHNL*mHNL*mHNL - 3*(mHNL*mHNL)*s + 4*(s*s) - 3*(M*M)*(3*(mHNL*mHNL) + 4*s))*(t*t)))) - 8*FFf1*FFf2*(M*M)*(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + h*(mHNL*mHNL - 2*t)*(mHNL*mHNL*mHNL*mHNL - s*t + M*M*(mHNL*mHNL + t) - mHNL*mHNL*(s + t))) + 8*(FFf1*FFf1)*(M*M)*(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) + h*(2*(M*M*M*M*M*M) - 2*((mHNL*mHNL - s)*(mHNL*mHNL - s))*s - 2*(M*M*M*M)*(mHNL*mHNL + 3*s) + (mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*s - 2*(s*s))*t - (mHNL*mHNL + s)*(t*t) + M*M*(6*(s*s) + 2*s*t + t*t + mHNL*mHNL*(-2*s + t)))))*(Vhad*Vhad)*Vij*Vji)/(4.*(M*M)*s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*((mzprime*mzprime - t)*(mzprime*mzprime - t)))
            # return ((-8*FFf1*FFf2*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + 8*(FFf1*FFf1)*(M*M)*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) - FFf2*FFf2*(4*(M*M*M*M)*t + 4*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*t*(s + t)) + t*(mHNL*mHNL*mHNL*mHNL + 4*s*(s + t) - mHNL*mHNL*(4*s + t))))*(Vhad*Vhad)*Vij*Vji)/(2.*(M*M)*((mzprime*mzprime - t)*(mzprime*mzprime - t)))
            return -(
                (
                    (
                        8 * (FFf1 * FFf1) * (M * M) * (-(k1k4 * k2k3) - k1k2 * k3k4 + k1k3 * (M * M) + h * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M)) * mHNL)
                        + 4 * FFf1 * FFf2 * (M * M) * (2 * k1k3 * (comb_t) + h * (k1s * (comb_2) + k1k3 * (-k2s + k4s)) * mHNL + (k1k2 - k1k4) * (mHNL * mHNL))
                        + FFf2
                        * FFf2
                        * (
                            -4 * k1k3 * (k1k2 * k1k4 + k2k3 * k3k4 + k1k3 * (M * M))
                            + 2
                            * h
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                            * mHNL
                            + (4 * k1k2 * k1k4 + k1k3 * (k2k4 + 3 * (M * M))) * (mHNL * mHNL)
                            - h * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)) * (mHNL * mHNL * mHNL)
                        )
                    )
                    * (Vhad * Vhad)
                    * Vij
                    * Vji
                )
                / (M * M * ((mzprime * mzprime - t) * (mzprime * mzprime - t)))
            )

        # kinetic mixing + SM NC interference
        def Lmunu_Hmunu_KinMix_NC_inter():
            return (
                -2
                * Chad
                * Cij
                * (
                    2
                    * FFf1
                    * (M * M)
                    * (
                        2 * FFNCf2 * k1k3 * (comb_mt)
                        + 4 * (FFNCf1 * k1k4 * k2k3 - FFNCga * k1k4 * k2k3 + FFNCf1 * k1k2 * k3k4 + FFNCga * k1k2 * k3k4 - FFNCf1 * k1k3 * (M * M))
                        + h
                        * (
                            4 * FFNCga * k1k4 * k2s
                            + FFNCf2 * k1s * (-2 * k1k2 + 2 * k1k4 + k2k3 - k3k4)
                            + FFNCf2 * k1k3 * (k2s - k4s)
                            - 4 * FFNCga * k1k2 * k4s
                            - 4 * FFNCf1 * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M))
                        )
                        * mHNL
                        + FFNCf2 * (-k1k2 + k1k4) * (mHNL * mHNL)
                    )
                    + FFf2
                    * (
                        4
                        * k1k3
                        * (FFNCf2 * (k1k2 * k1k4 + k2k3 * k3k4) + (FFNCf2 * k1k3 + FFNCf1 * (comb_mt) + FFNCga * (k1k2 + k1k4 + k2k3 + k3k4)) * (M * M))
                        - 2
                        * h
                        * (
                            FFNCgp * (k1k4 * (k1s * k2k3 - k1k3 * k2s) - (k1k2 * k1s + k1k3 * k2s) * k3k4 + k1k3 * (k1k2 + k2k3) * k4s)
                            + (2 * FFNCga * (k1k2 + k1k4) * k1s + FFNCf1 * k1s * (comb_2) + FFNCf1 * k1k3 * (-k2s + k4s) + 2 * FFNCga * k1k3 * (k2s + k4s))
                            * (M * M)
                            + FFNCf2
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                        )
                        * mHNL
                        - (FFNCf2 * (4 * k1k2 * k1k4 + k1k3 * k2k4) + (3 * FFNCf2 * k1k3 + 2 * FFNCf1 * (k1k2 - k1k4) + 4 * FFNCga * (k1k2 + k1k4)) * (M * M))
                        * (mHNL * mHNL)
                        + h
                        * (-2 * FFNCgp * k1k4 * k2s + 2 * FFNCgp * k1k2 * k4s + FFNCf2 * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)))
                        * (mHNL * mHNL * mHNL)
                    )
                )
                * Vhad
                * Vij
            ) / (M * M * (MZBOSON * MZBOSON - t) * (-(mzprime * mzprime) + t))

        # mass mixing + SM NC interference
        def Lmunu_Hmunu_MassMix_NC_inter():
            return (
                -2
                * Cij
                * Sqrt(Chad * Cprimehad)
                * (
                    2
                    * FFf1
                    * (M * M)
                    * (
                        2 * FFNCf2 * k1k3 * (comb_mt)
                        + 4 * (FFNCf1 * k1k4 * k2k3 - FFNCga * k1k4 * k2k3 + FFNCf1 * k1k2 * k3k4 + FFNCga * k1k2 * k3k4 - FFNCf1 * k1k3 * (M * M))
                        + h
                        * (
                            4 * FFNCga * k1k4 * k2s
                            + FFNCf2 * k1s * (-2 * k1k2 + 2 * k1k4 + k2k3 - k3k4)
                            + FFNCf2 * k1k3 * (k2s - k4s)
                            - 4 * FFNCga * k1k2 * k4s
                            - 4 * FFNCf1 * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M))
                        )
                        * mHNL
                        + FFNCf2 * (-k1k2 + k1k4) * (mHNL * mHNL)
                    )
                    + FFf2
                    * (
                        4
                        * k1k3
                        * (FFNCf2 * (k1k2 * k1k4 + k2k3 * k3k4) + (FFNCf2 * k1k3 + FFNCf1 * (comb_mt) + FFNCga * (k1k2 + k1k4 + k2k3 + k3k4)) * (M * M))
                        - 2
                        * h
                        * (
                            FFNCgp * (k1k4 * (k1s * k2k3 - k1k3 * k2s) - (k1k2 * k1s + k1k3 * k2s) * k3k4 + k1k3 * (k1k2 + k2k3) * k4s)
                            + (2 * FFNCga * (k1k2 + k1k4) * k1s + FFNCf1 * k1s * (comb_2) + FFNCf1 * k1k3 * (-k2s + k4s) + 2 * FFNCga * k1k3 * (k2s + k4s))
                            * (M * M)
                            + FFNCf2
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                        )
                        * mHNL
                        - (FFNCf2 * (4 * k1k2 * k1k4 + k1k3 * k2k4) + (3 * FFNCf2 * k1k3 + 2 * FFNCf1 * (k1k2 - k1k4) + 4 * FFNCga * (k1k2 + k1k4)) * (M * M))
                        * (mHNL * mHNL)
                        + h
                        * (-2 * FFNCgp * k1k4 * k2s + 2 * FFNCgp * k1k2 * k4s + FFNCf2 * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)))
                        * (mHNL * mHNL * mHNL)
                    )
                )
                * Vhad
                * Vij
            ) / (M * M * (MZBOSON * MZBOSON - t) * (-(mzprime * mzprime) + t))

        # kinetic mixing + mass mixing interference
        def Lmunu_Hmunu_KinMix_MassMix_inter():
            return (
                2
                * Cij
                * Cprimehad
                * (
                    2
                    * FFf1
                    * (M * M)
                    * (
                        2 * FFNCf2 * k1k3 * (comb_mt)
                        + 4 * (FFNCf1 * k1k4 * k2k3 - FFNCga * k1k4 * k2k3 + FFNCf1 * k1k2 * k3k4 + FFNCga * k1k2 * k3k4 - FFNCf1 * k1k3 * (M * M))
                        + h
                        * (
                            4 * FFNCga * k1k4 * k2s
                            + FFNCf2 * k1s * (-2 * k1k2 + 2 * k1k4 + k2k3 - k3k4)
                            + FFNCf2 * k1k3 * (k2s - k4s)
                            - 4 * FFNCga * k1k2 * k4s
                            - 4 * FFNCf1 * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M))
                        )
                        * mHNL
                        + FFNCf2 * (-k1k2 + k1k4) * (mHNL * mHNL)
                    )
                    + FFf2
                    * (
                        4
                        * k1k3
                        * (FFNCf2 * (k1k2 * k1k4 + k2k3 * k3k4) + (FFNCf2 * k1k3 + FFNCf1 * (comb_mt) + FFNCga * (k1k2 + k1k4 + k2k3 + k3k4)) * (M * M))
                        - 2
                        * h
                        * (
                            FFNCgp * (k1k4 * (k1s * k2k3 - k1k3 * k2s) - (k1k2 * k1s + k1k3 * k2s) * k3k4 + k1k3 * (k1k2 + k2k3) * k4s)
                            + (2 * FFNCga * (k1k2 + k1k4) * k1s + FFNCf1 * k1s * (comb_2) + FFNCf1 * k1k3 * (-k2s + k4s) + 2 * FFNCga * k1k3 * (k2s + k4s))
                            * (M * M)
                            + FFNCf2
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                        )
                        * mHNL
                        - (FFNCf2 * (4 * k1k2 * k1k4 + k1k3 * k2k4) + (3 * FFNCf2 * k1k3 + 2 * FFNCf1 * (k1k2 - k1k4) + 4 * FFNCga * (k1k2 + k1k4)) * (M * M))
                        * (mHNL * mHNL)
                        + h
                        * (-2 * FFNCgp * k1k4 * k2s + 2 * FFNCgp * k1k2 * k4s + FFNCf2 * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)))
                        * (mHNL * mHNL * mHNL)
                    )
                )
                * Vhad
                * Vij
            ) / (M * M * ((mzprime * mzprime - t) * (mzprime * mzprime - t)))

        # mass mixing term SQR
        def Lmunu_Hmunu_MassMix_SQR():
            return -(
                (
                    Cprimehad
                    * Cprimehad
                    * (
                        -8 * ((FFNCf1 - FFNCga) * (FFNCf1 - FFNCga) * k1k4 * k2k3 + (FFNCf1 + FFNCga) * (FFNCf1 + FFNCga) * k1k2 * k3k4) * (M * M)
                        + 8 * (FFNCf1 - FFNCga) * (FFNCf1 + FFNCga) * k1k3 * (M * M * M * M)
                        + 8
                        * h
                        * (M * M)
                        * (
                            FFNCga * (-2 * FFNCf1 * k1k4 * k2s + FFNCgp * k1s * (k2k3 - k3k4) + 2 * FFNCf1 * k1k2 * k4s + FFNCgp * k1k3 * (-k2s + k4s))
                            + FFNCf1 * FFNCf1 * (k1k4 * k2s + k1k2 * k4s - k1s * (M * M))
                            + FFNCga * FFNCga * (k1k4 * k2s + k1k2 * k4s + k1s * (M * M))
                        )
                        * mHNL
                        + 4 * FFNCgp * (2 * FFNCga * (k1k2 - k1k4) * (M * M) + FFNCgp * k1k3 * (-k2k4 + M * M)) * (mHNL * mHNL)
                        + 4 * (FFNCgp * FFNCgp) * h * k1s * (-k2k4 + M * M) * (mHNL * mHNL * mHNL)
                        + FFNCf2
                        * FFNCf2
                        * (
                            -4 * k1k3 * (k1k2 * k1k4 + k2k3 * k3k4 + k1k3 * (M * M))
                            + 2
                            * h
                            * (
                                -(k1k4 * k1s * k2k3)
                                + k1k3 * k1k4 * k2s
                                + k1k3 * k2s * k3k4
                                + k1k3 * k2k3 * k4s
                                + k1k2 * (2 * k1k4 * k1s - k1s * k3k4 + k1k3 * k4s)
                                + 2 * k1k3 * k1s * (M * M)
                            )
                            * mHNL
                            + (4 * k1k2 * k1k4 + k1k3 * (k2k4 + 3 * (M * M))) * (mHNL * mHNL)
                            - h * (-(k1s * k2k4) + 2 * k1k4 * k2s + 2 * k1k2 * k4s + k1s * (M * M)) * (mHNL * mHNL * mHNL)
                        )
                        + 4
                        * FFNCf2
                        * (
                            FFNCf1 * (M * M) * (2 * k1k3 * (comb_t) + h * (k1s * (comb_2) + k1k3 * (-k2s + k4s)) * mHNL + (k1k2 - k1k4) * (mHNL * mHNL))
                            + 2
                            * FFNCga
                            * (M * M)
                            * (-(k1k3 * (k1k2 + k1k4 + k2k3 + k3k4)) + h * ((k1k2 + k1k4) * k1s + k1k3 * (k2s + k4s)) * mHNL + (k1k2 + k1k4) * (mHNL * mHNL))
                            + FFNCgp
                            * h
                            * mHNL
                            * (
                                k1k4 * k1s * k2k3
                                - k1k3 * k1k4 * k2s
                                - k1k2 * k1s * k3k4
                                - k1k3 * k2s * k3k4
                                + k1k2 * k1k3 * k4s
                                + k1k3 * k2k3 * k4s
                                + (k1k4 * k2s - k1k2 * k4s) * (mHNL * mHNL)
                            )
                        )
                    )
                    * Vij
                    * Vji
                )
                / (M * M * ((mzprime * mzprime - t) * (mzprime * mzprime - t)))
            )

        # transition magnetic moment
        def Lmunu_Hmunu_TMM_SQR():
            # Pre-cancelled form. The machine-generated expression evaluated products
            # that are individually O(s^2 mHNL^2) but cancel down to O(s mHNL^2 t):
            # at s ~ 1e8 GeV^2 that destroys ~8 of the 16 available digits and can flip
            # the cross section negative. Expanding each form-factor bracket in (s, t)
            # up front (sympy) removes the cancellation. Algebraically identical to the
            # original -- see tests/test_dis.py for the equivalence check at moderate
            # energy and the positivity check at high energy.
            cross_poly = (
                8 * M**2 * h * k1s * mHNL**3 * t - 4 * M**2 * h * k1s * mHNL * t**2 - 4 * M**2 * mHNL**4 * t + 2 * M**2 * mHNL**2 * t**2 + 2 * M**2 * t**3
            )
            f1sq_poly = (
                -4 * M**6 * t
                + 8 * M**4 * h * k1s * mHNL**3
                - 4 * M**4 * h * k1s * mHNL * t
                + 8 * M**4 * h * k4s * mHNL * t
                - 4 * M**4 * mHNL**4
                + 8 * M**4 * s * t
                + 4 * M**4 * t**2
                + 4 * M**2 * h * k1s * mHNL * s * t
                + 4 * M**2 * h * k4s * mHNL**3 * t
                - 8 * M**2 * h * k4s * mHNL * s * t
                - 4 * M**2 * h * k4s * mHNL * t**2
                - 2 * M**2 * mHNL**4 * t
                + 4 * M**2 * mHNL**2 * s * t
                + 2 * M**2 * mHNL**2 * t**2
                - 4 * M**2 * s**2 * t
                - 4 * M**2 * s * t**2
            )
            f2sq_poly = (
                M**4 * t**2
                + 2 * M**2 * h * k1s * mHNL**3 * t
                - M**2 * h * k1s * mHNL * t**2
                - 2 * M**2 * h * k4s * mHNL * t**2
                - M**2 * mHNL**4 * t
                + M**2 * mHNL**2 * t**2
                - 2 * M**2 * s * t**2
                + h * k1s * mHNL**3 * t**2
                - h * k1s * mHNL * s * t**2
                - 0.5 * h * k1s * mHNL * t**3
                - h * k4s * mHNL**3 * t**2
                + 2 * h * k4s * mHNL * s * t**2
                + h * k4s * mHNL * t**3
                - mHNL**2 * s * t**2
                - 0.25 * mHNL**2 * t**3
                + s**2 * t**2
                + s * t**3
                + 0.25 * t**4
            )
            return (4 * (eQED * eQED) * (FFf1 * FFf2 * cross_poly + FFf1 * FFf1 * f1sq_poly + FFf2 * FFf2 * f2sq_poly) * (Tij * Tij) * (Z * Z)) / (
                M * M * (t * t)
            )

        # scalar term SQR
        def Lmunu_Hmunu_Scalar_SQR():
            return (4 * (FFscalar * FFscalar) * (k2k4 + M * M) * (k1k3 + h * k1s * mHNL) * (Shad * Shad) * Sij * Sji) / (
                (MSCALAR * MSCALAR - t) * (MSCALAR * MSCALAR - t)
            )

        # scalar + SM NC term
        def Lmunu_Hmunu_Scalar_NC_inter():
            return (
                -4
                * Chad
                * Cij
                * FFscalar
                * (
                    FFNCf2 * h * (k1k4 * k1s * k2k3 - k1k3 * k1k4 * k2s - k1k2 * k1s * k3k4 + k1k3 * k2s * k3k4 + k1k2 * k1k3 * k4s - k1k3 * k2k3 * k4s)
                    + FFNCf2 * (k1k4 * k2k3 - k1k2 * k3k4) * mHNL
                    + 2 * FFNCf1 * (M * M) * (h * k1s * (k2k3 + k3k4) - h * k1k3 * (k2s + k4s) + (k1k2 + k1k4) * mHNL)
                )
                * Shad
                * Sij
            ) / (M * (MSCALAR * MSCALAR - t) * (-(MZBOSON * MZBOSON) + t))

        # scalar + kinetic mixing interference
        def Lmunu_Hmunu_Scalar_KinMix_inter():
            return (
                -4
                * FFscalar
                * (
                    FFf2 * h * (k1k4 * k1s * k2k3 - k1k3 * k1k4 * k2s - k1k2 * k1s * k3k4 + k1k3 * k2s * k3k4 + k1k2 * k1k3 * k4s - k1k3 * k2k3 * k4s)
                    + FFf2 * (k1k4 * k2k3 - k1k2 * k3k4) * mHNL
                    + 2 * FFf1 * (M * M) * (h * k1s * (k2k3 + k3k4) - h * k1k3 * (k2s + k4s) + (k1k2 + k1k4) * mHNL)
                )
                * Shad
                * Sij
                * Vhad
                * Vij
            ) / (M * (MSCALAR * MSCALAR - t) * (-(mzprime * mzprime) + t))

        # scalar + mass mixing interference
        def Lmunu_Hmunu_Scalar_MassMix_inter():
            return (
                Cprimehad
                * Cij
                * FFscalar
                * mHNL
                * Shad
                * Sij
                * (4 * FFNCf1 * (M * M) + FFNCf2 * t)
                * (
                    s
                    * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                    * (2 * (M * M) + mHNL * mHNL - 2 * s - t)
                    + h
                    * (2 * (M * M * M * M) + mHNL * mHNL * mHNL * mHNL + M * M * (-(mHNL * mHNL) - 4 * s + t) - mHNL * mHNL * (3 * s + t) + s * (2 * s + 3 * t))
                )
            ) / (
                M
                * s
                * Sqrt((M * M * M * M + (mHNL * mHNL - s) * (mHNL * mHNL - s) - 2 * (M * M) * (mHNL * mHNL + s)) / (s * s))
                * (MSCALAR * MSCALAR - t)
                * (-(MZBOSON * MZBOSON) + t)
            )

    else:
        logger.error(f"Error! Could not find HNL type '{process.TheoryModel.HNLtype}'.")
        raise ValueError

    Lmunu_Hmunu = {}
    Lmunu_Hmunu["NC_SQR"] = Lmunu_Hmunu_NC_SQR
    if process.TheoryModel.has_vector_coupling:
        Lmunu_Hmunu["KinMix_SQR"] = Lmunu_Hmunu_KinMix_SQR
        Lmunu_Hmunu["KinMix_NC_inter"] = Lmunu_Hmunu_KinMix_NC_inter

    if process.TheoryModel.is_mass_mixed:
        Lmunu_Hmunu["MassMix_SQR"] = Lmunu_Hmunu_MassMix_SQR
        Lmunu_Hmunu["MassMix_NC_inter"] = Lmunu_Hmunu_MassMix_NC_inter

        if process.TheoryModel.has_vector_coupling:
            Lmunu_Hmunu["KinMix_MassMix_inter"] = Lmunu_Hmunu_KinMix_MassMix_inter

    if process.TheoryModel.has_TMM:
        Lmunu_Hmunu["TMM_SQR"] = Lmunu_Hmunu_TMM_SQR

    if process.TheoryModel.has_scalar_coupling:
        Lmunu_Hmunu["Scalar_SQR"] = Lmunu_Hmunu_Scalar_SQR
        Lmunu_Hmunu["Scalar_NC_inter"] = Lmunu_Hmunu_Scalar_NC_inter

        if process.TheoryModel.has_vector_coupling:
            Lmunu_Hmunu["Scalar_KinMix_inter"] = Lmunu_Hmunu_Scalar_KinMix_inter

        if process.TheoryModel.is_mass_mixed:
            Lmunu_Hmunu["Scalar_MassMix_inter"] = Lmunu_Hmunu_Scalar_MassMix_inter

    # phase space factors
    phase_space = const.kallen_sqrt(1.0, M**2 / s, mHNL**2 / s) / (32 * np.pi**2)
    phase_space *= 2 * np.pi  # integrated over phi

    # flux factor in cross section
    flux_factor = 1.0 / (s - M**2) / 2

    E1CM = (s - M**2) / 2.0 / np.sqrt(s)
    E3CM = (s + mHNL**2 - M**2) / 2.0 / np.sqrt(s)
    p1CM = E1CM  # always assuming massless projectile
    p3CM = np.sqrt(E3CM**2 - mHNL**2)

    # jacobian -- from angle to Q2
    physical_jacobian = 1.0 / 2.0 / p1CM / p3CM

    # hadronic spin average
    spin_average = 1 / 2

    # final prefactor: dsigma = prefactor*LmunuHmunu
    prefactor = flux_factor * phase_space * physical_jacobian * spin_average * const.invGeV2_to_attobarn * const.attobarn_to_cm2

    # from amplitude to diff xsec:
    diff_xsec_terms = {}
    diff_xsec_terms["total"] = 0.0
    for diagram, lmnhmn in Lmunu_Hmunu.items():
        if (diagram in diagrams) or ("all" in diagrams) or ("total" in diagrams):
            # all diff xsec terms
            diff_xsec_terms[diagram] = lmnhmn() * prefactor
            # summing all contributions (Z,Z',S,interferences,etc)
            diff_xsec_terms["total"] += diff_xsec_terms[diagram]

    # raise warning for any requested diagram not picked up here and setting to zero
    for missing_diagram in list(set(diagrams) - set(diff_xsec_terms.keys())):
        logger.warning(f"Warning: Diagram not found. Either not implemented or misspelled. Setting amplitude it to zero: {missing_diagram}")
        diff_xsec_terms[missing_diagram] = prefactor * 0.0

    if "all" in diagrams:
        # return all individual diagrams in a dictionary
        return diff_xsec_terms
    else:
        # return the sum of all diagrams requested
        return diff_xsec_terms["total"]


def dis_diff_xsec_dxdy(Enu, x, y, process):
    """Dipole-portal deep-inelastic differential cross section d^2sigma/dx dy in cm^2.

    Implements the parton-model result of Huang, Jana, Lindner, Rodejohann,
    "Probing Heavy Sterile Neutrinos at Ultrahigh Energy Neutrino Telescopes via the
    Dipole Portal", arXiv:2204.10347, Appendix A.3 "Deep-inelastic scattering regime"
    (Eqs. A16-A17):

        d^2sigma/dx dy = 2 M Enu x * dsigma_parton(x)/dt * sum_i e_i^2 q_i(x, Q2)

    where the parton-level cross section dsigma_parton/dt is the elastic dipole
    result with F1 = 1, F2 = 0 and the substitutions M -> M x, s -> shat:

        dsigma_parton/dt = (2 alpha mu^2) / (t^2 (x^2 M^2 - shat)^2)
            * [ -2 x^2 M^2 mHNL^4
                - t^2 (2 shat - 2 x^2 M^2 - mHNL^2)
                - t   (2 shat^2 - 4 x^2 M^2 shat - 2 mHNL^2 shat + 2 x^4 M^4 + mHNL^4) ] .

    Here mu = process.Tij is DarkNews' dipole coupling (= mu_tr/2), consistent with
    the elastic TMM_SQR diagram, alpha is the fine-structure constant, M the nucleon
    mass, shat = 2 M Enu x + (M x)^2, and t = -Q2 = -2 M Enu x y. The quark-charge
    weighted structure function sum_i e_i^2 q_i is summed over the Z protons and N
    neutrons of the target via DarkNews.pdf.em_structure_function.

    VALIDATED against arXiv:2204.10347 (see tests/test_dis.py):
      * the expression above is Eq. (A17) term for term, with Eq. (A11) shat and
        Eq. (A12) Q2, wrapped in the Eq. (A16) convolution;
      * the coupling identification is mu_nuN (paper) = Tij = mu_tr/2 (DarkNews).
        Reproducing the paper's Fig. 2 benchmark (16O, E_nu = 1 EeV,
        mu_nuN = 1e-4 mu_B, m_N = 0.1 TeV) gives a peak y*dsigma/dy of
        4.1e-31 cm^2 per nucleon against the paper's ~4e-31, i.e. ~3%. A factor-2
        slip in the convention would show up here as a factor of 4.

    HELICITY: this closed form is SUMMED over the helicity of the outgoing HNL and does
    not depend on ``process.h_upscattered``. It is the reference that is compared against
    the paper, NOT what the generator integrates: GenLauncher builds one case per
    helicity, so using this for both would count the dipole DIS rate twice. The generator
    uses the helicity-resolved ``dis_diff_xsec_dxdy_TMM`` below, whose two helicities add
    up to this expression to ~1e-11.

    NORMALIZATION: this returns the cross section PER NUCLEUS -- em_structure_function
    sums over the Z protons and N neutrons of the target. The paper's Fig. 2/3 are
    plotted per nucleon, so divide by the target's A when comparing against them.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        process (DarkNews.processes.UpscatteringProcess): DIS-regime process whose
            target carries Z, N and a .pdf (a DarkNews.pdf.PDFSet).

    Returns:
        numpy.ndarray: d^2sigma/dx dy in cm^2.
    """
    from DarkNews.pdf import em_structure_function

    target = process.target
    M = target.mass  # nucleon mass scale
    mHNL = process.m_ups
    mu = process.Tij  # dipole coupling (= mu_tr / 2), same convention as TMM_SQR
    alpha = const.alphaQED

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx2 = (M * x) ** 2

    # parton-level dipole dsigma/dt (elastic F1=1, F2=0 with M->Mx, s->shat)
    num = -2 * Mx2 * mHNL**4 - t**2 * (2 * shat - 2 * Mx2 - mHNL**2) - t * (2 * shat**2 - 4 * Mx2 * shat - 2 * mHNL**2 * shat + 2 * Mx2**2 + mHNL**4)
    den = t**2 * (Mx2 - shat) ** 2
    dsigma_dt_parton = 2 * alpha * mu**2 / den * num

    # charge-weighted parton density summed over nucleus (Z protons + N neutrons)
    structure = em_structure_function(target.pdf, x, Q2, target.Z, target.N)

    # d^2sigma/dx dy in GeV^-2, then convert to cm^2
    d2sigma_dxdy = 2 * M * Enu * x * dsigma_dt_parton * structure
    return d2sigma_dxdy * const.invGeV2_to_cm2


# Quark weak quantum numbers, keyed by |PDG id|: weak isospin T3 and electric charge Q.
_QUARK_T3 = {1: -0.5, 2: +0.5, 3: -0.5, 4: +0.5, 5: -0.5}  # d, u, s, c, b
_QUARK_Q = {1: -1.0 / 3, 2: +2.0 / 3, 3: -1.0 / 3, 4: +2.0 / 3, 5: -1.0 / 3}


def _quark_nc_couplings(pid):
    """NC vector/axial couplings of a (anti)quark in DarkNews' F1_NC/F3_NC convention.

    g_V = T3 - 2 Q sin^2(theta_W),  g_A = T3. These sum over the valence quarks to the
    nucleon values returned by nuclear_tools.nucleon_F{1,3}_NC (e.g. g_V^p = 1/2 - 2 s2w).
    For antiquarks the axial coupling flips sign.
    """
    q = abs(pid)
    gV = _QUARK_T3[q] - 2 * _QUARK_Q[q] * const.s2w
    gA = _QUARK_T3[q]
    if pid < 0:
        gA = -gA
    return gV, gA


class _StruckQuark:
    """A point-like struck quark that poses as a nucleon target for the NC amplitude.

    Exposes exactly the attributes ``upscattering_dxsec_dQ2`` reads: the NC form factors
    become the quark's NC couplings (F1_NC = g_V, F3_NC = g_A, F2_NC = 0), and the mass is
    the struck-parton mass x*M (may be an array over the phase-space batch).
    """

    def __init__(self, mass, gV, gA, charge):
        self.mass = mass
        self.Z = 0
        self.is_nucleus = False
        self.is_nucleon = True
        self.is_proton = False
        self.is_neutron = False
        self._gV, self._gA, self._Q = gV, gA, charge

    def F1_NC(self, Q2):
        return self._gV

    def F2_NC(self, Q2):
        return 0.0

    def F3_NC(self, Q2):
        return self._gA

    def F1_EM(self, Q2):
        return self._Q  # unused by NC_SQR, provided for the (skipped) EM/TMM closures

    def F2_EM(self, Q2):
        return 0.0


def dis_diff_xsec_dxdy_NC(Enu, x, y, process):
    """Neutral-current (Z-mediated) deep-inelastic d^2sigma/dx dy in cm^2 for nu -> N.

    The parton-level cross section reuses DarkNews' validated elastic ``NC_SQR`` matrix
    element (which already includes the m_N mass terms) evaluated on a point-like struck
    quark (F1_NC = g_V^q, F3_NC = g_A^q, mass = x M, s -> shat, t = -Q2), summed over quark
    and antiquark flavors weighted by the PDFs of the Z protons and N neutrons.

    DarkNews' NC amplitude is a contact (G_F) interaction -- exact at the low Q2 of the
    elastic regimes, but at DIS scales the finite Z mass matters, so we multiply by the
    propagator factor (M_Z^2 / (Q2 + M_Z^2))^2. The leptonic coupling is the process' own
    NC coupling ``Cij`` (zero unless the model has active-heavy mixing).

    Normalization has been calibrated against the SM: in the light-N, U_alpha4 = 1 limit
    this reproduces the standard SM NC nu-nucleon DIS cross section, sigma/E_nu ~ 2e-39
    cm^2/GeV per nucleon.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        process (DarkNews.processes.UpscatteringProcess): DIS-regime process; its target
            carries Z, N and a ``.pdf``.

    Returns:
        numpy.ndarray: d^2sigma/dx dy in cm^2.
    """
    target = process.target
    M = target.mass  # nucleon mass scale
    mHNL = process.m_ups
    Z, N = target.Z, target.N
    pdf = target.pdf

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx = M * x
    uhat = 2 * Mx**2 + mHNL**2 - shat - t

    # Restore the finite-Q2 Z propagator (DarkNews NC is a contact/G_F interaction).
    propagator = (MZBOSON**2 / (Q2 + MZBOSON**2)) ** 2

    total = np.zeros(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape)
    for q in (1, 2, 3, 4, 5):
        for pid in (q, -q):
            gV, gA = _quark_nc_couplings(pid)
            quark = _StruckQuark(mass=Mx, gV=gV, gA=gA, charge=_QUARK_Q[q] * np.sign(pid))

            # Reuse the elastic NC amplitude at the parton level via a shallow clone.
            proc_q = copy.copy(process)
            proc_q.target = quark
            # Hadronic Z vertex coupling is (g/2c_W) * g_V,A^q: the quark charges g_V/g_A
            # go into F1_NC/F3_NC, and Chad carries the weak-vertex factor g/2c_W (the
            # leptonic Cij already includes its own g/2c_W). Calibrated to reproduce the
            # SM NC nu-nucleon DIS cross section in the light-N, U=1 limit.
            proc_q.Chad = const.gweak / 2 / const.cw
            proc_q.Vhad = proc_q.Shad = proc_q.Cprimehad = 0.0
            dsigma_dQ2 = upscattering_dxsec_dQ2([shat, t, uhat], proc_q, diagrams=["NC_SQR"])

            # parton density: Z protons + N neutrons (neutron by isospin, u<->d)
            from DarkNews.pdf import _neutron_from_proton

            fp = pdf.fxQ2(pid, x, Q2)
            fn = pdf.fxQ2(_neutron_from_proton(pid), x, Q2)
            total = total + (Z * fp + N * fn) * dsigma_dQ2 * propagator

    # dQ2 -> dy jacobian
    return 2 * M * Enu * x * total


def _quark_darkphoton_couplings(pid, model):
    """Vector/axial dark-photon couplings of a (anti)quark.

    Taken from the model's own quark-level couplings rather than assumed to be
    eps * e * Q_q: DarkNews builds duV/ddV from the full Z-Z' mixing (kinetic mixing
    chi AND mass mixing), so they are only proportional to the electric charge in the
    pure-kinetic-mixing limit. The nucleon couplings the elastic regimes use are built
    from exactly these (dprotonV = 2 duV + ddV, dneutronV = 2 ddV + duV), so using
    them here keeps the DIS and elastic regimes on one convention.

    For antiquarks the vector coupling flips sign (as does the EM current) and the
    axial coupling flips with it; the vector piece enters squared in KinMix_SQR, so
    the sign only matters for interference terms.
    """
    up_type = abs(pid) in (2, 4)
    gV = model.duV if up_type else model.ddV
    gA = getattr(model, "duA" if up_type else "ddA", 0.0) or 0.0
    if pid < 0:
        gV, gA = -gV, -gA
    return gV, gA


# Above this |g_A / g_V| the neglected axial Z'-quark coupling is no longer a rounding
# error on the vector piece and the result should not be trusted.
_AXIAL_WARN_THRESHOLD = 1e-2


def _warn_axial(model, process):
    """Warn once per process if the neglected axial Z'-quark coupling is significant."""
    if getattr(process, "_dis_axial_warned", False):
        return
    gV, gA = model.duV, getattr(model, "duA", 0.0) or 0.0
    if gV and abs(gA / gV) > _AXIAL_WARN_THRESHOLD:
        logger.warning(
            f"Z' DIS: the model has a significant axial quark coupling (|duA/duV| = {abs(gA / gV):.2g}), "
            "which comes from Z-Z' mass mixing (epsilonZ), not kinetic mixing. KinMix_SQR carries no "
            "axial hadronic form factor, so only the vector piece is included and the Z' DIS rate is "
            "underestimated. The MassMix DIS contribution is not implemented."
        )
    try:
        process._dis_axial_warned = True
    except AttributeError:  # pragma: no cover - defensive, processes are plain objects
        pass


def dis_diff_xsec_dxdy_KinMix(Enu, x, y, process):
    """Dark-photon (Z') deep-inelastic d^2sigma/dx dy in cm^2 for nu -> N.

    The Z' of the kinetic-mixing portal couples to the ELECTROMAGNETIC current, not the
    weak neutral current, so this is NOT the NC calculation with a different propagator:

      * the parton vertex is the quark's dark-photon coupling d_qV, which in the pure
        kinetic-mixing limit is proportional to the electric charge e_q -- so the
        structure function that appears is the charge-weighted (EM) one, the same
        combination the dipole DIS uses, rather than the (g_V^2 + g_A^2) weak one;
      * accordingly the parton-level amplitude is DarkNews' ``KinMix_SQR``, which is
        built from the ELECTROMAGNETIC form factors F1_EM/F2_EM (with the Z'
        propagator 1/(m_Z'^2 - t)^2), whereas ``NC_SQR`` is built from F1_NC/F3_NC.
        At the parton level a quark is point-like, so F1_EM = 1 with the coupling
        carried by Vhad, and F2_EM = 0 -- there is no anomalous magnetic moment for a
        parton, unlike the nucleon case where F2_EM is what makes the elastic and DIS
        form factors genuinely different objects.

    Unlike the NC and dipole cases the propagator is kept exactly (no contact-interaction
    approximation), because m_Z' is a model parameter that is routinely far below Q2.

    LIMITATION: ``KinMix_SQR`` carries no axial hadronic form factor, so a Z' with an
    axial quark coupling (which arises from Z-Z' MASS mixing, i.e. epsilonZ != 0, not
    from kinetic mixing) is not fully described here. A warning is emitted in that case;
    the mass-mixing (MassMix) DIS contribution is not implemented.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        process (DarkNews.processes.UpscatteringProcess): DIS-regime process; its target
            carries Z, N and a ``.pdf``.

    Returns:
        numpy.ndarray: d^2sigma/dx dy in cm^2.
    """
    from DarkNews.pdf import _neutron_from_proton

    target = process.target
    M = target.mass
    mHNL = process.m_ups
    Z, N = target.Z, target.N
    pdf = target.pdf
    model = process.TheoryModel

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx = M * x
    uhat = 2 * Mx**2 + mHNL**2 - shat - t

    # Pure kinetic mixing leaves a tiny residual axial coupling (|duA/duV| ~ 1e-4), which
    # is irrelevant; Z-Z' MASS mixing (epsilonZ != 0) makes it O(1), which is not. Warn
    # only in the latter case, and only once per process.
    _warn_axial(model, process)

    total = np.zeros(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape)
    for q in (1, 2, 3, 4, 5):
        for pid in (q, -q):
            gV, _ = _quark_darkphoton_couplings(pid, model)
            if gV == 0.0:
                continue
            # point-like parton: F1_EM = 1 (charge structure carried by Vhad), F2_EM = 0
            quark = _StruckQuark(mass=Mx, gV=0.0, gA=0.0, charge=1.0)

            proc_q = copy.copy(process)
            proc_q.target = quark
            proc_q.Vhad = gV
            proc_q.Chad = proc_q.Shad = proc_q.Cprimehad = 0.0
            dsigma_dQ2 = upscattering_dxsec_dQ2([shat, t, uhat], proc_q, diagrams=["KinMix_SQR"])

            fp = pdf.fxQ2(pid, x, Q2)
            fn = pdf.fxQ2(_neutron_from_proton(pid), x, Q2)
            total = total + (Z * fp + N * fn) * dsigma_dQ2

    # dQ2 -> dy jacobian
    return 2 * M * Enu * x * total


def dis_diff_xsec_dxdy_TMM(Enu, x, y, process):
    """Helicity-resolved dipole-portal deep-inelastic d^2sigma/dx dy in cm^2 for nu -> N.

    ``dis_diff_xsec_dxdy`` is the helicity-summed closed form of arXiv:2204.10347. The
    generator, however, builds one case per HNL helicity (and the helicity then sets the
    angular distribution of the decay), so it needs the two helicities separately -- fed
    the summed expression, the "conserving" and "flipping" cases each returned the full
    rate and a default run counted the dipole DIS twice.

    This follows the NC and Z' channels: DarkNews' elastic ``TMM_SQR`` amplitude, which
    carries the helicity ``h``, is evaluated on a point-like struck quark (mass x M,
    s -> shat, t = -Q2, F1_EM = 1, F2_EM = 0 -- a parton has no anomalous magnetic moment)
    and convolved with the charge-weighted (EM) structure function, the same one the
    closed form uses.

    VALIDATED (tests/test_dis.py): the two helicities sum to ``dis_diff_xsec_dxdy`` to
    ~1e-11 from 5 GeV to 1e11 GeV, which is also an independent check of the closed form
    against DarkNews' own elastic dipole amplitude. The dipole flips helicity, so the
    "flipping" piece carries essentially the whole rate away from threshold.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        process (DarkNews.processes.UpscatteringProcess): DIS-regime process; its target
            carries Z, N and a ``.pdf``, and ``process.h_upscattered`` selects the helicity.

    Returns:
        numpy.ndarray: d^2sigma/dx dy in cm^2, per nucleus, for that helicity.
    """
    from DarkNews.pdf import em_structure_function

    target = process.target
    M = target.mass
    mHNL = process.m_ups

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx = M * x
    uhat = 2 * Mx**2 + mHNL**2 - shat - t

    # Unit-charge point-like parton: the quark charges e_q^2 live in the structure
    # function below. TMM_SQR multiplies by an explicit Z^2 (the nuclear charge in the
    # elastic regimes), which _StruckQuark leaves at 0 -- set it to 1 here.
    quark = _StruckQuark(mass=Mx, gV=0.0, gA=0.0, charge=1.0)
    quark.Z = 1

    proc_q = copy.copy(process)
    proc_q.target = quark
    proc_q.Chad = proc_q.Vhad = proc_q.Shad = proc_q.Cprimehad = 0.0
    dsigma_dQ2 = upscattering_dxsec_dQ2([shat, t, uhat], proc_q, diagrams=["TMM_SQR"])

    structure = em_structure_function(target.pdf, x, Q2, target.Z, target.N)

    # dQ2 -> dy jacobian
    return 2 * M * Enu * x * dsigma_dQ2 * structure


# def trident_dxsec_dQ2(x_phase_space, process):
#     '''
#         Return the differential cross section for trident scattering in attobarns

#     '''

#     # kinematics
#     x1 = x_phase_space[0]
#     x2 = x_phase_space[1]
#     x3 = x_phase_space[2]
#     x4 = x_phase_space[3]
#     x5 = x_phase_space[4]
#     x6 = x_phase_space[5]
#     x7 = x_phase_space[6]
#     x8 = x_phase_space[7]
#     Enu = x_phase_space[8]

#     # hadronic target
#     target = process.target

#     # masses
#     M = process.target.mass
#     Z = target.Z
#     mzprime = process.mzprime

#     # Z' propagator and vertices
#     prop = 1.0/(2.0*m6 + mzprime**2)
#     V2     = (process.Vijk + process.gprimeV**2/2.0/sqrt(2.0)/const.Gf * process.CHARGE * prop)**2
#     A2     = (process.Aijk + process.gprimeA**2/2.0/sqrt(2.0)/const.Gf * process.CHARGE * prop)**2
#     VA     = (process.Aijk + process.gprimeA**2/2.0/sqrt(2.0)/const.Gf * process.CHARGE * prop)*(process.Vijk + process.gprimeV**2/2.0/sqrt(2.0)/const.Gf * process.CHARGE * prop)

#     # Form factors
#     if target.is_nucleus:
#         FFf1 = target.F1_EM(Q2)
#         FFf2 = 0.0 ### FIX ME
#         FFga = 0.0
#         FFgp = 0.0

#         FFNCf1 = target.F1_NC(Q2)
#         FFNCf2 = 0.0
#         FFNCga = 0.0
#         FFNCgp = 0.0

#     elif (target.is_nucleon):
#         FFf1 = target.F1_EM(Q2)
#         FFf2 = target.F2_EM(Q2)
#         FFga = 0.0
#         FFgp = 0.0

#         FFNCf1 = target.F1_NC(Q2)
#         FFNCf2 = target.F2_NC(Q2)
#         FFNCga = target.F3_NC(Q2)
#         FFNCgp = 0.0

#     else:
#         logger.error('upscattering on a lepton not implemented.')

#     ## Spin summed (but not averaged) matrix elements from MATHEMATICA
#     # |M|^2 = | M_SM + M_kinmix + M_massmix|^2
#     Lmunu_Hmunu = 0.0
#     if process.TheoryModel.HNLtype == 'majorana':
#         # SM NC SQR
#         Lmunu_Hmunu += (Chad*Chad*Cij*Cji*(16*FFNCga*FFNCgp*(mHNL*mHNL)*(-(mHNL*mHNL) + t) + (4*(FFNCgp*FFNCgp)*(mHNL*mHNL)*t*(-(mHNL*mHNL) + t))/(M*M) - 8*FFNCf1*FFNCf2*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + 8*(FFNCf1*FFNCf1)*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) + 8*(FFNCga*FFNCga)*(2*(M*M*M*M) + 2*(s*s) + 4*(M*M)*(mHNL*mHNL - s - t) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) - (FFNCf2*FFNCf2*(4*(M*M*M*M)*t + 4*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*t*(s + t)) + t*(mHNL*mHNL*mHNL*mHNL + 4*s*(s + t) - mHNL*mHNL*(4*s + t))))/(M*M) + (16*FFNCf1*FFNCga*h*(2*(M*M*M*M)*t + t*(-(mHNL*mHNL*mHNL*mHNL) + mHNL*mHNL*(-s + t) + s*(2*s + t)) + M*M*(4*(mHNL*mHNL*mHNL*mHNL) - 3*(mHNL*mHNL)*t - t*(4*s + t))))/(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))) + (16*FFNCf2*FFNCga*h*(2*(M*M*M*M)*t + t*(-(mHNL*mHNL*mHNL*mHNL) + mHNL*mHNL*(-s + t) + s*(2*s + t)) + M*M*(4*(mHNL*mHNL*mHNL*mHNL) - 3*(mHNL*mHNL)*t - t*(4*s + t))))/(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s)))))/(2.*((MZBOSON*MZBOSON - t)*(MZBOSON*MZBOSON - t)))

#         if process.TheoryModel.is_kinetically_mixed:

#             # kinetic mixing term SQR
#             Lmunu_Hmunu += ((-8*FFf1*FFf2*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + 8*(FFf1*FFf1)*(M*M)*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t)) - FFf2*FFf2*(4*(M*M*M*M)*t + 4*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*t*(s + t)) + t*(mHNL*mHNL*mHNL*mHNL + 4*s*(s + t) - mHNL*mHNL*(4*s + t))))*(Vhad*Vhad)*Vij*Vji)/(2.*(M*M)*((mzprime*mzprime - t)*(mzprime*mzprime - t)))

#             # # kinetic mixing + SM NC interference
#             Lmunu_Hmunu += ((Chad*(4*FFf1*(M*M)*(s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(-(FFNCf2*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t))) + 2*FFNCf1*(2*(M*M*M*M) - 4*(M*M)*s + 2*(s*s) + 2*s*t + t*t - mHNL*mHNL*(2*s + t))) + 2*FFNCga*h*(2*(M*M*M*M)*t + t*(-(mHNL*mHNL*mHNL*mHNL) + mHNL*mHNL*(-s + t) + s*(2*s + t)) + M*M*(4*(mHNL*mHNL*mHNL*mHNL) - 3*(mHNL*mHNL)*t - t*(4*s + t)))) + FFf2*(8*FFNCga*h*(M*M)*(2*(M*M*M*M)*t + t*(-(mHNL*mHNL*mHNL*mHNL) + mHNL*mHNL*(-s + t) + s*(2*s + t)) + M*M*(4*(mHNL*mHNL*mHNL*mHNL) - 3*(mHNL*mHNL)*t - t*(4*s + t))) - s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(4*FFNCf1*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*(t*t)) + FFNCf2*(4*(M*M*M*M)*t + 4*(M*M)*(mHNL*mHNL*mHNL*mHNL + mHNL*mHNL*t - 2*t*(s + t)) + t*(mHNL*mHNL*mHNL*mHNL + 4*s*(s + t) - mHNL*mHNL*(4*s + t))))))*Vhad*(Cji*Vij + Cij*Vji))/(M*M*s*Sqrt((M*M*M*M + (mHNL*mHNL - s)*(mHNL*mHNL - s) - 2*(M*M)*(mHNL*mHNL + s))/(s*s))*(MZBOSON*MZBOSON - t)*(-(mzprime*mzprime) + t)))


#     # phase space factors
#     phase_space = const.kallen_sqrt(1.0, M**2/s, mHNL**2/s)/(32*np.pi**2)
#     phase_space *= 2*np.pi # integrated over phi

#     # flux factor in cross section
#     flux_factor = 1.0/(s - M**2)/2

#     E1CM = (s - M**2)/2.0/np.sqrt(s)
#     E3CM = (s + mHNL**2 - M**2)/2.0/np.sqrt(s)
#     p1CM = E1CM # massless projectile
#     p3CM = np.sqrt(E3CM**2 - mHNL**2)

#     # jacobian -- from angle to Q2
#     physical_jacobian = 1.0/2.0/p1CM/p3CM

#     # hadronic spin average
#     spin_average = 1/2

#     # differential cross section
#     diff_xsec = flux_factor * Lmunu_Hmunu * phase_space * physical_jacobian * spin_average


#     ####################
#     dsigma = (8*(alphaQED*alphaQED)*(FormFactor*FormFactor)*(Gf*Gf)*(Diag22*((x1 + 2*x4)*(x1 + 2*x4))*(A2*(-2*(ml2*ml2)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) - 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) + 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5)*x5 - x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 4*ml1*(ml2*ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) + 4*ml1*ml2*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) + 4*ml1*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(x2 - x5 - x6) + 2*ml1*ml2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6) - 4*ml1*ml2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(x2 - x5 - x6) - 2*ml1*ml2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*(x2 - x5 - x6) - 4*ml1*ml2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5)*(x2 - x5 - x6) - 4*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x6 - 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-x1 + x2 - x3 - x4)*x6 - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 + x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 + 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x3*x5*(x2 - x5 - x6)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x3*x5*(x2 - x5 - x6)*x6 - 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6)) + V2*(-2*(ml2*ml2)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) - 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) + 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5)*x5 - x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 4*ml1*(ml2*ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) - 4*ml1*ml2*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) - 4*ml1*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(x2 - x5 - x6) - 2*ml1*ml2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6) + 4*ml1*ml2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(x2 - x5 - x6) + 2*ml1*ml2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*(x2 - x5 - x6) + 4*ml1*ml2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5)*(x2 - x5 - x6) - 4*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x6 - 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-x1 + x2 - x3 - x4)*x6 - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 + x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 + 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x3*x5*(x2 - x5 - x6)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x3*x5*(x2 - x5 - x6)*x6 - 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6)) + 2*VA*(-2*(ml2*ml2)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) - 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5) + 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-(ml1*ml1) + ml2*ml2 - x1 + 2*x2 - 2*x3 - 2*x5)*x5 - x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5*x5)*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 4*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x6 + 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x3*(-x1 + x2 - x3 - x4)*x6 + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 - 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 - 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*(x5*x5)*x6 - x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 - 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 - 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x3*x5*(x2 - x5 - x6)*x6 - 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x3*x5*(x2 - x5 - x6)*x6 + Mn*x1*(x2*x2)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*(ml2*ml2)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x5*x5)*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6))) + Diag11*((x1 + 2*x3)*(x1 + 2*x3))*(A2*(-4*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x5 - 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x4*x5 - 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 2*(ml1*ml1)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) - 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x4*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) - 4*(ml1*ml1*ml1)*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) + 4*ml1*ml2*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) + 4*ml1*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x4*(x2 - x5 - x6) - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 + x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 - 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 + 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6)*x6 + 2*ml1*ml2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x2 - x5 - x6)*x6 - 4*ml1*ml2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6)*x6 + x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 + 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x4*x5*(x2 - x5 - x6)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x4*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) - 2*ml1*ml2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x2 - x5 - x6)*(x6*x6) - 4*ml1*ml2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x2 - x5 - x6)*(x6*x6) - x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6)) + V2*(-4*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x5 - 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x4*x5 - 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) - 2*(ml1*ml1)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) - 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x4*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) + 4*(ml1*ml1*ml1)*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) - 4*ml1*ml2*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6) - 4*ml1*ml2*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x4*(x2 - x5 - x6) - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 + x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 - 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 + 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6)*x6 - 2*ml1*ml2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x2 - x5 - x6)*x6 + 4*ml1*ml2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x2 - x5 - x6)*x6 + x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 + 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x4*x5*(x2 - x5 - x6)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x4*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) + 2*ml1*ml2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x2 - x5 - x6)*(x6*x6) + 4*ml1*ml2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x2 - x5 - x6)*(x6*x6) - x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6)) + 2*VA*(-4*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x5 - 4*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(-x1 + x2 - x3 - x4)*x4*x5 - 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5) + 2*(ml1*ml1)*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) + 2*Mn*(x2*x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x4*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6) - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*x6 + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*x6 + x1*x1*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 - 2*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*x6 - 2*(ml1*ml1)*Mn*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(ml1*ml1 - ml2*ml2 - x1 + 2*x2 - 2*x4 - 2*x6)*x6 + x1*x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(x2 - x5 - x6)*x6 + 2*Mn*(x1*x1)*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x4*x5*(x2 - x5 - x6)*x6 + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x4*x5*(x2 - x5 - x6)*x6 + 2*(x1*x1)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) + 4*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x1 - x2 + x3 + x4)*x5*(x6*x6) - x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) - 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*x5*(ml1*ml1 - ml2*ml2 + x1 - 2*x2 + 2*x3 + 2*x5)*(x6*x6) + x1*x1*(x2*x2)*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 3*Mn*x1*(x2*x2)*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*x6*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) - 2*(x1*x1)*x2*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 4*Mn*x1*x2*(-(Enu*Enu*Mn*x1) + Enu*x1*x2 + Mn*(x2*x2))*(x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + x1*x1*((-2*Enu*Mn + x2)*(-2*Enu*Mn + x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6) + 2*Mn*x1*(Enu*Enu*Mn*x1 - Enu*x1*x2 - Mn*(x2*x2))*(x6*x6*x6)*(-(ml1*ml1) + ml2*ml2 + x1 - 2*x2 + 2*x4 + 2*x6))) + Diag12*(x1 + 2*x3)*(x1 + 2*x4)*(2*(Enu*Enu)*(Mn*Mn)*x1*(-2*V2*x1*(x2*x2*x2*x2) + 4*V2*(x2*x2*x2*x2*x2) + V2*x1*(x2*x2*x2)*x3 + 2*VA*x1*(x2*x2*x2)*x3 - 6*V2*(x2*x2*x2*x2)*x3 - 4*VA*(x2*x2*x2*x2)*x3 + 2*V2*(x2*x2*x2)*(x3*x3) + 4*VA*(x2*x2*x2)*(x3*x3) + V2*x1*(x2*x2*x2)*x4 - 2*VA*x1*(x2*x2*x2)*x4 - 6*V2*(x2*x2*x2*x2)*x4 + 4*VA*(x2*x2*x2*x2)*x4 + 4*V2*(x2*x2*x2)*x3*x4 + 2*V2*(x2*x2*x2)*(x4*x4) - 4*VA*(x2*x2*x2)*(x4*x4) + 4*V2*(x1*x1)*(x2*x2)*x5 + 8*VA*(x1*x1)*(x2*x2)*x5 - 6*V2*x1*(x2*x2*x2)*x5 - 12*VA*x1*(x2*x2*x2)*x5 - 8*V2*(x2*x2*x2*x2)*x5 - 8*VA*(x2*x2*x2*x2)*x5 + 8*V2*x1*(x2*x2)*x3*x5 + 16*VA*x1*(x2*x2)*x3*x5 + 6*V2*(x2*x2*x2)*x3*x5 + 12*VA*(x2*x2*x2)*x3*x5 + 8*V2*x1*(x2*x2)*x4*x5 + 16*VA*x1*(x2*x2)*x4*x5 + 6*V2*(x2*x2*x2)*x4*x5 - 4*VA*(x2*x2*x2)*x4*x5 + 2*V2*(x2*x2)*x3*x4*x5 + 4*VA*(x2*x2)*x3*x4*x5 - 2*V2*(x2*x2)*(x4*x4)*x5 + 4*VA*(x2*x2)*(x4*x4)*x5 - 3*V2*(x1*x1)*x2*(x5*x5) - 6*VA*(x1*x1)*x2*(x5*x5) + 12*V2*x1*(x2*x2)*(x5*x5) + 24*VA*x1*(x2*x2)*(x5*x5) + 8*V2*(x2*x2*x2)*(x5*x5) + 16*VA*(x2*x2*x2)*(x5*x5) - 6*V2*x1*x2*x3*(x5*x5) - 12*VA*x1*x2*x3*(x5*x5) - 4*V2*(x2*x2)*x3*(x5*x5) - 8*VA*(x2*x2)*x3*(x5*x5) - 12*V2*x1*x2*x4*(x5*x5) - 24*VA*x1*x2*x4*(x5*x5) - 6*V2*x1*x2*(x5*x5*x5) - 12*VA*x1*x2*(x5*x5*x5) - 4*V2*(x2*x2)*(x5*x5*x5) - 8*VA*(x2*x2)*(x5*x5*x5) + 6*V2*x1*x4*(x5*x5*x5) + 12*VA*x1*x4*(x5*x5*x5) + 4*V2*(x1*x1)*(x2*x2)*x6 - 8*VA*(x1*x1)*(x2*x2)*x6 - 6*V2*x1*(x2*x2*x2)*x6 + 12*VA*x1*(x2*x2*x2)*x6 - 8*V2*(x2*x2*x2*x2)*x6 + 8*VA*(x2*x2*x2*x2)*x6 + 8*V2*x1*(x2*x2)*x3*x6 - 16*VA*x1*(x2*x2)*x3*x6 + 6*V2*(x2*x2*x2)*x3*x6 + 4*VA*(x2*x2*x2)*x3*x6 - 2*V2*(x2*x2)*(x3*x3)*x6 - 4*VA*(x2*x2)*(x3*x3)*x6 + 8*V2*x1*(x2*x2)*x4*x6 - 16*VA*x1*(x2*x2)*x4*x6 + 6*V2*(x2*x2*x2)*x4*x6 - 12*VA*(x2*x2*x2)*x4*x6 + 2*V2*(x2*x2)*x3*x4*x6 - 4*VA*(x2*x2)*x3*x4*x6 + 16*V2*x1*(x2*x2)*x5*x6 + 8*V2*(x2*x2*x2)*x5*x6 - 6*V2*x1*x2*x3*x5*x6 - 12*VA*x1*x2*x3*x5*x6 - 4*V2*(x2*x2)*x3*x5*x6 - 8*VA*(x2*x2)*x3*x5*x6 - 6*V2*x1*x2*x4*x5*x6 + 12*VA*x1*x2*x4*x5*x6 - 4*V2*(x2*x2)*x4*x5*x6 + 8*VA*(x2*x2)*x4*x5*x6 - 18*V2*x1*x2*(x5*x5)*x6 - 36*VA*x1*x2*(x5*x5)*x6 - 4*V2*(x2*x2)*(x5*x5)*x6 - 8*VA*(x2*x2)*(x5*x5)*x6 + 6*V2*x1*x3*(x5*x5)*x6 + 12*VA*x1*x3*(x5*x5)*x6 + 12*V2*x1*(x5*x5*x5)*x6 + 24*VA*x1*(x5*x5*x5)*x6 - 3*V2*(x1*x1)*x2*(x6*x6) + 6*VA*(x1*x1)*x2*(x6*x6) + 12*V2*x1*(x2*x2)*(x6*x6) - 24*VA*x1*(x2*x2)*(x6*x6) + 8*V2*(x2*x2*x2)*(x6*x6) - 16*VA*(x2*x2*x2)*(x6*x6) - 12*V2*x1*x2*x3*(x6*x6) + 24*VA*x1*x2*x3*(x6*x6) - 6*V2*x1*x2*x4*(x6*x6) + 12*VA*x1*x2*x4*(x6*x6) - 4*V2*(x2*x2)*x4*(x6*x6) + 8*VA*(x2*x2)*x4*(x6*x6) - 18*V2*x1*x2*x5*(x6*x6) + 36*VA*x1*x2*x5*(x6*x6) - 4*V2*(x2*x2)*x5*(x6*x6) + 8*VA*(x2*x2)*x5*(x6*x6) + 6*V2*x1*x4*x5*(x6*x6) - 12*VA*x1*x4*x5*(x6*x6) - 6*V2*x1*x2*(x6*x6*x6) + 12*VA*x1*x2*(x6*x6*x6) - 4*V2*(x2*x2)*(x6*x6*x6) + 8*VA*(x2*x2)*(x6*x6*x6) + 6*V2*x1*x3*(x6*x6*x6) - 12*VA*x1*x3*(x6*x6*x6) + 12*V2*x1*x5*(x6*x6*x6) - 24*VA*x1*x5*(x6*x6*x6) + 2*(ml1*ml1*ml1)*ml2*V2*(x2*x2)*(-x2 + x5 + x6) + ml2*ml2*ml2*ml2*(x2*x2)*(2*VA*(x2 - x5 - x6) + V2*(-x5 + x6)) + ml1*ml1*ml1*ml1*(x2*x2)*(V2*(x5 - x6) + 2*VA*(-x2 + x5 + x6)) - 2*ml1*ml2*V2*(ml2*ml2*(x2*x2)*(x2 - x5 - x6) + x1*(x2*x2*x2 - 6*(x2*x2)*(x5 + x6) - 6*x5*x6*(x5 + x6) + 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6)))) - ml2*ml2*(V2*(-2*(x2*x2*x2*x2) + x2*x2*x2*(x3 + x4 + 4*x5) + x2*x2*(-2*x5*(x3 - x4 + 2*x5) + x1*(3*x5 - x6)) + 6*x1*x5*(x5 - x6)*x6 + 3*x1*x2*(-(x5*x5) + x6*x6)) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x3 + 2*x5)*(x5 + x6) + x2*(3*x3 + x4 + 6*x5 + 2*x6)) + x1*(x2*x2*x2 + 3*(x2*x2)*(x5 + x6) + 6*x5*x6*(x5 + x6) - 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)))) + ml1*ml1*(V2*(2*(x2*x2*x2*x2) + 6*x1*x5*(x5 - x6)*x6 - x2*x2*x2*(x3 + x4 + 4*x6) + 3*x1*x2*(-(x5*x5) + x6*x6) + x2*x2*(x1*(x5 - 3*x6) + 2*x6*(-x3 + x4 + 2*x6))) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x5 + x6)*(x4 + 2*x6) + x2*(x3 + 3*x4 + 2*x5 + 6*x6)) + x1*(x2*x2*x2 + 3*(x2*x2)*(x5 + x6) + 6*x5*x6*(x5 + x6) - 3*x2*(x5*x5 + 4*x5*x6 + x6*x6))))) - 2*Enu*Mn*x1*x2*(-2*V2*x1*(x2*x2*x2*x2) + 4*V2*(x2*x2*x2*x2*x2) + V2*x1*(x2*x2*x2)*x3 + 2*VA*x1*(x2*x2*x2)*x3 - 6*V2*(x2*x2*x2*x2)*x3 - 4*VA*(x2*x2*x2*x2)*x3 + 2*V2*(x2*x2*x2)*(x3*x3) + 4*VA*(x2*x2*x2)*(x3*x3) + V2*x1*(x2*x2*x2)*x4 - 2*VA*x1*(x2*x2*x2)*x4 - 6*V2*(x2*x2*x2*x2)*x4 + 4*VA*(x2*x2*x2*x2)*x4 + 4*V2*(x2*x2*x2)*x3*x4 + 2*V2*(x2*x2*x2)*(x4*x4) - 4*VA*(x2*x2*x2)*(x4*x4) + 4*V2*(x1*x1)*(x2*x2)*x5 + 8*VA*(x1*x1)*(x2*x2)*x5 - 6*V2*x1*(x2*x2*x2)*x5 - 12*VA*x1*(x2*x2*x2)*x5 - 8*V2*(x2*x2*x2*x2)*x5 - 8*VA*(x2*x2*x2*x2)*x5 + 8*V2*x1*(x2*x2)*x3*x5 + 16*VA*x1*(x2*x2)*x3*x5 + 6*V2*(x2*x2*x2)*x3*x5 + 12*VA*(x2*x2*x2)*x3*x5 + 8*V2*x1*(x2*x2)*x4*x5 + 16*VA*x1*(x2*x2)*x4*x5 + 6*V2*(x2*x2*x2)*x4*x5 - 4*VA*(x2*x2*x2)*x4*x5 + 2*V2*(x2*x2)*x3*x4*x5 + 4*VA*(x2*x2)*x3*x4*x5 - 2*V2*(x2*x2)*(x4*x4)*x5 + 4*VA*(x2*x2)*(x4*x4)*x5 - 3*V2*(x1*x1)*x2*(x5*x5) - 6*VA*(x1*x1)*x2*(x5*x5) + 12*V2*x1*(x2*x2)*(x5*x5) + 24*VA*x1*(x2*x2)*(x5*x5) + 8*V2*(x2*x2*x2)*(x5*x5) + 16*VA*(x2*x2*x2)*(x5*x5) - 6*V2*x1*x2*x3*(x5*x5) - 12*VA*x1*x2*x3*(x5*x5) - 4*V2*(x2*x2)*x3*(x5*x5) - 8*VA*(x2*x2)*x3*(x5*x5) - 12*V2*x1*x2*x4*(x5*x5) - 24*VA*x1*x2*x4*(x5*x5) - 6*V2*x1*x2*(x5*x5*x5) - 12*VA*x1*x2*(x5*x5*x5) - 4*V2*(x2*x2)*(x5*x5*x5) - 8*VA*(x2*x2)*(x5*x5*x5) + 6*V2*x1*x4*(x5*x5*x5) + 12*VA*x1*x4*(x5*x5*x5) + 4*V2*(x1*x1)*(x2*x2)*x6 - 8*VA*(x1*x1)*(x2*x2)*x6 - 6*V2*x1*(x2*x2*x2)*x6 + 12*VA*x1*(x2*x2*x2)*x6 - 8*V2*(x2*x2*x2*x2)*x6 + 8*VA*(x2*x2*x2*x2)*x6 + 8*V2*x1*(x2*x2)*x3*x6 - 16*VA*x1*(x2*x2)*x3*x6 + 6*V2*(x2*x2*x2)*x3*x6 + 4*VA*(x2*x2*x2)*x3*x6 - 2*V2*(x2*x2)*(x3*x3)*x6 - 4*VA*(x2*x2)*(x3*x3)*x6 + 8*V2*x1*(x2*x2)*x4*x6 - 16*VA*x1*(x2*x2)*x4*x6 + 6*V2*(x2*x2*x2)*x4*x6 - 12*VA*(x2*x2*x2)*x4*x6 + 2*V2*(x2*x2)*x3*x4*x6 - 4*VA*(x2*x2)*x3*x4*x6 + 16*V2*x1*(x2*x2)*x5*x6 + 8*V2*(x2*x2*x2)*x5*x6 - 6*V2*x1*x2*x3*x5*x6 - 12*VA*x1*x2*x3*x5*x6 - 4*V2*(x2*x2)*x3*x5*x6 - 8*VA*(x2*x2)*x3*x5*x6 - 6*V2*x1*x2*x4*x5*x6 + 12*VA*x1*x2*x4*x5*x6 - 4*V2*(x2*x2)*x4*x5*x6 + 8*VA*(x2*x2)*x4*x5*x6 - 18*V2*x1*x2*(x5*x5)*x6 - 36*VA*x1*x2*(x5*x5)*x6 - 4*V2*(x2*x2)*(x5*x5)*x6 - 8*VA*(x2*x2)*(x5*x5)*x6 + 6*V2*x1*x3*(x5*x5)*x6 + 12*VA*x1*x3*(x5*x5)*x6 + 12*V2*x1*(x5*x5*x5)*x6 + 24*VA*x1*(x5*x5*x5)*x6 - 3*V2*(x1*x1)*x2*(x6*x6) + 6*VA*(x1*x1)*x2*(x6*x6) + 12*V2*x1*(x2*x2)*(x6*x6) - 24*VA*x1*(x2*x2)*(x6*x6) + 8*V2*(x2*x2*x2)*(x6*x6) - 16*VA*(x2*x2*x2)*(x6*x6) - 12*V2*x1*x2*x3*(x6*x6) + 24*VA*x1*x2*x3*(x6*x6) - 6*V2*x1*x2*x4*(x6*x6) + 12*VA*x1*x2*x4*(x6*x6) - 4*V2*(x2*x2)*x4*(x6*x6) + 8*VA*(x2*x2)*x4*(x6*x6) - 18*V2*x1*x2*x5*(x6*x6) + 36*VA*x1*x2*x5*(x6*x6) - 4*V2*(x2*x2)*x5*(x6*x6) + 8*VA*(x2*x2)*x5*(x6*x6) + 6*V2*x1*x4*x5*(x6*x6) - 12*VA*x1*x4*x5*(x6*x6) - 6*V2*x1*x2*(x6*x6*x6) + 12*VA*x1*x2*(x6*x6*x6) - 4*V2*(x2*x2)*(x6*x6*x6) + 8*VA*(x2*x2)*(x6*x6*x6) + 6*V2*x1*x3*(x6*x6*x6) - 12*VA*x1*x3*(x6*x6*x6) + 12*V2*x1*x5*(x6*x6*x6) - 24*VA*x1*x5*(x6*x6*x6) + 2*(ml1*ml1*ml1)*ml2*V2*(x2*x2)*(-x2 + x5 + x6) + ml2*ml2*ml2*ml2*(x2*x2)*(2*VA*(x2 - x5 - x6) + V2*(-x5 + x6)) + ml1*ml1*ml1*ml1*(x2*x2)*(V2*(x5 - x6) + 2*VA*(-x2 + x5 + x6)) - 2*ml1*ml2*V2*(ml2*ml2*(x2*x2)*(x2 - x5 - x6) + x1*(x2*x2*x2 - 6*(x2*x2)*(x5 + x6) - 6*x5*x6*(x5 + x6) + 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6)))) - ml2*ml2*(V2*(-2*(x2*x2*x2*x2) + x2*x2*x2*(x3 + x4 + 4*x5) + x2*x2*(-2*x5*(x3 - x4 + 2*x5) + x1*(3*x5 - x6)) + 6*x1*x5*(x5 - x6)*x6 + 3*x1*x2*(-(x5*x5) + x6*x6)) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x3 + 2*x5)*(x5 + x6) + x2*(3*x3 + x4 + 6*x5 + 2*x6)) + x1*(x2*x2*x2 + 3*(x2*x2)*(x5 + x6) + 6*x5*x6*(x5 + x6) - 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)))) + ml1*ml1*(V2*(2*(x2*x2*x2*x2) + 6*x1*x5*(x5 - x6)*x6 - x2*x2*x2*(x3 + x4 + 4*x6) + 3*x1*x2*(-(x5*x5) + x6*x6) + x2*x2*(x1*(x5 - 3*x6) + 2*x6*(-x3 + x4 + 2*x6))) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x5 + x6)*(x4 + 2*x6) + x2*(x3 + 3*x4 + 2*x5 + 6*x6)) + x1*(x2*x2*x2 + 3*(x2*x2)*(x5 + x6) + 6*x5*x6*(x5 + x6) - 3*x2*(x5*x5 + 4*x5*x6 + x6*x6))))) + x2*x2*(4*(Mn*Mn)*V2*x1*(x2*x2*x2*x2) - 8*(Mn*Mn)*V2*(x2*x2*x2*x2*x2) - 2*(Mn*Mn)*V2*x1*(x2*x2*x2)*x3 - 4*(Mn*Mn)*VA*x1*(x2*x2*x2)*x3 + 12*(Mn*Mn)*V2*(x2*x2*x2*x2)*x3 + 8*(Mn*Mn)*VA*(x2*x2*x2*x2)*x3 - 4*(Mn*Mn)*V2*(x2*x2*x2)*(x3*x3) - 8*(Mn*Mn)*VA*(x2*x2*x2)*(x3*x3) - 2*(Mn*Mn)*V2*x1*(x2*x2*x2)*x4 + 4*(Mn*Mn)*VA*x1*(x2*x2*x2)*x4 + 12*(Mn*Mn)*V2*(x2*x2*x2*x2)*x4 - 8*(Mn*Mn)*VA*(x2*x2*x2*x2)*x4 - 8*(Mn*Mn)*V2*(x2*x2*x2)*x3*x4 - 4*(Mn*Mn)*V2*(x2*x2*x2)*(x4*x4) + 8*(Mn*Mn)*VA*(x2*x2*x2)*(x4*x4) - 4*(Mn*Mn)*V2*(x1*x1)*(x2*x2)*x5 - 8*(Mn*Mn)*VA*(x1*x1)*(x2*x2)*x5 + V2*(x1*x1*x1)*(x2*x2)*x5 + 2*VA*(x1*x1*x1)*(x2*x2)*x5 + 4*(Mn*Mn)*V2*x1*(x2*x2*x2)*x5 + 8*(Mn*Mn)*VA*x1*(x2*x2*x2)*x5 - 2*V2*(x1*x1)*(x2*x2*x2)*x5 - 4*VA*(x1*x1)*(x2*x2*x2)*x5 + 16*(Mn*Mn)*V2*(x2*x2*x2*x2)*x5 + 16*(Mn*Mn)*VA*(x2*x2*x2*x2)*x5 - 8*(Mn*Mn)*V2*x1*(x2*x2)*x3*x5 - 16*(Mn*Mn)*VA*x1*(x2*x2)*x3*x5 + 2*V2*(x1*x1)*(x2*x2)*x3*x5 + 4*VA*(x1*x1)*(x2*x2)*x3*x5 - 12*(Mn*Mn)*V2*(x2*x2*x2)*x3*x5 - 24*(Mn*Mn)*VA*(x2*x2*x2)*x3*x5 - 8*(Mn*Mn)*V2*x1*(x2*x2)*x4*x5 - 16*(Mn*Mn)*VA*x1*(x2*x2)*x4*x5 + 2*V2*(x1*x1)*(x2*x2)*x4*x5 + 4*VA*(x1*x1)*(x2*x2)*x4*x5 - 12*(Mn*Mn)*V2*(x2*x2*x2)*x4*x5 + 8*(Mn*Mn)*VA*(x2*x2*x2)*x4*x5 - 4*(Mn*Mn)*V2*(x2*x2)*x3*x4*x5 - 8*(Mn*Mn)*VA*(x2*x2)*x3*x4*x5 + 4*(Mn*Mn)*V2*(x2*x2)*(x4*x4)*x5 - 8*(Mn*Mn)*VA*(x2*x2)*(x4*x4)*x5 + 2*(Mn*Mn)*V2*(x1*x1)*x2*(x5*x5) + 4*(Mn*Mn)*VA*(x1*x1)*x2*(x5*x5) - V2*(x1*x1*x1)*x2*(x5*x5) - 2*VA*(x1*x1*x1)*x2*(x5*x5) - 8*(Mn*Mn)*V2*x1*(x2*x2)*(x5*x5) - 16*(Mn*Mn)*VA*x1*(x2*x2)*(x5*x5) + 4*V2*(x1*x1)*(x2*x2)*(x5*x5) + 8*VA*(x1*x1)*(x2*x2)*(x5*x5) - 16*(Mn*Mn)*V2*(x2*x2*x2)*(x5*x5) - 32*(Mn*Mn)*VA*(x2*x2*x2)*(x5*x5) + 4*(Mn*Mn)*V2*x1*x2*x3*(x5*x5) + 8*(Mn*Mn)*VA*x1*x2*x3*(x5*x5) - 2*V2*(x1*x1)*x2*x3*(x5*x5) - 4*VA*(x1*x1)*x2*x3*(x5*x5) + 8*(Mn*Mn)*V2*(x2*x2)*x3*(x5*x5) + 16*(Mn*Mn)*VA*(x2*x2)*x3*(x5*x5) + 8*(Mn*Mn)*V2*x1*x2*x4*(x5*x5) + 16*(Mn*Mn)*VA*x1*x2*x4*(x5*x5) - 4*V2*(x1*x1)*x2*x4*(x5*x5) - 8*VA*(x1*x1)*x2*x4*(x5*x5) + 4*(Mn*Mn)*V2*x1*x2*(x5*x5*x5) + 8*(Mn*Mn)*VA*x1*x2*(x5*x5*x5) - 2*V2*(x1*x1)*x2*(x5*x5*x5) - 4*VA*(x1*x1)*x2*(x5*x5*x5) + 8*(Mn*Mn)*V2*(x2*x2)*(x5*x5*x5) + 16*(Mn*Mn)*VA*(x2*x2)*(x5*x5*x5) - 4*(Mn*Mn)*V2*x1*x4*(x5*x5*x5) - 8*(Mn*Mn)*VA*x1*x4*(x5*x5*x5) + 2*V2*(x1*x1)*x4*(x5*x5*x5) + 4*VA*(x1*x1)*x4*(x5*x5*x5) + 4*(ml1*ml1*ml1)*ml2*(Mn*Mn)*V2*(x2*x2)*(x2 - x5 - x6) - 4*(Mn*Mn)*V2*(x1*x1)*(x2*x2)*x6 + 8*(Mn*Mn)*VA*(x1*x1)*(x2*x2)*x6 + V2*(x1*x1*x1)*(x2*x2)*x6 - 2*VA*(x1*x1*x1)*(x2*x2)*x6 + 4*(Mn*Mn)*V2*x1*(x2*x2*x2)*x6 - 8*(Mn*Mn)*VA*x1*(x2*x2*x2)*x6 - 2*V2*(x1*x1)*(x2*x2*x2)*x6 + 4*VA*(x1*x1)*(x2*x2*x2)*x6 + 16*(Mn*Mn)*V2*(x2*x2*x2*x2)*x6 - 16*(Mn*Mn)*VA*(x2*x2*x2*x2)*x6 - 8*(Mn*Mn)*V2*x1*(x2*x2)*x3*x6 + 16*(Mn*Mn)*VA*x1*(x2*x2)*x3*x6 + 2*V2*(x1*x1)*(x2*x2)*x3*x6 - 4*VA*(x1*x1)*(x2*x2)*x3*x6 - 12*(Mn*Mn)*V2*(x2*x2*x2)*x3*x6 - 8*(Mn*Mn)*VA*(x2*x2*x2)*x3*x6 + 4*(Mn*Mn)*V2*(x2*x2)*(x3*x3)*x6 + 8*(Mn*Mn)*VA*(x2*x2)*(x3*x3)*x6 - 8*(Mn*Mn)*V2*x1*(x2*x2)*x4*x6 + 16*(Mn*Mn)*VA*x1*(x2*x2)*x4*x6 + 2*V2*(x1*x1)*(x2*x2)*x4*x6 - 4*VA*(x1*x1)*(x2*x2)*x4*x6 - 12*(Mn*Mn)*V2*(x2*x2*x2)*x4*x6 + 24*(Mn*Mn)*VA*(x2*x2*x2)*x4*x6 - 4*(Mn*Mn)*V2*(x2*x2)*x3*x4*x6 + 8*(Mn*Mn)*VA*(x2*x2)*x3*x4*x6 - 16*(Mn*Mn)*V2*x1*(x2*x2)*x5*x6 + 4*V2*(x1*x1)*(x2*x2)*x5*x6 - 16*(Mn*Mn)*V2*(x2*x2*x2)*x5*x6 + 4*(Mn*Mn)*V2*x1*x2*x3*x5*x6 + 8*(Mn*Mn)*VA*x1*x2*x3*x5*x6 - 2*V2*(x1*x1)*x2*x3*x5*x6 - 4*VA*(x1*x1)*x2*x3*x5*x6 + 8*(Mn*Mn)*V2*(x2*x2)*x3*x5*x6 + 16*(Mn*Mn)*VA*(x2*x2)*x3*x5*x6 + 4*(Mn*Mn)*V2*x1*x2*x4*x5*x6 - 8*(Mn*Mn)*VA*x1*x2*x4*x5*x6 - 2*V2*(x1*x1)*x2*x4*x5*x6 + 4*VA*(x1*x1)*x2*x4*x5*x6 + 8*(Mn*Mn)*V2*(x2*x2)*x4*x5*x6 - 16*(Mn*Mn)*VA*(x2*x2)*x4*x5*x6 + 12*(Mn*Mn)*V2*x1*x2*(x5*x5)*x6 + 24*(Mn*Mn)*VA*x1*x2*(x5*x5)*x6 - 6*V2*(x1*x1)*x2*(x5*x5)*x6 - 12*VA*(x1*x1)*x2*(x5*x5)*x6 + 8*(Mn*Mn)*V2*(x2*x2)*(x5*x5)*x6 + 16*(Mn*Mn)*VA*(x2*x2)*(x5*x5)*x6 - 4*(Mn*Mn)*V2*x1*x3*(x5*x5)*x6 - 8*(Mn*Mn)*VA*x1*x3*(x5*x5)*x6 + 2*V2*(x1*x1)*x3*(x5*x5)*x6 + 4*VA*(x1*x1)*x3*(x5*x5)*x6 - 8*(Mn*Mn)*V2*x1*(x5*x5*x5)*x6 - 16*(Mn*Mn)*VA*x1*(x5*x5*x5)*x6 + 4*V2*(x1*x1)*(x5*x5*x5)*x6 + 8*VA*(x1*x1)*(x5*x5*x5)*x6 + 2*(Mn*Mn)*V2*(x1*x1)*x2*(x6*x6) - 4*(Mn*Mn)*VA*(x1*x1)*x2*(x6*x6) - V2*(x1*x1*x1)*x2*(x6*x6) + 2*VA*(x1*x1*x1)*x2*(x6*x6) - 8*(Mn*Mn)*V2*x1*(x2*x2)*(x6*x6) + 16*(Mn*Mn)*VA*x1*(x2*x2)*(x6*x6) + 4*V2*(x1*x1)*(x2*x2)*(x6*x6) - 8*VA*(x1*x1)*(x2*x2)*(x6*x6) - 16*(Mn*Mn)*V2*(x2*x2*x2)*(x6*x6) + 32*(Mn*Mn)*VA*(x2*x2*x2)*(x6*x6) + 8*(Mn*Mn)*V2*x1*x2*x3*(x6*x6) - 16*(Mn*Mn)*VA*x1*x2*x3*(x6*x6) - 4*V2*(x1*x1)*x2*x3*(x6*x6) + 8*VA*(x1*x1)*x2*x3*(x6*x6) + 4*(Mn*Mn)*V2*x1*x2*x4*(x6*x6) - 8*(Mn*Mn)*VA*x1*x2*x4*(x6*x6) - 2*V2*(x1*x1)*x2*x4*(x6*x6) + 4*VA*(x1*x1)*x2*x4*(x6*x6) + 8*(Mn*Mn)*V2*(x2*x2)*x4*(x6*x6) - 16*(Mn*Mn)*VA*(x2*x2)*x4*(x6*x6) + 12*(Mn*Mn)*V2*x1*x2*x5*(x6*x6) - 24*(Mn*Mn)*VA*x1*x2*x5*(x6*x6) - 6*V2*(x1*x1)*x2*x5*(x6*x6) + 12*VA*(x1*x1)*x2*x5*(x6*x6) + 8*(Mn*Mn)*V2*(x2*x2)*x5*(x6*x6) - 16*(Mn*Mn)*VA*(x2*x2)*x5*(x6*x6) - 4*(Mn*Mn)*V2*x1*x4*x5*(x6*x6) + 8*(Mn*Mn)*VA*x1*x4*x5*(x6*x6) + 2*V2*(x1*x1)*x4*x5*(x6*x6) - 4*VA*(x1*x1)*x4*x5*(x6*x6) + 4*(Mn*Mn)*V2*x1*x2*(x6*x6*x6) - 8*(Mn*Mn)*VA*x1*x2*(x6*x6*x6) - 2*V2*(x1*x1)*x2*(x6*x6*x6) + 4*VA*(x1*x1)*x2*(x6*x6*x6) + 8*(Mn*Mn)*V2*(x2*x2)*(x6*x6*x6) - 16*(Mn*Mn)*VA*(x2*x2)*(x6*x6*x6) - 4*(Mn*Mn)*V2*x1*x3*(x6*x6*x6) + 8*(Mn*Mn)*VA*x1*x3*(x6*x6*x6) + 2*V2*(x1*x1)*x3*(x6*x6*x6) - 4*VA*(x1*x1)*x3*(x6*x6*x6) - 8*(Mn*Mn)*V2*x1*x5*(x6*x6*x6) + 16*(Mn*Mn)*VA*x1*x5*(x6*x6*x6) + 4*V2*(x1*x1)*x5*(x6*x6*x6) - 8*VA*(x1*x1)*x5*(x6*x6*x6) + 2*(ml1*ml1*ml1*ml1)*(Mn*Mn)*(x2*x2)*(2*VA*(x2 - x5 - x6) + V2*(-x5 + x6)) + 2*(ml2*ml2*ml2*ml2)*(Mn*Mn)*(x2*x2)*(V2*(x5 - x6) + 2*VA*(-x2 + x5 + x6)) + 2*ml1*ml2*V2*(2*(ml2*ml2)*(Mn*Mn)*(x2*x2)*(x2 - x5 - x6) - x1*x1*(x2*x2*x2 - 2*(x2*x2)*(x5 + x6) - 2*x5*x6*(x5 + x6) + x2*(x5*x5 + 4*x5*x6 + x6*x6)) + 2*(Mn*Mn)*(-(x1*(x2*x2*x2 + 2*(x2*x2)*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6))) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6))))) + ml2*ml2*(x1*x1*(-(V2*(x5 - x6)*(x2*x2 + 2*x5*x6 - x2*(x5 + x6))) - 2*VA*(x2*x2*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6))) + 2*(Mn*Mn)*(V2*(-2*(x2*x2*x2*x2) + x2*x2*x2*(x3 + x4 + 4*x5) + 2*x1*x5*(x5 - x6)*x6 + x1*x2*(-(x5*x5) + x6*x6) + x2*x2*(-2*x5*(x3 - x4 + 2*x5) + x1*(x5 + x6))) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x3 + 2*x5)*(x5 + x6) + x2*(3*x3 + x4 + 6*x5 + 2*x6)) + x1*(x2*x2*x2 + x2*x2*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6))))) + ml1*ml1*(x1*x1*(V2*(x5 - x6)*(x2*x2 + 2*x5*x6 - x2*(x5 + x6)) + 2*VA*(x2*x2*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6))) - 2*(Mn*Mn)*(V2*(2*(x2*x2*x2*x2) + 2*x1*x5*(x5 - x6)*x6 - x2*x2*x2*(x3 + x4 + 4*x6) + x1*x2*(-(x5*x5) + x6*x6) - x2*x2*(2*(x3 - x4 - 2*x6)*x6 + x1*(x5 + x6))) + 2*VA*(x2*x2*(-2*(x2*x2) - 2*(x5 + x6)*(x4 + 2*x6) + x2*(x3 + 3*x4 + 2*x5 + 6*x6)) + x1*(x2*x2*x2 + x2*x2*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6)))))) + A2*(2*(Enu*Enu)*(Mn*Mn)*x1*(-2*x1*(x2*x2*x2*x2) + 4*(x2*x2*x2*x2*x2) + x1*(x2*x2*x2)*x3 - 6*(x2*x2*x2*x2)*x3 + 2*(x2*x2*x2)*(x3*x3) + x1*(x2*x2*x2)*x4 - 6*(x2*x2*x2*x2)*x4 + 4*(x2*x2*x2)*x3*x4 + 2*(x2*x2*x2)*(x4*x4) + 4*(x1*x1)*(x2*x2)*x5 - 6*x1*(x2*x2*x2)*x5 - 8*(x2*x2*x2*x2)*x5 + 8*x1*(x2*x2)*x3*x5 + 6*(x2*x2*x2)*x3*x5 + 8*x1*(x2*x2)*x4*x5 + 6*(x2*x2*x2)*x4*x5 + 2*(x2*x2)*x3*x4*x5 - 2*(x2*x2)*(x4*x4)*x5 - 3*(x1*x1)*x2*(x5*x5) + 12*x1*(x2*x2)*(x5*x5) + 8*(x2*x2*x2)*(x5*x5) - 6*x1*x2*x3*(x5*x5) - 4*(x2*x2)*x3*(x5*x5) - 12*x1*x2*x4*(x5*x5) - 6*x1*x2*(x5*x5*x5) - 4*(x2*x2)*(x5*x5*x5) + 6*x1*x4*(x5*x5*x5) + 2*(ml1*ml1*ml1)*ml2*(x2*x2)*(x2 - x5 - x6) + ml1*ml1*ml1*ml1*(x2*x2)*(x5 - x6) + 4*(x1*x1)*(x2*x2)*x6 - 6*x1*(x2*x2*x2)*x6 - 8*(x2*x2*x2*x2)*x6 + 8*x1*(x2*x2)*x3*x6 + 6*(x2*x2*x2)*x3*x6 - 2*(x2*x2)*(x3*x3)*x6 + 8*x1*(x2*x2)*x4*x6 + 6*(x2*x2*x2)*x4*x6 + 2*(x2*x2)*x3*x4*x6 + 16*x1*(x2*x2)*x5*x6 + 8*(x2*x2*x2)*x5*x6 - 6*x1*x2*x3*x5*x6 - 4*(x2*x2)*x3*x5*x6 - 6*x1*x2*x4*x5*x6 - 4*(x2*x2)*x4*x5*x6 - 18*x1*x2*(x5*x5)*x6 - 4*(x2*x2)*(x5*x5)*x6 + 6*x1*x3*(x5*x5)*x6 + 12*x1*(x5*x5*x5)*x6 - 3*(x1*x1)*x2*(x6*x6) + 12*x1*(x2*x2)*(x6*x6) + 8*(x2*x2*x2)*(x6*x6) - 12*x1*x2*x3*(x6*x6) - 6*x1*x2*x4*(x6*x6) - 4*(x2*x2)*x4*(x6*x6) - 18*x1*x2*x5*(x6*x6) - 4*(x2*x2)*x5*(x6*x6) + 6*x1*x4*x5*(x6*x6) - 6*x1*x2*(x6*x6*x6) - 4*(x2*x2)*(x6*x6*x6) + 6*x1*x3*(x6*x6*x6) + 12*x1*x5*(x6*x6*x6) + ml2*ml2*ml2*ml2*(x2*x2)*(-x5 + x6) + ml2*ml2*(2*(x2*x2*x2*x2) - x2*x2*x2*(x3 + x4 + 4*x5) + 6*x1*x5*x6*(-x5 + x6) + 3*x1*x2*(x5*x5 - x6*x6) + x2*x2*(2*x5*(x3 - x4 + 2*x5) + x1*(-3*x5 + x6))) + ml1*ml1*(2*(x2*x2*x2*x2) + 6*x1*x5*(x5 - x6)*x6 - x2*x2*x2*(x3 + x4 + 4*x6) + 3*x1*x2*(-(x5*x5) + x6*x6) + x2*x2*(x1*(x5 - 3*x6) + 2*x6*(-x3 + x4 + 2*x6))) + 2*ml1*ml2*(ml2*ml2*(x2*x2)*(x2 - x5 - x6) + x1*(x2*x2*x2 - 6*(x2*x2)*(x5 + x6) - 6*x5*x6*(x5 + x6) + 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6))))) - 2*Enu*Mn*x1*x2*(-2*x1*(x2*x2*x2*x2) + 4*(x2*x2*x2*x2*x2) + x1*(x2*x2*x2)*x3 - 6*(x2*x2*x2*x2)*x3 + 2*(x2*x2*x2)*(x3*x3) + x1*(x2*x2*x2)*x4 - 6*(x2*x2*x2*x2)*x4 + 4*(x2*x2*x2)*x3*x4 + 2*(x2*x2*x2)*(x4*x4) + 4*(x1*x1)*(x2*x2)*x5 - 6*x1*(x2*x2*x2)*x5 - 8*(x2*x2*x2*x2)*x5 + 8*x1*(x2*x2)*x3*x5 + 6*(x2*x2*x2)*x3*x5 + 8*x1*(x2*x2)*x4*x5 + 6*(x2*x2*x2)*x4*x5 + 2*(x2*x2)*x3*x4*x5 - 2*(x2*x2)*(x4*x4)*x5 - 3*(x1*x1)*x2*(x5*x5) + 12*x1*(x2*x2)*(x5*x5) + 8*(x2*x2*x2)*(x5*x5) - 6*x1*x2*x3*(x5*x5) - 4*(x2*x2)*x3*(x5*x5) - 12*x1*x2*x4*(x5*x5) - 6*x1*x2*(x5*x5*x5) - 4*(x2*x2)*(x5*x5*x5) + 6*x1*x4*(x5*x5*x5) + 2*(ml1*ml1*ml1)*ml2*(x2*x2)*(x2 - x5 - x6) + ml1*ml1*ml1*ml1*(x2*x2)*(x5 - x6) + 4*(x1*x1)*(x2*x2)*x6 - 6*x1*(x2*x2*x2)*x6 - 8*(x2*x2*x2*x2)*x6 + 8*x1*(x2*x2)*x3*x6 + 6*(x2*x2*x2)*x3*x6 - 2*(x2*x2)*(x3*x3)*x6 + 8*x1*(x2*x2)*x4*x6 + 6*(x2*x2*x2)*x4*x6 + 2*(x2*x2)*x3*x4*x6 + 16*x1*(x2*x2)*x5*x6 + 8*(x2*x2*x2)*x5*x6 - 6*x1*x2*x3*x5*x6 - 4*(x2*x2)*x3*x5*x6 - 6*x1*x2*x4*x5*x6 - 4*(x2*x2)*x4*x5*x6 - 18*x1*x2*(x5*x5)*x6 - 4*(x2*x2)*(x5*x5)*x6 + 6*x1*x3*(x5*x5)*x6 + 12*x1*(x5*x5*x5)*x6 - 3*(x1*x1)*x2*(x6*x6) + 12*x1*(x2*x2)*(x6*x6) + 8*(x2*x2*x2)*(x6*x6) - 12*x1*x2*x3*(x6*x6) - 6*x1*x2*x4*(x6*x6) - 4*(x2*x2)*x4*(x6*x6) - 18*x1*x2*x5*(x6*x6) - 4*(x2*x2)*x5*(x6*x6) + 6*x1*x4*x5*(x6*x6) - 6*x1*x2*(x6*x6*x6) - 4*(x2*x2)*(x6*x6*x6) + 6*x1*x3*(x6*x6*x6) + 12*x1*x5*(x6*x6*x6) + ml2*ml2*ml2*ml2*(x2*x2)*(-x5 + x6) + ml2*ml2*(2*(x2*x2*x2*x2) - x2*x2*x2*(x3 + x4 + 4*x5) + 6*x1*x5*x6*(-x5 + x6) + 3*x1*x2*(x5*x5 - x6*x6) + x2*x2*(2*x5*(x3 - x4 + 2*x5) + x1*(-3*x5 + x6))) + ml1*ml1*(2*(x2*x2*x2*x2) + 6*x1*x5*(x5 - x6)*x6 - x2*x2*x2*(x3 + x4 + 4*x6) + 3*x1*x2*(-(x5*x5) + x6*x6) + x2*x2*(x1*(x5 - 3*x6) + 2*x6*(-x3 + x4 + 2*x6))) + 2*ml1*ml2*(ml2*ml2*(x2*x2)*(x2 - x5 - x6) + x1*(x2*x2*x2 - 6*(x2*x2)*(x5 + x6) - 6*x5*x6*(x5 + x6) + 3*x2*(x5*x5 + 4*x5*x6 + x6*x6)) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6))))) + x2*x2*(-4*(ml2*ml2)*(Mn*Mn)*(x2*x2*x2*x2) + 4*(Mn*Mn)*x1*(x2*x2*x2*x2) - 8*(Mn*Mn)*(x2*x2*x2*x2*x2) + 2*(ml2*ml2)*(Mn*Mn)*(x2*x2*x2)*x3 - 2*(Mn*Mn)*x1*(x2*x2*x2)*x3 + 12*(Mn*Mn)*(x2*x2*x2*x2)*x3 - 4*(Mn*Mn)*(x2*x2*x2)*(x3*x3) + 2*(ml2*ml2)*(Mn*Mn)*(x2*x2*x2)*x4 - 2*(Mn*Mn)*x1*(x2*x2*x2)*x4 + 12*(Mn*Mn)*(x2*x2*x2*x2)*x4 - 8*(Mn*Mn)*(x2*x2*x2)*x3*x4 - 4*(Mn*Mn)*(x2*x2*x2)*(x4*x4) + 2*(ml2*ml2*ml2*ml2)*(Mn*Mn)*(x2*x2)*x5 + 2*(ml2*ml2)*(Mn*Mn)*x1*(x2*x2)*x5 - ml2*ml2*(x1*x1)*(x2*x2)*x5 - 4*(Mn*Mn)*(x1*x1)*(x2*x2)*x5 + x1*x1*x1*(x2*x2)*x5 + 8*(ml2*ml2)*(Mn*Mn)*(x2*x2*x2)*x5 + 4*(Mn*Mn)*x1*(x2*x2*x2)*x5 - 2*(x1*x1)*(x2*x2*x2)*x5 + 16*(Mn*Mn)*(x2*x2*x2*x2)*x5 - 4*(ml2*ml2)*(Mn*Mn)*(x2*x2)*x3*x5 - 8*(Mn*Mn)*x1*(x2*x2)*x3*x5 + 2*(x1*x1)*(x2*x2)*x3*x5 - 12*(Mn*Mn)*(x2*x2*x2)*x3*x5 + 4*(ml2*ml2)*(Mn*Mn)*(x2*x2)*x4*x5 - 8*(Mn*Mn)*x1*(x2*x2)*x4*x5 + 2*(x1*x1)*(x2*x2)*x4*x5 - 12*(Mn*Mn)*(x2*x2*x2)*x4*x5 - 4*(Mn*Mn)*(x2*x2)*x3*x4*x5 + 4*(Mn*Mn)*(x2*x2)*(x4*x4)*x5 - 2*(ml2*ml2)*(Mn*Mn)*x1*x2*(x5*x5) + ml2*ml2*(x1*x1)*x2*(x5*x5) + 2*(Mn*Mn)*(x1*x1)*x2*(x5*x5) - x1*x1*x1*x2*(x5*x5) - 8*(ml2*ml2)*(Mn*Mn)*(x2*x2)*(x5*x5) - 8*(Mn*Mn)*x1*(x2*x2)*(x5*x5) + 4*(x1*x1)*(x2*x2)*(x5*x5) - 16*(Mn*Mn)*(x2*x2*x2)*(x5*x5) + 4*(Mn*Mn)*x1*x2*x3*(x5*x5) - 2*(x1*x1)*x2*x3*(x5*x5) + 8*(Mn*Mn)*(x2*x2)*x3*(x5*x5) + 8*(Mn*Mn)*x1*x2*x4*(x5*x5) - 4*(x1*x1)*x2*x4*(x5*x5) + 4*(Mn*Mn)*x1*x2*(x5*x5*x5) - 2*(x1*x1)*x2*(x5*x5*x5) + 8*(Mn*Mn)*(x2*x2)*(x5*x5*x5) - 4*(Mn*Mn)*x1*x4*(x5*x5*x5) + 2*(x1*x1)*x4*(x5*x5*x5) - 2*(ml2*ml2*ml2*ml2)*(Mn*Mn)*(x2*x2)*x6 + 2*(ml2*ml2)*(Mn*Mn)*x1*(x2*x2)*x6 + ml2*ml2*(x1*x1)*(x2*x2)*x6 - 4*(Mn*Mn)*(x1*x1)*(x2*x2)*x6 + x1*x1*x1*(x2*x2)*x6 + 4*(Mn*Mn)*x1*(x2*x2*x2)*x6 - 2*(x1*x1)*(x2*x2*x2)*x6 + 16*(Mn*Mn)*(x2*x2*x2*x2)*x6 - 8*(Mn*Mn)*x1*(x2*x2)*x3*x6 + 2*(x1*x1)*(x2*x2)*x3*x6 - 12*(Mn*Mn)*(x2*x2*x2)*x3*x6 + 4*(Mn*Mn)*(x2*x2)*(x3*x3)*x6 - 8*(Mn*Mn)*x1*(x2*x2)*x4*x6 + 2*(x1*x1)*(x2*x2)*x4*x6 - 12*(Mn*Mn)*(x2*x2*x2)*x4*x6 - 4*(Mn*Mn)*(x2*x2)*x3*x4*x6 - 16*(Mn*Mn)*x1*(x2*x2)*x5*x6 + 4*(x1*x1)*(x2*x2)*x5*x6 - 16*(Mn*Mn)*(x2*x2*x2)*x5*x6 + 4*(Mn*Mn)*x1*x2*x3*x5*x6 - 2*(x1*x1)*x2*x3*x5*x6 + 8*(Mn*Mn)*(x2*x2)*x3*x5*x6 + 4*(Mn*Mn)*x1*x2*x4*x5*x6 - 2*(x1*x1)*x2*x4*x5*x6 + 8*(Mn*Mn)*(x2*x2)*x4*x5*x6 + 4*(ml2*ml2)*(Mn*Mn)*x1*(x5*x5)*x6 - 2*(ml2*ml2)*(x1*x1)*(x5*x5)*x6 + 12*(Mn*Mn)*x1*x2*(x5*x5)*x6 - 6*(x1*x1)*x2*(x5*x5)*x6 + 8*(Mn*Mn)*(x2*x2)*(x5*x5)*x6 - 4*(Mn*Mn)*x1*x3*(x5*x5)*x6 + 2*(x1*x1)*x3*(x5*x5)*x6 - 8*(Mn*Mn)*x1*(x5*x5*x5)*x6 + 4*(x1*x1)*(x5*x5*x5)*x6 + 2*(ml2*ml2)*(Mn*Mn)*x1*x2*(x6*x6) - ml2*ml2*(x1*x1)*x2*(x6*x6) + 2*(Mn*Mn)*(x1*x1)*x2*(x6*x6) - x1*x1*x1*x2*(x6*x6) - 8*(Mn*Mn)*x1*(x2*x2)*(x6*x6) + 4*(x1*x1)*(x2*x2)*(x6*x6) - 16*(Mn*Mn)*(x2*x2*x2)*(x6*x6) + 8*(Mn*Mn)*x1*x2*x3*(x6*x6) - 4*(x1*x1)*x2*x3*(x6*x6) + 4*(Mn*Mn)*x1*x2*x4*(x6*x6) - 2*(x1*x1)*x2*x4*(x6*x6) + 8*(Mn*Mn)*(x2*x2)*x4*(x6*x6) - 4*(ml2*ml2)*(Mn*Mn)*x1*x5*(x6*x6) + 2*(ml2*ml2)*(x1*x1)*x5*(x6*x6) + 12*(Mn*Mn)*x1*x2*x5*(x6*x6) - 6*(x1*x1)*x2*x5*(x6*x6) + 8*(Mn*Mn)*(x2*x2)*x5*(x6*x6) - 4*(Mn*Mn)*x1*x4*x5*(x6*x6) + 2*(x1*x1)*x4*x5*(x6*x6) + 4*(Mn*Mn)*x1*x2*(x6*x6*x6) - 2*(x1*x1)*x2*(x6*x6*x6) + 8*(Mn*Mn)*(x2*x2)*(x6*x6*x6) - 4*(Mn*Mn)*x1*x3*(x6*x6*x6) + 2*(x1*x1)*x3*(x6*x6*x6) - 8*(Mn*Mn)*x1*x5*(x6*x6*x6) + 4*(x1*x1)*x5*(x6*x6*x6) + 2*(ml1*ml1*ml1*ml1)*(Mn*Mn)*(x2*x2)*(-x5 + x6) + 4*(ml1*ml1*ml1)*ml2*(Mn*Mn)*(x2*x2)*(-x2 + x5 + x6) + ml1*ml1*(x1*x1*(x5 - x6)*(x2*x2 + 2*x5*x6 - x2*(x5 + x6)) + 2*(Mn*Mn)*(-2*(x2*x2*x2*x2) + 2*x1*x5*x6*(-x5 + x6) + x2*x2*x2*(x3 + x4 + 4*x6) + x1*x2*(x5*x5 - x6*x6) + x2*x2*(2*(x3 - x4 - 2*x6)*x6 + x1*(x5 + x6)))) - 2*ml1*ml2*(2*(ml2*ml2)*(Mn*Mn)*(x2*x2)*(x2 - x5 - x6) - x1*x1*(x2*x2*x2 - 2*(x2*x2)*(x5 + x6) - 2*x5*x6*(x5 + x6) + x2*(x5*x5 + 4*x5*x6 + x6*x6)) + 2*(Mn*Mn)*(-(x1*(x2*x2*x2 + 2*(x2*x2)*(x5 + x6) + 2*x5*x6*(x5 + x6) - x2*(x5*x5 + 4*x5*x6 + x6*x6))) + x2*x2*(4*(x2*x2) + (x5 + x6)*(x3 + x4 + 2*(x5 + x6)) - x2*(3*x3 + 3*x4 + 4*(x5 + x6)))))))))*(Z*Z))/(Enu*Enu*(Mn*Mn)*(x1*x1)*(x2*x2*x2*x2)*((x1 + 2*x3)*(x1 + 2*x3))*((x1 + 2*x4)*(x1 + 2*x4)));


#     return diff_xsec*const.const.invGeV2_to_attobarn
