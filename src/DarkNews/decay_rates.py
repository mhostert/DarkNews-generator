import logging

import numpy as np

logger = logging.getLogger("logger." + __name__)

from DarkNews import const
from DarkNews.amplitudes import _is_zero
from DarkNews.const import MW, MZBOSON, eQED, gweak
from DarkNews.kernels import decay_kernel

# fmt: off
# ############################################################################
'''
    Scalar and vector boson decay rates -- always summed over final state hels
'''

# S -> ell ell
def gamma_S_to_ell_ell(vertex, mS, m_ell):
    r = m_ell/mS
    # beta^3 for a scalar coupling: this used to be sqrt(1-4r^2)**(3/2) = beta^(3/2).
    gamma = np.abs(vertex)**2*mS/(8*np.pi) * (1-4*r**2)**(3./2.)
    return gamma

# V -> ell ell
def gamma_V_to_ell_ell(vertex, mV, m_ell):
    r = m_ell/mV
    gamma = np.abs(vertex)**2*mV/(12*np.pi) * np.sqrt(1-4*r**2)*(1 + 2*r**2)
    return gamma



# ###########################################
'''
Heavy neutral lepton decay rates -- polarized (h=+1 or -1).
Averaged rates are found by summing (gamma_h=1 + gamma_h=-1)/2

CONVENTIONS, common to the three two-body channels below (and checked against explicit
Dirac spinors in tests/spinor_reference.py and tests/test_decays.py):

  * the Lagrangian is the one the scattering amplitudes use, with a left-handed light
    neutrino. For a parent N_i decaying to a lighter N_j the decay vertices are the
    hermitian conjugates of the production ones:

        vector  d_ij  Nbar_j gamma^mu P_L N_i  Z'_mu
        scalar  s_ij  Nbar_j P_R N_i  h'
        dipole  t_ij  Nbar_j sigma^{mu nu} P_R N_i  F_{mu nu}      (t_ij = mu_tr/2)

    For a Majorana HNL both the operator and its conjugate reach the same final state, so
    the effective vertices are d (gamma P_L - gamma P_R), s (P_R + P_L) and
    t (sigma P_R - sigma P_L) for real couplings: the angular distribution is flat and,
    for a massless daughter, the rate is twice the Dirac one.

  * `cost` is ALWAYS the cosine of the angle between the DAUGHTER NEUTRINO N_j and the z
    axis, where z is the direction of flight of the parent (the helicity axis). The boson
    (Z', h', photon) is back to back, at -cost. This is the variable the generator
    samples: phase_space.two_body_decay puts the daughter at `cost`.

    The scalar and photon formulas used to be written in terms of the BOSON angle while
    the vector one used the daughter angle, and the generator read all three as the
    daughter angle -- so a polarized Dirac HNL decaying to a photon or an on-shell scalar
    came out with its forward/backward asymmetry mirrored.

  * h = +1/-1 is the helicity of the parent, i.e. its spin projection on z.
'''

# d(gamma)/d(cos(theta))   Ni(k) -> Nj(k1) S(k2),  theta = angle of the daughter Nj (k1) with z
def diff_gamma_Ni_to_Nj_S(cost, vertex_ij, mi, mj, mS, HNLtype = 'majorana', h = -1):

    r1 = np.full_like(cost, mj/mi)
    r2 = np.full_like(cost, mS/mi)

    diff_gamma = mi / 32 / np.pi
    diff_gamma *= const.kallen_sqrt(1, r1**2, r2**2)

    if HNLtype == 'majorana':
        # Majorana -- independent of cost. The mass-insertion term is 2 r1 Re(v^2): it
        # used to read conj(v)^2 r1 - v^2 r1, which cancels for a real coupling (and is
        # imaginary otherwise), under-predicting decays to a MASSIVE daughter.
        diff_gamma *= np.real(np.conjugate(vertex_ij)**2 * r1 + vertex_ij**2 *r1) + np.abs(vertex_ij)**2*(1 + r1**2-r2**2)

    elif HNLtype == 'dirac':
        # Dirac -- helicity dependent. The daughter nu_L of a chirality-flipping vertex is
        # emitted AGAINST the parent spin: (1 - h cost) for a massless daughter.
        kCM = mi*const.kallen_sqrt(1.0, r1**2, r2**2)/2.0
        diff_gamma *= 1/2 * np.abs(vertex_ij)**2 *(-2*cost*h*kCM/mi + (1 + r1**2-r2**2) )
    else:
        logger.error(f"HNL type {HNLtype} not recognized.")
        return 0.0

    return diff_gamma

# gamma(Ni -> Nj V)  Ni(k) -> Nj(k1) S(k2)
def gamma_Ni_to_Nj_S(vertex_ij, mi, mj, mS, HNLtype = 'majorana'):

    r1 = mj/mi
    r2 = mS/mi

    gamma = mi / 16 / np.pi
    gamma *= const.kallen_sqrt(1, r1**2, r2**2)

    if HNLtype == 'majorana':
        # Majorana -- dependence real and imag part of vertex (see diff_gamma_Ni_to_Nj_S)
        gamma *= np.real(np.conjugate(vertex_ij)**2 * r1 + vertex_ij**2 *r1) + np.abs(vertex_ij)**2*(1 + r1**2 - r2**2)

    elif HNLtype == 'dirac':
        # Dirac -- dependence only on abs value of vertex
        gamma *= 1/2 *np.abs(vertex_ij)**2 *(1 + r1**2 - r2**2)

    return gamma


def diff_gamma_Ni_to_Nj_V(cost, vertex_ij, mi, mj, mV, HNLtype = 'majorana', h = -1):
    """diff_gamma_Ni_to_Nj_V

        Differential decay rate

            dGamma/dcos(theta) (Ni(k) -> Nj(k1) V(k2))

    Parameters
    ----------
    cost : float or np.ndarray
        cosine of theta -- the angle between the DAUGHTER NEUTRINO Nj (k1) and the z axis
        (the parent's direction of flight). The vector boson is at -cost. This docstring
        used to say "the vector boson", which the formula never implemented.
    vertex_ij : float
        the coupling vertex at the amplitude level (usually kinetic mixing * dark coupling * U_di U_dj or V_ij, or C_ij)
    mi : float
        mass of parent HNL
    mj : float
        mass of daughter HNL
    mV : float
        mass of the vector boson
    HNLtype : string, optional
        by default 'majorana'
    h : int, optional
        helicity of the parent HNL, by default -1

    Returns
    -------
    float or np.ndarray
        the differential decay rate in GeV
    """
    r1 = np.full_like(cost, mj/mi)
    r2 = np.full_like(cost, mV/mi)

    diff_gamma = mi**3 / mV**2 / 32 / np.pi
    diff_gamma *= const.kallen_sqrt(1, r1**2, r2**2)

    if HNLtype == 'majorana':
        # Majorana -- independent of cost
        diff_gamma = diff_gamma * (6*r1*r2**2*np.real(vertex_ij**2) + np.abs(vertex_ij)**2*(r1**4 + (r2**2-2)*r1**2 - 2*r2**4 + r2**2 + 1))

    elif HNLtype == 'dirac':
        # Dirac -- helicity dependent
        kCM = mi*const.kallen_sqrt(1.0, r1**2, r2**2)/2.0
        diff_gamma *= 2*cost*h*kCM/mi*(r1**2 + 2*r2**2 - 1) + (r1**4 + (r2**2 - 2)*r1**2 - 2*r2**4 + r2**2 + 1)
        diff_gamma *= 1/2 * np.abs(vertex_ij)**2
    else:
        logger.error(f"HNL type {HNLtype} not recognized.")
        return 0.0

    return diff_gamma

# gamma(Ni -> Nj V)  Ni(k) -> Nj(k1) V(k2)
def gamma_Ni_to_Nj_V(vertex_ij, mi, mj, mV, HNLtype = 'majorana'):

    r1 = mj/mi
    r2 = mV/mi

    # NOTE the mi**3/mV**2: the longitudinal (Goldstone) polarisation of a massive
    # vector gives the standard mi^2/mV^2 enhancement. This factor was missing here,
    # while diff_gamma_Ni_to_Nj_V had it -- so the two disagreed by mi^2/mV^2 and this
    # total under-reported the width (and hence over-reported the HNL lifetime) badly
    # for a light mediator. Cross-checked against the textbook massless-daughter result
    # Gamma = |v|^2/(32 pi) mi^3/mV^2 (1-r^2)^2 (1+2r^2).
    gamma = mi**3 / mV**2 / 16 / np.pi
    gamma *= const.kallen_sqrt(1, r1**2, r2**2)

    if HNLtype == 'majorana':
        # Majorana -- dependence real and imag part of vertex
        gamma *= 6*r1*r2**2*np.real(vertex_ij**2) + np.abs(vertex_ij)**2*(r1**4 + (r2**2-2)*r1**2 - 2*r2**4 + r2**2 + 1)

    elif HNLtype == 'dirac':
        # Dirac -- dependence only on abs value of vertex
        gamma *= 1/2 *np.abs(vertex_ij)**2 * (r1**4 + (r2**2 - 2)*r1**2 - 2*r2**4 + r2**2 + 1)

    return gamma


# d(gamma)/d(cos(theta))   Ni(k) -> Nj(k1) gamma(k2)
def diff_gamma_Ni_to_Nj_gamma(cost, vertex_ij, mi, mj, HNLtype = 'majorana', h = -1):
    """dGamma/dcos(theta) for Ni(k) -> Nj(k1) gamma(k2), theta = angle of the DAUGHTER Nj with z.

    vertex_ij is t_ij = mu_tr/2, the coefficient of Nbar_j sigma^{mu nu} P_R N_i F_{mu nu}
    (+ h.c.) -- the same t_ij the upscattering amplitude TMM_SQR uses. With that Lagrangian

        Gamma(Dirac)    = |t|^2 mi^3 (1 - rj^2)^3 / (4 pi)
        Gamma(Majorana) = |t|^2 mi^3 (1 - rj^2)^3 / (2 pi)

    Both used to be a factor of 2 smaller, i.e. the decay was normalised to a coupling
    t/sqrt(2) while the production cross section used t. (The Majorana value, |t|^2 m^3/4pi,
    happened to equal the textbook DIRAC width, which is how it passed an earlier check.)

    For a Dirac HNL the photon carries helicity -1 and the daughter nu_L goes ALONG the
    parent spin: (1 + h cost) in the daughter angle, i.e. (1 - h cos(theta_gamma)).
    """
    rj = np.full_like(cost, mj/mi)
    k1CM = mi/2.0 * const.kallen_sqrt(1, rj**2, 0.0)

    diff_gamma = mi**3 / 8 / np.pi
    diff_gamma *= (1 - rj**2)**2

    if HNLtype == 'majorana':
        # Majorana -- independent of cost: the nu and nubar final states have angular
        # dependences (1 + h cost) and (1 - h cost), which add to 2.
        diff_gamma *=  2 * np.abs(vertex_ij)**2 * (1 - rj**2)

    elif HNLtype == 'dirac':
        # Dirac -- helicity dependent
        diff_gamma *= np.abs(vertex_ij)**2 * (1 - rj**2 + h*cost*k1CM/(mi/2.0))
    else:
        logger.error(f"HNL type {HNLtype} not recognized.")
        return 0.0

    return diff_gamma


# gamma(Ni -> Nj gamma)  Ni(k) -> Nj(k1) gamma(k2)
def gamma_Ni_to_Nj_gamma(vertex_ij, mi, mj, HNLtype = 'majorana'):

    rj = mj/mi

    gamma = mi**3 / 4 / np.pi
    gamma *= (1-rj**2)**3

    if HNLtype == 'majorana':
        # Majorana -- dependence real and imag part of vertex
        gamma *= 2 * np.abs(vertex_ij)**2

    elif HNLtype == 'dirac':
        # Dirac -- dependence only on abs value of vertex
        gamma *= np.abs(vertex_ij)**2

    return gamma
# fmt: on


# ###########################################
# Three-body decays, N_i (k1) -> l^-(k2) l^+(k3) N_j(k4)
#
# The matrix elements are derived in mathematica/DecayRates.nb. The amplitude is a linear combination
# of ten structures, M = sum_A c_A b_A, with the neutral line ubar_4 ... u_1 and the charged line
# ubar_2 ... v_3,
#
#   b1, b2  = [gamma^mu P_L] x [gamma_mu, -gamma_mu gamma5]        b3, b4  = the same with P_R
#   b5, b6  = [P_R] x [1, gamma5]                                 b7, b8  = the same with P_L
#   b9, b10 = i [sigma^{mu nu} q_nu P_R, P_L] x [gamma_mu]
#
# and DarkNews.kernels.decay_kernel returns K_AB = sum over daughter spins of b_A b_B^*. The effective
# couplings c_A of each diagram are built below. A Dirac HNL has the neutral vertices g gamma^mu P_L,
# s P_R, and t sigma P_R. A Majorana HNL has g gamma^mu P_L - g* gamma^mu P_R, s P_R + s* P_L, and
# t sigma P_R - t* sigma P_L. The couplings can be complex.
#
# The Z' propagator is (g_mu_nu - q_mu q_nu / M^2) / (t - M^2). By the Dirac equation the second term
# reduces to the scalar structures b5 to b8, with coefficients proportional to the lepton masses. For
# the Z and the W it is of relative size m_l m_N / M_Z^2 and is dropped.
LONGITUDINAL_ZPRIME = True

_DECAY_SQR_NAMES = {"CC": "CC_SQR", "NC": "NC_SQR", "KinMix": "KinMix_SQR", "Scalar": "Scalar_SQR", "TMM": "TMM_SQR"}
_DECAY_INTER_NAMES = {
    ("CC", "NC"): "CC_NC_inter",
    ("CC", "KinMix"): "CC_KinMix_inter",
    ("CC", "Scalar"): "CC_Scalar_inter",
    ("CC", "TMM"): "CC_TMM_inter",
    ("KinMix", "NC"): "KinMix_NC_inter",
    ("Scalar", "NC"): "Scalar_NC_inter",
    ("KinMix", "Scalar"): "KinMix_Scalar_inter",
    ("TMM", "NC"): "TMM_NC_inter",
    ("TMM", "KinMix"): "TMM_KinMix_inter",
    ("Scalar", "TMM"): "Scalar_TMM_inter",
}


def _decay_effective_couplings(process, state, t, u, v):
    """The ten effective couplings of each diagram for one daughter state, keyed by mediator."""
    majorana = process.HNLtype == "majorana"
    model = process.TheoryModel
    vectors = {}

    def vector_exchange(g, mass, gV, gA, longitudinal=False):
        gL, gR = g, (-np.conj(g) if majorana else 0.0)
        prop = 1.0 / (t - mass**2)
        c = [prop * gL * gV, prop * gL * gA, prop * gR * gV, prop * gR * gA, 0, 0, 0, 0, 0, 0]
        if longitudinal:
            m1, m2, m3, m4 = process.m_parent, process.mm, process.mp, process.m_daughter
            right, left = (gL * m1 - gR * m4), (gR * m1 - gL * m4)  # coefficients of P_R and P_L on the neutral line
            vector, axial = -prop / mass**2 * gV * (m2 - m3), prop / mass**2 * gA * (m2 + m3)
            c[4:8] = [right * vector, right * axial, left * vector, left * axial]
        return c

    # W exchange, Fierz-rearranged to the neutral-current form with gamma_mu P_L on the charged line.
    # Lepton-number conserving: propagator in v = m34^2. Violating (Majorana only): propagator in u = m24^2.
    cc = [0] * 10
    if state["cc_lnc"] != 0:
        prop = gweak**2 / 2 * state["cc_lnc"] / (v - MW**2)
        cc[0], cc[1] = prop / 2, prop / 2
    if majorana and state["cc_lnv"] != 0:
        prop = -(gweak**2) / 2 * state["cc_lnv"] / (u - MW**2)
        cc[2], cc[3] = prop / 2, prop / 2
    vectors["CC"] = cc

    vectors["NC"] = vector_exchange(state["c"], MZBOSON, process.Cv, process.Ca)

    if model.has_vector_coupling:
        vectors["KinMix"] = vector_exchange(state["d"], process.mzprime, process.Dv, process.Da, longitudinal=_needs_longitudinal(process))

    if model.has_scalar_coupling:
        sR, sL = state["s"], (np.conj(state["s"]) if majorana else 0.0)
        prop = -1.0 / (t - process.mhprime**2)
        # lepton vertex dS + i dP gamma5
        vectors["Scalar"] = [0, 0, 0, 0, prop * sR * process.Ds, 1j * prop * sR * process.Dp, prop * sL * process.Ds, 1j * prop * sL * process.Dp, 0, 0]

    if model.has_TMM:
        tR, tL = state["t"], (-np.conj(state["t"]) if majorana else 0.0)
        prop = -2 * eQED / t
        vectors["TMM"] = [0, 0, 0, 0, 0, 0, 0, 0, prop * tR, prop * tL]

    return vectors


def _needs_longitudinal(process):
    """True if the q_mu q_nu / M^2 term of the Z' propagator contributes to this decay."""
    return LONGITUDINAL_ZPRIME and (process.Da != 0 or (process.Dv != 0 and process.mm != process.mp))


def _contract(ca, K, cb):
    """Re sum_AB ca_A K_AB conj(cb_B), skipping the entries that vanish identically."""
    total = 0.0
    for A, a in enumerate(ca):
        if _is_zero(a):
            continue
        for B, b in enumerate(cb):
            if _is_zero(b) or _is_zero(K[A][B]):
                continue
            total = total + np.real(a * K[A][B] * np.conj(b))
    return total


def diff_gamma_Ni_to_Nj_ell_ell(PS, process, diagrams=["total"]):
    """
        diff_gamma_Ni_to_Nj_ell_ell

        d(gamma)/dPS_3 (Ni (k1) --> ell-(k2)  ell+(k3)  Nj(k4))

        the differential decay rate in GeV for HNL decays to dileptons, for a parent of helicity
        process.h_parent. Phase space is parametrized as

            dPS_3 = (dm23^2 dm24^2 dOmega_3 dphi_34)/(32 m1^2 (2pi)^5)

        where m23^2 == t and m24^2 == u, and the azimuth of k3 about z is integrated over.

        If the daughter is a light neutrino, the rate is summed over the three light states
        (process.daughter_states), with the W diagrams in the states that allow them.

    Parameters
    ----------
    PS : list
        [t,u,v,c3,phi34] with mandelstam and angular phase space variables. c3 is the cosine of the
        polar angle of ell+ and phi34 the azimuth of k4 about k3, measured from the plane of z and k3.

    process : DarkNews.processes.FermionDileptonDecay()
        the main decay rate class with all model and scope parameters.

    diagrams : list, optional
        Diagrams to include when calculating the decay rate.
        If ["all"], returns a dictionary with all the rates for non-zero diagrams.
        Choices are:

                CC_SQR, NC_SQR, KinMix_SQR, Scalar_SQR, TMM_SQR,
                CC_NC_inter, CC_KinMix_inter, CC_Scalar_inter, CC_TMM_inter,
                KinMix_NC_inter, Scalar_NC_inter, KinMix_Scalar_inter,
                TMM_NC_inter, TMM_KinMix_inter, Scalar_TMM_inter

        By default diagrams=["total"], which will return the total decay rate summing all non-zero contributions.

    Returns
    -------
    float, np.ndarray, dict
        depending on the diagrams chosen and whether PS is a list of floats or np.ndarrays
        containing the differential decay rate in GeV.

    """
    t, u, v, c3, phi34 = PS

    m1 = process.m_parent
    m2 = process.mm
    m3 = process.mp
    m4 = process.m_daughter
    h = process.h_parent

    # rest frame of the parent, spin four-vector S = (0, 0, 0, 1): S.k = -k_z
    E3CM_decay = (m1**2 + m3**2 - u) / 2.0 / m1
    E4CM_decay = (m1**2 + m4**2 - t) / 2.0 / m1
    k3CM = const.kallen_sqrt(m1**2, u, m3**2) / 2.0 / m1
    k4CM = const.kallen_sqrt(m1**2, t, m4**2) / 2.0 / m1
    c34 = (t + u - m2**2 - m1**2 + 2 * E3CM_decay * E4CM_decay) / (2 * k3CM * k4CM)
    s3s34 = np.sqrt(1.0 - c3 * c3) * np.sqrt(1.0 - c34 * c34)
    c4 = c3 * c34 - s3s34 * np.cos(phi34)
    sk3 = -k3CM * c3
    sk4 = -k4CM * c4
    epsS = -m1 * k3CM * k4CM * s3s34 * np.sin(phi34)

    model = process.TheoryModel
    scalar_structures = model.has_scalar_coupling or (model.has_vector_coupling and _needs_longitudinal(process))
    K = decay_kernel(t, u, m1, m2, m3, m4, h, sk3, sk4, epsS, scalar=scalar_structures, dipole=model.has_TMM)

    everything = ("all" in diagrams) or ("total" in diagrams)
    terms = {"total": 0.0}
    # Decay cases built before version 1.1 (e.g., restored from a pickle) carry a single daughter state.
    daughter_states = getattr(process, "daughter_states", None)
    if daughter_states is None:
        daughter_states = [dict(c=process.Cih, d=process.Dih, s=process.Sih, t=process.Tih, cc_lnc=0.0, cc_lnv=0.0)]

    for state in daughter_states:
        if all(state[key] == 0 for key in ("c", "d", "s", "t", "cc_lnc", "cc_lnv")):
            continue
        vectors = _decay_effective_couplings(process, state, t, u, v)
        families = list(vectors)
        if list(diagrams) == ["total"]:
            # only the sum is needed: add the effective couplings first
            c_sum = [sum(vectors[fam][A] for fam in families) for A in range(10)]
            terms["total"] = terms["total"] + _contract(c_sum, K, c_sum)
            continue
        for i, a in enumerate(families):
            name = _DECAY_SQR_NAMES[a]
            if everything or name in diagrams:
                value = _contract(vectors[a], K, vectors[a])
                terms[name] = terms.get(name, 0.0) + value
                terms["total"] = terms["total"] + value
            for b in families[:i]:
                name = _DECAY_INTER_NAMES.get((a, b)) or _DECAY_INTER_NAMES[(b, a)]
                if everything or name in diagrams:
                    value = 2 * _contract(vectors[a], K, vectors[b])
                    terms[name] = terms.get(name, 0.0) + value
                    terms["total"] = terms["total"] + value

    # phase space is trivially integrated over phi3, but not over c3 and phi34.
    # note that there is no spin average factor for polarized decay.
    prefactor = 1 / (2 * m1) / (32 * m1**2 * (2 * np.pi) ** 4)
    diff_dr_terms = {name: value * prefactor for name, value in terms.items()}

    for missing_diagram in set(diagrams) - set(diff_dr_terms) - {"all", "total"}:
        logger.warning(f"Warning: Diagram not found. Either not implemented or misspelled. Setting amplitude it to zero: {missing_diagram}")
        diff_dr_terms[missing_diagram] = prefactor * 0.0

    if "all" in diagrams:
        return diff_dr_terms
    return diff_dr_terms["total"]



# ###########################################
# Decays to three light neutrinos, N -> nu nu nu
def gamma_N_to_three_neutrinos(couplings, m_parent, HNLtype="majorana"):
    """Width of N -> nu nu nu, summed over the three light neutrinos, in GeV.

    The decay proceeds through vector exchange in the contact limit (m_parent much smaller than the
    mediator masses), with massless daughters. See Section 4 of mathematica/DecayRates.nb.

    Args:
        couplings (list): one (G, M) pair per mediator. M is the mediator mass. G is the 4 x 4
            Hermitian matrix of its couplings G_ab Nbar_a gamma^mu P_L N_b in the basis
            (nu_1, nu_2, nu_3, N), including the light-light block.
        m_parent (float): mass of the decaying HNL.
        HNLtype (str): "dirac" (N -> nu nu nubar, two diagrams) or "majorana" (three diagrams).

    The sum runs over all daughter indices and is divided by the symmetry factor: 2 for the two
    identical neutrinos of the Dirac case, 6 for the three of the Majorana case. For the Standard
    Model Z with mixings U_a, G = (g / 2 c_W) [[1, U], [U, 0]], this gives G_F^2 m^5 sum |U_a|^2 /
    (192 pi^3) for a Dirac HNL and twice that for a Majorana HNL.
    """
    light, N = range(3), 3
    cj = np.conjugate

    def summed(term):
        return sum(term(np.asarray(G)) / M**2 for G, M in couplings)

    total = 0.0
    for a in light:
        for b in light:
            for c in light:
                if HNLtype == "dirac":
                    kappa = summed(lambda G: G[a, N] * G[b, c] + G[b, N] * G[a, c])
                    total += np.abs(kappa) ** 2 / 6 / 2
                elif HNLtype == "majorana":
                    vLL = summed(lambda G: G[a, N] * G[b, c] + G[b, N] * cj(G[c, a]))
                    vLR = summed(lambda G: G[a, N] * cj(G[b, c]) + G[c, N] * G[a, b])
                    vRL = summed(lambda G: cj(G[a, N]) * G[b, c] + cj(G[c, N]) * cj(G[a, b]))
                    vRR = summed(lambda G: cj(G[a, N]) * cj(G[b, c]) + cj(G[b, N]) * G[c, a])
                    sLR = summed(lambda G: 2 * G[b, N] * G[c, a] + 2 * G[c, N] * cj(G[a, b]))
                    total += ((np.abs(vLL) ** 2 + np.abs(vLR) ** 2 + np.abs(vRL) ** 2 + np.abs(vRR) ** 2) / 6 + 2 * np.abs(sLR) ** 2 / 24) / 6
                else:
                    logger.error(f"HNL type {HNLtype} not recognized.")
                    return 0.0
    return total * m_parent**5 / (256 * np.pi**3)


def gamma_Ni_to_nu_nu_nu(TheoryModel, nu_parent):
    """Width of N_i -> nu nu nu in GeV for a DarkNews model, through the Z and the Z'.

    We build the coupling matrices to leading order in the active-heavy mixing. The light-heavy
    entries are c_aj and d_aj. The light-light entries are the Standard Model coupling for the Z,
    and for the Z' the term induced by the mixing with one dark flavor, d_aN d_bN / d_NN, which
    follows from D_ab = g_D U*_Da U_Db.
    """
    from DarkNews import pdg

    i = pdg.get_HNL_index(nu_parent)
    m_parent = getattr(TheoryModel, f"m{i + 1}")

    def matrix(light_heavy, light_light):
        G = np.zeros((4, 4), dtype=complex)
        G[:3, :3] = light_light
        G[:3, 3] = light_heavy
        G[3, :3] = np.conjugate(light_heavy)
        return G

    c_light = getattr(TheoryModel, "_weak_vertex", const.gweak / 2 / const.cw) * getattr(TheoryModel, "_g_weak_correction", 1.0)
    couplings = [(matrix(TheoryModel.c_aj[:3, i], c_light * np.eye(3)), MZBOSON)]

    if TheoryModel.has_vector_coupling:
        d = TheoryModel.d_aj[:3, i]
        d_light = getattr(TheoryModel, "_weak_vertex", 0.0) * getattr(TheoryModel, "_g_dark_correction", 0.0) * np.eye(3)
        if TheoryModel.d_aj[i, i] != 0:
            d_light = d_light + np.outer(d, d) / TheoryModel.d_aj[i, i]
        couplings.append((matrix(d, d_light), TheoryModel.mzprime))

    return gamma_N_to_three_neutrinos(couplings, m_parent, HNLtype=TheoryModel.HNLtype)
