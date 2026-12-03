"""Explicit Dirac spinors: an independent reference for the DarkNews amplitudes.

Everything in DarkNews' scattering and decay code is a closed-form (mostly
machine-generated) expression for a spin-summed matrix element. This module computes the
same quantities the slow, unambiguous way -- 4x4 gamma matrices, explicit spinors and
polarization vectors, amplitudes summed numerically -- and takes NO algebra from DarkNews.
Agreement therefore checks, all at once, the Lagrangian (chirality and normalisation of
each vertex), which particle carries which momentum, the helicity convention, and the
Dirac versus Majorana treatment.

The Lagrangian, for a left-handed light neutrino nu and a heavy neutral lepton N:

    production                                  decay (hermitian conjugate)
    d  Nbar gamma^mu P_L nu  Z'_mu              d  nubar gamma^mu P_L N  Z'_mu
    s  Nbar P_L nu  h'                          s  nubar P_R N  h'
    t  Nbar sigma^{mu nu} P_L nu  F_{mu nu}     t  nubar sigma^{mu nu} P_R N  F_{mu nu}

with t = mu_tr/2 (vertex 2 t sigma^{mu nu} q_nu), charged leptons coupling as
lbar gamma^mu (gV - gA gamma5) l and lbar (gS + gP gamma5) l, and the charged current
(g/sqrt2) lbar gamma^mu P_L N W_mu. For a Majorana N both an operator and its conjugate
reach the same final state, which turns the neutral-lepton vertices into
d (gamma P_L - gamma P_R), s (P_R + P_L) and t (sigma P_R - sigma P_L) for real couplings.

Conventions: Dirac representation, metric (+,-,-,-), sigma^{mu nu} = i/2 [gamma^mu, gamma^nu].
In decays the parent is at rest with its spin along +-z, z being its direction of flight
(so h = +-1 is its helicity). In scattering the HNL helicity is defined in the CM frame.
"""

import numpy as np

I2, Z2 = np.eye(2, dtype=complex), np.zeros((2, 2), dtype=complex)
SIG = [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
G0 = np.block([[I2, Z2], [Z2, -I2]])
GAM = [G0] + [np.block([[Z2, s], [-s, Z2]]) for s in SIG]  # gamma^mu
G5 = np.block([[Z2, I2], [I2, Z2]])
ONE = np.eye(4, dtype=complex)
PL, PR = (ONE - G5) / 2, (ONE + G5) / 2
METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
SIGMA = [[0.5j * (GAM[m] @ GAM[n] - GAM[n] @ GAM[m]) for n in range(4)] for m in range(4)]
CHI = {+1: np.array([1, 0], dtype=complex), -1: np.array([0, 1], dtype=complex)}


def slash(p):
    return GAM[0] * p[0] - sum(GAM[i + 1] * p[i + 1] for i in range(3))


def lower(p):
    return METRIC @ np.asarray(p, dtype=float)


def mdot(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def _sigma_dot(p):
    return sum(SIG[i] * p[i + 1] for i in range(3))


def u(p, m, s):
    """Particle spinor whose rest-frame spin is +-1/2 along z."""
    n = np.sqrt(p[0] + m)
    return np.concatenate([n * CHI[s], _sigma_dot(p) @ CHI[s] / n])


def v(p, m, s):
    """Antiparticle spinor."""
    n = np.sqrt(p[0] + m)
    return np.concatenate([_sigma_dot(p) @ CHI[s] / n, n * CHI[s]])


def u_helicity(p, m, h):
    """Particle spinor of helicity h = +-1 along its own momentum."""
    nhat = np.asarray(p[1:], float) / np.linalg.norm(p[1:])
    w, vec = np.linalg.eigh(sum(SIG[i] * nhat[i] for i in range(3)))
    chi = vec[:, np.argmin(np.abs(w - h))]
    n = np.sqrt(p[0] + m)
    return np.concatenate([n * chi, _sigma_dot(p) @ chi / n])


def bar(w):
    return w.conj() @ G0


def polarizations(q, m):
    """Real polarization four-vectors for momentum q: two transverse, plus longitudinal if m > 0."""
    qv = np.asarray(q[1:], float)
    qm = np.linalg.norm(qv)
    n = qv / qm
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    pols = [np.concatenate([[0.0], e1]), np.concatenate([[0.0], e2])]
    if m > 0:
        pols.append(np.concatenate([[qm], q[0] * n]) / m)
    return pols


def contract(a, b):
    """a^mu b_mu for two lists of upper-index components."""
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def self_check():
    """Completeness relations -- if these hold, the spinor machinery is right."""
    p, m = np.array([np.sqrt(0.3**2 + 0.1**2 + 0.2**2 + 0.7**2), 0.1, -0.2, 0.7]), 0.3
    assert np.allclose(sum(np.outer(u(p, m, s), bar(u(p, m, s))) for s in (1, -1)), slash(p) + m * ONE)
    assert np.allclose(sum(np.outer(v(p, m, s), bar(v(p, m, s))) for s in (1, -1)), slash(p) - m * ONE)
    assert np.allclose(sum(np.outer(u_helicity(p, m, s), bar(u_helicity(p, m, s))) for s in (1, -1)), slash(p) + m * ONE)
    q = np.array([np.sqrt(1.2**2 + 0.5**2), 0.3, 0.4, 0.0])
    assert np.allclose(sum(np.outer(e, e) for e in polarizations(q, 1.2)), -METRIC + np.outer(q, q) / 1.2**2)


# ---------------------------------------------------------------------------------------
# Neutral-lepton decay vertices (4x4 matrices sandwiched as ubar_daughter G u_parent)
# ---------------------------------------------------------------------------------------
def vertex_vector(c, majorana):
    return [c * g @ PL - (np.conj(c) * g @ PR if majorana else 0) for g in GAM]


def vertex_scalar(c, majorana):
    return c * PR + (np.conj(c) * PL if majorana else 0)


def vertex_dipole(c, q, majorana):
    """2 c sigma^{mu nu} q_nu P_R, as a list over the upper index mu."""
    ql = lower(q)
    S = [sum(SIGMA[m][n] * ql[n] for n in range(4)) for m in range(4)]
    return [2 * c * S[m] @ PR - (2 * np.conj(c) * S[m] @ PL if majorana else 0) for m in range(4)]


# ---------------------------------------------------------------------------------------
# Two-body decays  N_i(at rest, spin h along z) -> N_j(k1) + X(k2)
# ---------------------------------------------------------------------------------------
def two_body_rate(channel, coupling, mi, mj, mX, cos_daughter, h, majorana):
    """dGamma/dcos(theta_daughter) in GeV. channel in {"vector", "scalar", "photon"}."""
    p = np.sqrt((mi**2 - (mj + mX) ** 2) * (mi**2 - (mj - mX) ** 2)) / (2 * mi)
    sn = np.sqrt(1 - cos_daughter**2)
    k1 = np.array([np.sqrt(p**2 + mj**2), p * sn, 0.0, p * cos_daughter])
    k2 = np.array([np.sqrt(p**2 + mX**2), -p * sn, 0.0, -p * cos_daughter])
    ui = u(np.array([mi, 0, 0, 0.0]), mi, h)

    if channel == "scalar":
        vertices = [vertex_scalar(coupling, majorana)]
    else:
        current = vertex_vector(coupling, majorana) if channel == "vector" else vertex_dipole(coupling, k2, majorana)
        vertices = []
        for eps in polarizations(k2, mX):
            el = lower(eps)
            vertices.append(sum(el[m] * current[m] for m in range(4)))

    total = 0.0
    for sj in (1, -1):
        ubj = bar(u(k1, mj, sj))
        total += sum(abs(ubj @ G @ ui) ** 2 for G in vertices)
    return p / (16 * np.pi * mi**2) * total


def scalar_to_leptons_width(g, mS, ml):
    """Gamma(S -> l+ l-) for g S lbar l."""
    p = np.sqrt(mS**2 / 4 - ml**2)
    k2, k3 = np.array([mS / 2, 0, 0, p]), np.array([mS / 2, 0, 0, -p])
    total = sum(abs(g * bar(u(k2, ml, a)) @ v(k3, ml, b)) ** 2 for a in (1, -1) for b in (1, -1))
    return p / (8 * np.pi * mS**2) * total


# ---------------------------------------------------------------------------------------
# Three-body decays  N(k1, spin h along z, at rest) -> l-(k2) l+(k3) N'(k4)
# ---------------------------------------------------------------------------------------
def amp_vector_exchange(gN, MV, gV, gA, majorana, longitudinal=True):
    """[ubar4 gN gamma^mu P_L u1] D_munu(q = k2 + k3) [ubar2 gamma^nu (gV - gA g5) v3].

    longitudinal=False drops the q_mu q_nu / MV^2 term of the propagator, which is what
    the DarkNews expressions do. It is exact for a vector lepton coupling (conserved
    current) and an approximation of relative size m_l m_N / MV^2 for an axial one.
    """

    def amp(u1, ub2, v3, ub4, k1, k2, k3, k4):
        q = k2 + k3
        JN = [ub4 @ G @ u1 for G in vertex_vector(gN, majorana)]
        JL = [ub2 @ g @ (gV * ONE - gA * G5) @ v3 for g in GAM]
        out = -contract(JN, JL)
        if longitudinal:
            ql = lower(q)
            out += sum(ql[m] * JN[m] for m in range(4)) * sum(ql[m] * JL[m] for m in range(4)) / MV**2
        return out / (mdot(q, q) - MV**2)

    return amp


def amp_scalar_exchange(gN, MS, gS, gP, majorana):
    def amp(u1, ub2, v3, ub4, k1, k2, k3, k4):
        q = k2 + k3
        return (ub4 @ vertex_scalar(gN, majorana) @ u1) * (ub2 @ (gS * ONE + gP * G5) @ v3) / (mdot(q, q) - MS**2)

    return amp


def amp_dipole(t, e, majorana):
    """Virtual photon: [ubar4 2 t sigma^{mu nu} q_nu P_R u1] (1/q^2) e [ubar2 gamma_mu v3]."""

    def amp(u1, ub2, v3, ub4, k1, k2, k3, k4):
        q = k2 + k3
        JN = [ub4 @ G @ u1 for G in vertex_dipole(t, q, majorana)]
        JL = [ub2 @ g @ v3 for g in GAM]
        return e * contract(JN, JL) / mdot(q, q)

    return amp


def amp_charged_current(g, MW):
    """Lepton-number conserving: [ubar2 gamma^mu P_L u1] [ubar4 gamma_mu P_L v3] g^2/2 / (q^2 - MW^2), q = k3 + k4."""

    def amp(u1, ub2, v3, ub4, k1, k2, k3, k4):
        q = k3 + k4
        J1 = [ub2 @ gm @ PL @ u1 for gm in GAM]
        J2 = [ub4 @ gm @ PL @ v3 for gm in GAM]
        return (g * g / 2) * contract(J1, J2) / (mdot(q, q) - MW**2)

    return amp


def three_body_rate(amps, masses, k2, k3, k4, h):
    """dGamma / (dm23^2 dm24^2 dcos(theta_3) dphi_34), the quantity diff_gamma_Ni_to_Nj_ell_ell returns."""
    m1, m2, m3, m4 = masses
    k1 = np.array([m1, 0, 0, 0.0])
    u1 = u(k1, m1, h)
    total = 0.0
    for s2 in (1, -1):
        for s3 in (1, -1):
            for s4 in (1, -1):
                args = (u1, bar(u(k2, m2, s2)), v(k3, m3, s3), bar(u(k4, m4, s4)), k1, k2, k3, k4)
                total += abs(sum(a(*args) for a in amps)) ** 2
    # 1/(2 m1) x dPS_3, with the trivial azimuth about z integrated
    return total / (2 * m1) * 2 * np.pi / (32 * m1**2 * (2 * np.pi) ** 5)


def three_body_point(masses, rng):
    """A random physical configuration in the parent rest frame: (k2, k3, k4)."""
    m1, m2, m3, m4 = masses

    def iso():
        c, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - c * c)
        return np.array([s * np.cos(ph), s * np.sin(ph), c])

    def boost(p, beta):
        b2 = beta @ beta
        g = 1 / np.sqrt(1 - b2)
        bp = beta @ p[1:]
        return np.concatenate([[g * (p[0] + bp)], p[1:] + ((g - 1) * bp / b2 + g * p[0]) * beta])

    m23 = rng.uniform(m2 + m3, m1 - m4)
    p4 = np.sqrt((m1**2 - (m23 + m4) ** 2) * (m1**2 - (m23 - m4) ** 2)) / (2 * m1)
    d4 = iso()
    k4 = np.concatenate([[np.sqrt(p4**2 + m4**2)], p4 * d4])
    k23 = np.concatenate([[np.sqrt(p4**2 + m23**2)], -p4 * d4])
    qq = np.sqrt((m23**2 - (m2 + m3) ** 2) * (m23**2 - (m2 - m3) ** 2)) / (2 * m23)
    d = iso()
    beta = k23[1:] / k23[0]
    k2 = boost(np.concatenate([[np.sqrt(qq**2 + m2**2)], qq * d]), beta)
    k3 = boost(np.concatenate([[np.sqrt(qq**2 + m3**2)], -qq * d]), beta)
    return k2, k3, k4


def three_body_variables(masses, k2, k3, k4):
    """[t, u, v, c3, phi34] as diff_gamma_Ni_to_Nj_ell_ell takes them, MEASURED from the momenta.

    t = m23^2, u = m24^2, c3 = cosine of l+ with z. The rate depends on phi34 only through
    the polar angle of N', c4 = c3 c34 - s3 s34 cos(phi34), which is inverted here.
    """
    m1, m2, m3, m4 = masses
    t = mdot(k2 + k3, k2 + k3)
    uu = mdot(k2 + k4, k2 + k4)
    p3, p4 = np.linalg.norm(k3[1:]), np.linalg.norm(k4[1:])
    c3, c4 = k3[3] / p3, k4[3] / p4
    c34 = k3[1:] @ k4[1:] / (p3 * p4)
    cphi = np.clip((c3 * c34 - c4) / np.sqrt((1 - c3**2) * (1 - c34**2)), -1, 1)
    return [np.array([x]) for x in (t, uu, m1**2 + m2**2 + m3**2 + m4**2 - t - uu, c3, np.arccos(cphi))]


# ---------------------------------------------------------------------------------------
# Upscattering  nu_L(k1) f(k2) -> N(k3, helicity h in the CM frame) f(k4), point-like f
# ---------------------------------------------------------------------------------------
def upscattering_dsigma_dQ2(portal, coupling, hadron_coupling, mediator_mass, Enu, M, mN, Q2, h):
    """dsigma/dQ2 in GeV^-4 on a point-like spin-1/2 target, averaged over the target spin only.

    portal in {"dipole", "vector", "scalar"}; the production vertices are Nbar (...) P_L nu.
    """
    s = M * M + 2 * M * Enu
    rs = np.sqrt(s)
    E1, E3 = (s - M * M) / (2 * rs), (s + mN**2 - M * M) / (2 * rs)
    p3 = np.sqrt(E3**2 - mN**2)
    c = (-Q2 - mN**2 + 2 * E1 * E3) / (2 * E1 * p3)
    k1, k2 = np.array([E1, 0, 0, E1]), np.array([rs - E1, 0, 0, -E1])
    k3 = np.array([E3, p3 * np.sqrt(1 - c * c), 0, p3 * c])
    k4 = k1 + k2 - k3
    q = k1 - k3
    q2 = mdot(q, q)
    unu = PL @ u(k1, 0.0, -1)
    ubN = bar(u_helicity(k3, mN, h))

    total = 0.0
    for s2 in (1, -1):
        for s4 in (1, -1):
            ub4, u2 = bar(u(k4, M, s4)), u(k2, M, s2)
            if portal == "scalar":
                amp = coupling * (ubN @ unu) * hadron_coupling * (ub4 @ u2) / (q2 - mediator_mass**2)
            else:
                JH = [hadron_coupling * ub4 @ g @ u2 for g in GAM]
                if portal == "vector":
                    JN = [coupling * ubN @ g @ unu for g in GAM]
                    amp = -contract(JN, JH) / (q2 - mediator_mass**2)
                else:
                    ql = lower(q)
                    JN = [ubN @ sum(2 * coupling * SIGMA[m][n] * ql[n] for n in range(4)) @ unu for m in range(4)]
                    amp = contract(JN, JH) / q2
            total += abs(amp) ** 2
    return 0.5 * total / (16 * np.pi * (s - M * M) ** 2)


def v_helicity(p, m, h):
    """Antiparticle spinor of helicity h: the charge conjugate of u_helicity."""
    return 1j * GAM[2] @ u_helicity(p, m, h).conj()


def upscattering_vector_sum(terms, form_factors, Enu, M, mN, Q2, h, antineutrino=False):
    """dsigma/dQ2 in GeV^-4 for a coherent SUM of vector exchanges, with nucleon form factors.

    terms: list of (lepton coupling, mediator mass, hadron coupling, "EM" or "NC"), each an
    amplitude  c [Nbar gamma^mu P_L nu] (-1/(q^2 - m^2)) g [fbar Gamma_mu f]  with
        Gamma_EM = gamma_mu F1_EM + i sigma_{mu nu} q^nu F2_EM / 2M
        Gamma_NC = gamma_mu F1_NC + i sigma_{mu nu} q^nu F2_NC / 2M - gamma_mu gamma5 F3_NC.
    form_factors: dict with F1_EM, F2_EM, F1_NC, F2_NC, F3_NC (constants).
    h is the helicity of the produced N (or Nbar, for an antineutrino) in the CM frame.
    """
    s = M * M + 2 * M * Enu
    rs = np.sqrt(s)
    E1, E3 = (s - M * M) / (2 * rs), (s + mN**2 - M * M) / (2 * rs)
    p3 = np.sqrt(E3**2 - mN**2)
    c = (-Q2 - mN**2 + 2 * E1 * E3) / (2 * E1 * p3)
    k1, k2 = np.array([E1, 0, 0, E1]), np.array([rs - E1, 0, 0, -E1])
    k3 = np.array([E3, p3 * np.sqrt(1 - c * c), 0, p3 * c])
    k4 = k1 + k2 - k3
    q = k1 - k3
    q2 = mdot(q, q)
    ql = lower(q)
    if antineutrino:
        vnu = sum(v(k1, 0.0, a) for a in (1, -1))  # P_R below keeps the physical (right-handed) state
        JN = [(bar(vnu) @ PR) @ g @ v_helicity(k3, mN, h) for g in GAM]
    else:
        JN = [bar(u_helicity(k3, mN, h)) @ g @ (PL @ u(k1, 0.0, -1)) for g in GAM]
    S = [sum(SIGMA[m][n] * ql[n] for n in range(4)) for m in range(4)]
    ff = form_factors
    total = 0.0
    for s2 in (1, -1):
        for s4 in (1, -1):
            ub4, u2 = bar(u(k4, M, s4)), u(k2, M, s2)
            H = {
                "EM": [ub4 @ (ff["F1_EM"] * GAM[m] + 1j * ff["F2_EM"] * S[m] / (2 * M)) @ u2 for m in range(4)],
                "NC": [ub4 @ (ff["F1_NC"] * GAM[m] + 1j * ff["F2_NC"] * S[m] / (2 * M) - ff["F3_NC"] * GAM[m] @ G5) @ u2 for m in range(4)],
            }
            total += abs(sum(-cl * gh * contract(JN, H[kind]) / (q2 - mass**2) for cl, mass, gh, kind in terms)) ** 2
    return 0.5 * total / (16 * np.pi * (s - M * M) ** 2)


self_check()
