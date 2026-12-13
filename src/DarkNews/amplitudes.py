"""Upscattering cross sections, nu f -> N f.

The matrix elements are derived in mathematica/Upscattering.nb. The amplitude of any model is a
linear combination of eight basis amplitudes,

    M = sum_A c_A m_A ,        A in (V.F1, V.F2, V.GA, V.GP, S.S, S.P, T.F1, T.F2),

where V, S, and T are the vector, scalar, and dipole currents of the neutral leptons, contracted with
the Dirac, Pauli, axial, and pseudoscalar structures of the target. The basis amplitudes m_A are
known in closed form for each helicity configuration (DarkNews.kernels). The effective couplings c_A
collect the couplings, form factors, and propagators of each mediator.

Conventions, as in the notebook:

  * Lagrangian: Z_mu (c Nbar gamma^mu P_L nu + fbar gamma^mu (cV - cA gamma5) f), the same with
    (d, dV, dA) for the Z', h' (s Nbar P_L nu + fbar (dS + i dP gamma5) f), and
    t Nbar sigma^{mu nu} P_L nu F_{mu nu} with t = mu_tr / 2.
  * A vector exchange is + c gV J.J / (t - M^2), a scalar exchange is - s gS / (t - M^2), and the
    dipole amplitude carries a factor of i relative to them. These signs set the interference terms.
  * The Z' propagator is (g_mu_nu - q_mu q_nu / M^2) / (t - M^2). The second term matters for a
    light Z' with axial couplings, which arise from Z-Z' mass mixing. By the Dirac equation it is a
    scalar-like amplitude, proportional to m_N and to the divergence of the axial current of the
    target. For the Z and the W the term is of relative size m_N M / M_Z^2 and is dropped.
  * Couplings can be complex. The matrices c_aj, d_aj, s_aj, and t_aj of the model multiply the
    operators nubar_a (...) N_j. Upscattering proceeds through their Hermitian conjugates, so that
    Cij, Vij, Sij, and Tij of the process are the complex conjugates of the matrix entries.
  * h_upscattered = -1 (+1) is the helicity-conserving (flipping) case. For a neutrino it is the
    helicity of the N in the CM frame. For an antineutrino it is minus the helicity of the Nbar.
"""

import logging

import numpy as np

from DarkNews import const, nuclear_tools, phase_space
from DarkNews.const import MW, MZBOSON, eQED, gweak
from DarkNews.kernels import upscattering_helicity_amplitudes

logger = logging.getLogger("logger." + __name__)

# target helicities (incoming, outgoing)
_CONFIGS = [(l2, l4) for l2 in (-1, 1) for l4 in (-1, 1)]

# The diagrams, by mediator: Z ("NC"), Z' ("KinMix"), h' ("Scalar"), photon through the dipole
# ("TMM"), and W ("CC", electron targets only). The Z' diagram contains all couplings of the Z' to
# the target, from kinetic and from mass mixing.
_SQR_NAMES = {"NC": "NC_SQR", "KinMix": "KinMix_SQR", "Scalar": "Scalar_SQR", "TMM": "TMM_SQR", "CC": "CC_SQR"}
_INTER_NAMES = {
    ("KinMix", "NC"): "KinMix_NC_inter",
    ("Scalar", "NC"): "Scalar_NC_inter",
    ("Scalar", "KinMix"): "Scalar_KinMix_inter",
    ("TMM", "NC"): "TMM_NC_inter",
    ("TMM", "KinMix"): "TMM_KinMix_inter",
    ("Scalar", "TMM"): "Scalar_TMM_inter",
    ("CC", "NC"): "CC_NC_inter",
    ("CC", "KinMix"): "CC_KinMix_inter",
    ("CC", "Scalar"): "CC_Scalar_inter",
    ("CC", "TMM"): "CC_TMM_inter",
}

_GeV2_to_cm2 = const.invGeV2_to_attobarn * const.attobarn_to_cm2

# Keep the q_mu q_nu / M^2 term of the Z' propagator. Set to False to reproduce versions before 1.1.
LONGITUDINAL_ZPRIME = True


def _coupling(model, name):
    """A coupling of the model, zero if the model does not define it."""
    value = getattr(model, name, 0.0)
    return 0.0 if value is None else value


def _is_zero(x):
    """True for a coupling or kernel entry that vanishes identically (a plain number equal to zero, not an array)."""
    return isinstance(x, (int, float, complex)) and x == 0


# ---------------------------------------------------------------------------------------
# Kinematics and basis amplitudes
# ---------------------------------------------------------------------------------------
def _basis_amplitudes(s, t, M, mN, h):
    """The eight basis amplitudes for the four target-helicity configurations, at HNL helicity h.

    The arguments of the kernel are w_i^+- = sqrt(E_i +- |k_i|) in the CM frame and the half-angle
    of the HNL. We compute each small quantity from a product, never from a difference of large
    numbers: w^- = m / w^+ and Q2min from phase_space.upscattering_Q2min_of_s, the same function
    that sets the limits of integration. The cross section of the suppressed
    helicity is then accurate at any energy.
    """
    rs = np.sqrt(s)
    rl = phase_space.kallen_sqrt_2to2(s, mN, M)
    E1 = (s - M**2) / (2 * rs)
    p3 = rl / (2 * rs)

    a2p = np.sqrt(rs)
    a3p = np.sqrt((s + mN**2 - M**2 + rl) / (2 * rs))
    a4p = np.sqrt((s + M**2 - mN**2 + rl) / (2 * rs))
    a2m, a3m, a4m = M / a2p, mN / a3p, M / a4p
    w1 = np.sqrt(2 * E1)

    Q2min = phase_space.upscattering_Q2min_of_s(s, mN, M)
    sh2 = np.clip((-t - Q2min) / (4 * E1 * p3), 0.0, 1.0)
    sh, ch = np.sqrt(sh2), np.sqrt(1.0 - sh2)

    amps = upscattering_helicity_amplitudes(a2p, a2m, a3p, a3m, a4p, a4m, w1, ch, sh, h=h)
    return [amps[(l2, l4, h)] for l2, l4 in _CONFIGS]


# ---------------------------------------------------------------------------------------
# Currents of the target
# ---------------------------------------------------------------------------------------
class PointLikeTarget:
    """A point-like spin-1/2 target: a quark in deep-inelastic scattering, or an electron.

    cV, cA are its couplings to the Z, dV, dA to the Z', dS, dP to the h', and charge its electric
    charge in units of e. w_mixing, if not None, switches on W exchange with that mixing element.
    """

    is_nucleus = False
    is_nucleon = False

    def __init__(self, mass, cV=0.0, cA=0.0, dV=0.0, dA=0.0, dS=0.0, dP=0.0, charge=0.0, w_mixing=None):
        self.mass = mass
        self.Z = 0
        self.cV, self.cA, self.dV, self.dA, self.dS, self.dP = cV, cA, dV, dA, dS, dP
        self.charge = charge
        self.w_mixing = w_mixing

    def currents(self, Q2):
        out = {
            "Z": (self.cV, 0.0, self.cA, 0.0),
            "Zprime": (self.dV, 0.0, self.dA, 0.0),
            "scalar": (self.dS, self.dP),
            "photon": (self.charge, 0.0),
        }
        if self.w_mixing is not None:
            out["W"] = self.w_mixing
        return out


def target_currents(process, Q2):
    """Form factors of the target for each mediator, with the couplings of the model included.

    Returns a dictionary with
        "Z", "Zprime": (F1, F2, GA, GP) of  ubar [F1 gamma^mu + i F2 sigma^{mu nu} q_nu / 2M - GA gamma^mu gamma5 - GP q^mu gamma5 / M] u,
        "scalar":      (FS, FP)         of  ubar [FS + i FP gamma5] u,
        "photon":      (F1, F2) in units of e,
        "W":           the mixing U_eN, for electron targets and electron neutrinos only.

    Nucleus (coherent). The vector charge is Z gV_p + N gV_n and the form factor is the nuclear one,
    for every mediator. We neglect the axial, Pauli, and pseudoscalar terms.

    Nucleon. Isospin symmetry gives F_i = gV_N F_i^p + gV_N' F_i^n for i = 1, 2, where gV_N is the
    vector charge of the nucleon, gV_N' that of its isospin partner, and F_i^{p,n} are the
    electromagnetic form factors of the proton and neutron: a u quark in the neutron is distributed
    as a d quark in the proton. A dark photon (gV_n = 0) therefore sees the neutron through F_i^n,
    i.e., through its magnetic moment. The axial term is isovector, GA = tau3 (gA_u -
    gA_d) / 2 times nuclear_tools.nucleon_GA, with the induced pseudoscalar term GP from pion-pole
    dominance (nuclear_tools.nucleon_GP). We neglect strange quarks and the isoscalar axial
    charge. For the Standard Model Z this gives F1(0) = (g / 2 c_W) (1/2 - 2 s_W^2) on the proton and
    -(g / 2 c_W) / 2 on the neutron: the weak charges are in the couplings, not in the form factors.

    A target can also provide its own currents(Q2) method (PointLikeTarget, tests).
    """
    target = process.target
    if hasattr(target, "currents"):
        return target.currents(Q2)

    model = process.TheoryModel
    cp, cn = _coupling(model, "cprotonV"), _coupling(model, "cneutronV")
    dp, dn = _coupling(model, "dprotonV"), _coupling(model, "dneutronV")
    sp, sn = _coupling(model, "dprotonS"), _coupling(model, "dneutronS")

    if target.is_nucleus:
        F = target.F1_EM(Q2)
        Z, N = target.Z, target.N
        return {
            "Z": ((Z * cp + N * cn) * F, 0.0, 0.0, 0.0),
            "Zprime": ((Z * dp + N * dn) * F, 0.0, 0.0, 0.0),
            "scalar": ((Z * sp + N * sn) * F, 0.0),
            "photon": (Z * F, 0.0),
        }

    if target.is_nucleon:
        tau3 = target.tau3
        F1p, F2p = nuclear_tools.nucleon_F1_EM(Q2, +1), nuclear_tools.nucleon_F2_EM(Q2, +1)
        F1n, F2n = nuclear_tools.nucleon_F1_EM(Q2, -1), nuclear_tools.nucleon_F2_EM(Q2, -1)
        GA = tau3 * nuclear_tools.nucleon_GA(Q2) / 2.0
        GP = tau3 * nuclear_tools.nucleon_GP(Q2) / 2.0
        (c_own, c_other), (d_own, d_other) = ((cp, cn), (dp, dn)) if tau3 > 0 else ((cn, cp), (dn, dp))
        cA = _coupling(model, "cuA") - _coupling(model, "cdA")
        dA = _coupling(model, "duA") - _coupling(model, "ddA")
        return {
            "Z": (c_own * F1p + c_other * F1n, c_own * F2p + c_other * F2n, cA * GA, cA * GP),
            "Zprime": (d_own * F1p + d_other * F1n, d_own * F2p + d_other * F2n, dA * GA, dA * GP),
            "scalar": ((sp if tau3 > 0 else sn) * target.FS(Q2), 0.0),
            "photon": (F1p, F2p) if tau3 > 0 else (F1n, F2n),
        }

    if getattr(target, "is_electron", False):
        out = {
            "Z": (_coupling(model, "ceV"), 0.0, _coupling(model, "ceA"), 0.0),
            "Zprime": (_coupling(model, "deV"), 0.0, _coupling(model, "deA"), 0.0),
            "scalar": (_coupling(model, "deS"), _coupling(model, "deP")),
            "photon": (-1.0, 0.0),
        }
        w_mixing = getattr(process, "w_mixing", None)
        if w_mixing is not None:
            out["W"] = w_mixing
        return out

    raise ValueError(f"Upscattering on target {getattr(target, 'name', target)} is not implemented.")


# ---------------------------------------------------------------------------------------
# Effective couplings and squared matrix elements
# ---------------------------------------------------------------------------------------
def _effective_couplings(process, currents, t, u, M):
    """The vector of eight effective couplings of each diagram, keyed by mediator.

    For antineutrinos the process runs through the conjugate operators: the couplings of the neutral
    leptons are complex conjugated, and the vector and dipole couplings change sign relative to the
    axial and scalar ones (the CP conjugate of the neutrino process on the charge-conjugate
    target, Section 6 of mathematica/Upscattering.nb). We apply the sign to GA, GP, and FS. The
    helicity label is unchanged, see the module docstring.
    """
    model = process.TheoryModel
    sign = process.projectile_axial_sign
    lepton = np.conj if sign < 0 else (lambda coupling: coupling)
    mN = process.m_ups
    vectors = {}

    F1, F2, GA, GP = currents["Z"]
    prop = lepton(process.Cij) / (t - MZBOSON**2)
    vectors["NC"] = [prop * F1, prop * F2, prop * sign * GA, prop * sign * GP, 0, 0, 0, 0]

    if model.has_vector_coupling:
        F1, F2, GA, GP = currents["Zprime"]
        prop = lepton(process.Vij) / (t - process.mzprime**2)
        # q_mu q_nu / M^2 term: L.q = -m_N L_S and q.H = -(2 M GA + t GP / M) ubar gamma5 u
        longitudinal = 0
        if LONGITUDINAL_ZPRIME and not (_is_zero(GA) and _is_zero(GP)):
            longitudinal = -prop * sign * mN * (2 * M * GA + t * GP / M) / process.mzprime**2
        vectors["KinMix"] = [prop * F1, prop * F2, prop * sign * GA, prop * sign * GP, 0, longitudinal, 0, 0]

    if model.has_scalar_coupling:
        FS, FP = currents["scalar"]
        # the scalar structure changes sign for antineutrinos, the pseudoscalar one does not
        prop = -lepton(process.Sij) / (t - process.mhprime**2)
        vectors["Scalar"] = [0, 0, 0, 0, prop * sign * FS, 0 if _is_zero(FP) else 1j * prop * FP, 0, 0]

    if model.has_TMM:
        F1, F2 = currents["photon"]
        prop = 2 * lepton(process.Tij) * eQED / t
        vectors["TMM"] = [0, 0, 0, 0, 0, 0, prop * F1, prop * F2]

    if "W" in currents:
        # u-channel W exchange, Fierz-rearranged to the neutral-current form: gamma_mu P_L on the target
        prop = gweak**2 / 2 * currents["W"] / (u - MW**2)
        vectors["CC"] = [prop / 2, 0, prop / 2, 0, 0, 0, 0, 0]

    return vectors


def _msq_terms(basis, vectors, diagrams):
    """Squared and interference terms of sum |M|^2 over the target helicities, by diagram name.

    A diagram is evaluated if it is listed in `diagrams`, or if "all" or "total" is. The entry
    "total" is the sum of the evaluated terms.
    """
    everything = ("all" in diagrams) or ("total" in diagrams)
    families = list(vectors)

    # helicity amplitudes of each mediator: A = sum_A c_A m_A
    amplitude = {fam: [sum(c * m for c, m in zip(vectors[fam], config) if not _is_zero(c)) for config in basis] for fam in families}

    terms = {"total": 0.0}
    if list(diagrams) == ["total"]:
        # only the sum is needed: add the amplitudes first
        terms["total"] = sum(np.abs(sum(amplitude[fam][i] for fam in families)) ** 2 for i in range(len(basis)))
        return terms

    for i, a in enumerate(families):
        name = _SQR_NAMES[a]
        if everything or name in diagrams:
            terms[name] = sum(np.abs(x) ** 2 for x in amplitude[a])
            terms["total"] = terms["total"] + terms[name]
        for b in families[:i]:
            name = _INTER_NAMES.get((a, b)) or _INTER_NAMES[(b, a)]
            if everything or name in diagrams:
                terms[name] = 2 * sum(np.real(x * np.conj(y)) for x, y in zip(amplitude[a], amplitude[b]))
                terms["total"] = terms["total"] + terms[name]
    return terms


def upscattering_dxsec_dQ2(x_phase_space, process, diagrams=["total"]):
    """
    Differential cross section dsigma/dQ2 for upscattering on one target particle, in cm^2 / GeV^2.

    Args:
        x_phase_space (list): [s, t, u] Mandelstam variables (arrays).
        process (DarkNews.processes.UpscatteringProcess): the upscattering process.
        diagrams (list, optional): the diagrams to include,

                NC_SQR, KinMix_SQR, Scalar_SQR, TMM_SQR,
                KinMix_NC_inter, Scalar_NC_inter, Scalar_KinMix_inter,
                TMM_NC_inter, TMM_KinMix_inter, Scalar_TMM_inter,
                CC_SQR, CC_NC_inter, CC_KinMix_inter, CC_Scalar_inter, CC_TMM_inter (electron targets),

            or "total" for their sum, or "all" for a dictionary with every term. A diagram is
            available only if the model has the corresponding couplings.

    Returns:
        numpy.ndarray or dict: dsigma/dQ2 at each phase-space point, or a dictionary of such
        arrays for each diagram if "all" is requested. The cross section is averaged over the two
        spin states of the target and is for a fixed helicity of the HNL, process.h_upscattered.
    """
    s, t, u = x_phase_space
    M = process.target.mass
    mN = process.m_ups

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        basis = _basis_amplitudes(s, t, M, mN, process.h_upscattered)
        vectors = _effective_couplings(process, target_currents(process, -t), t, u, M)
        terms = _msq_terms(basis, vectors, diagrams)

        # dsigma/dQ2 = (1/2) sum |M|^2 / (16 pi (s - M^2)^2), with 1/2 the spin average of the target
        prefactor = _GeV2_to_cm2 / (32 * np.pi * (s - M**2) ** 2)
        diff_xsec_terms = {name: value * prefactor for name, value in terms.items()}

    for missing_diagram in set(diagrams) - set(diff_xsec_terms) - {"all", "total"}:
        logger.warning(f"Warning: Diagram not found. Either not implemented or misspelled. Setting amplitude it to zero: {missing_diagram}")
        diff_xsec_terms[missing_diagram] = prefactor * 0.0

    if "all" in diagrams:
        return diff_xsec_terms
    return diff_xsec_terms["total"]


# ---------------------------------------------------------------------------------------
# Deep-inelastic scattering
# ---------------------------------------------------------------------------------------
_QUARK_CHARGE = {1: -1.0 / 3, 2: +2.0 / 3, 3: -1.0 / 3, 4: +2.0 / 3, 5: -1.0 / 3}  # d, u, s, c, b


def quark_target(pid, model, mass):
    """The point-like target for a quark (pid > 0) or antiquark (pid < 0) of the given mass.

    Up-type quarks take the couplings (cuV, cuA, duV, duA, duS, duP) of the model and down-type quarks
    the corresponding d couplings. For an antiquark, charge conjugation reverses the vector couplings
    and the electric charge and leaves the axial, scalar, and pseudoscalar couplings unchanged.
    """
    q = "u" if abs(pid) in (2, 4) else "d"
    cV, cA = _coupling(model, f"c{q}V"), _coupling(model, f"c{q}A")
    dV, dA = _coupling(model, f"d{q}V"), _coupling(model, f"d{q}A")
    dS, dP = _coupling(model, f"d{q}S"), _coupling(model, f"d{q}P")
    charge = _QUARK_CHARGE[abs(pid)]
    if pid < 0:
        cV, dV, charge = -cV, -dV, -charge
    return PointLikeTarget(mass, cV=cV, cA=cA, dV=dV, dA=dA, dS=dS, dP=dP, charge=charge)


def dis_diff_xsec_dxdy_terms(Enu, x, y, process, diagrams=["total"]):
    """Deep-inelastic d^2sigma/dx dy on a nucleus, in cm^2, by diagram.

    The neutrino scatters on a quark that carries the fraction x of the nucleon momentum. We take
    the struck quark to have mass x M, so that shat = x^2 M^2 + 2 M Enu x and t = -Q2 = -2 M Enu x y,
    and evaluate the same matrix elements as in the elastic regimes on a point-like target,

        d^2sigma/dx dy = 2 M Enu x  sum_q [Z f_q^p(x, Q2) + N f_q^n(x, Q2)]  dsigma_q/dQ2 ,

    with the sum over quarks and antiquarks (d, u, s, c, b) and the neutron distributions from
    isospin. All mediators and their interference terms are included, with the full propagators.

    Args:
        Enu, x, y (array): neutrino energy [GeV], Bjorken x, inelasticity y.
        process (DarkNews.processes.UpscatteringProcess): DIS-regime process. Its target carries Z,
            N, and a .pdf, and process.h_upscattered selects the helicity.
        diagrams (list): as in upscattering_dxsec_dQ2.

    Returns:
        dict: d^2sigma/dx dy for each evaluated diagram and their sum under "total", per nucleus.
    """
    from DarkNews.pdf import DIS_FLAVORS, _neutron_from_proton

    target = process.target
    M = target.mass
    mN = process.m_ups
    model = process.TheoryModel

    Mx = M * x
    shat = 2 * M * Enu * x + Mx**2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    uhat = 2 * Mx**2 + mN**2 - shat - t

    out = {}
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        basis = _basis_amplitudes(shat, t, Mx, mN, process.h_upscattered)
        prefactor = 2 * M * Enu * x * _GeV2_to_cm2 / (32 * np.pi * (shat - Mx**2) ** 2)
        for q in DIS_FLAVORS:
            for pid in (q, -q):
                quark = quark_target(pid, model, Mx)
                weight = target.Z * target.pdf.fxQ2(pid, x, Q2) + target.N * target.pdf.fxQ2(_neutron_from_proton(pid), x, Q2)
                terms = _msq_terms(basis, _effective_couplings(process, quark.currents(Q2), t, uhat, Mx), diagrams)
                for name, value in terms.items():
                    out[name] = out.get(name, 0.0) + weight * prefactor * value
    return out


def dis_diff_xsec_dxdy(Enu, x, y, process):
    """Dipole-portal deep-inelastic d^2sigma/dx dy in cm^2, summed over the HNL helicity.

    This is the closed form of Huang, Jana, Lindner, and Rodejohann, arXiv:2204.10347, Eqs. (A16) and
    (A17). We keep it as an independent reference: the two helicities of the TMM_SQR term of
    dis_diff_xsec_dxdy_terms add up to it (tests/test_dis.py). The generator does not use it, since it builds one case per
    helicity.

        d^2sigma/dx dy = 2 M Enu x * dsigma_parton/dt * sum_i e_i^2 q_i(x, Q2)

        dsigma_parton/dt = (2 alpha mu^2) / (t^2 (x^2 M^2 - shat)^2)
            * [ -2 x^2 M^2 mHNL^4
                - t^2 (2 shat - 2 x^2 M^2 - mHNL^2)
                - t   (2 shat^2 - 4 x^2 M^2 shat - 2 mHNL^2 shat + 2 x^4 M^4 + mHNL^4) ]

    Here mu = process.Tij = mu_tr / 2. The result is per nucleus.
    """
    from DarkNews.pdf import em_structure_function

    target = process.target
    M = target.mass
    mHNL = process.m_ups
    mu = process.Tij
    alpha = const.alphaQED

    shat = 2 * M * Enu * x + (M * x) ** 2
    Q2 = 2 * M * Enu * x * y
    t = -Q2
    Mx2 = (M * x) ** 2

    num = -2 * Mx2 * mHNL**4 - t**2 * (2 * shat - 2 * Mx2 - mHNL**2) - t * (2 * shat**2 - 4 * Mx2 * shat - 2 * mHNL**2 * shat + 2 * Mx2**2 + mHNL**4)
    den = t**2 * (Mx2 - shat) ** 2
    dsigma_dt_parton = 2 * alpha * mu**2 / den * num

    structure = em_structure_function(target.pdf, x, Q2, target.Z, target.N)
    return 2 * M * Enu * x * dsigma_dt_parton * structure * const.invGeV2_to_cm2
