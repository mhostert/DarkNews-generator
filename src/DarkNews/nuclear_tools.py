from functools import partial
from itertools import islice

import numpy as np
import numpy.ma as ma

try:
    from importlib.resources import files
except ImportError:
    from importlib_resources import files

import logging

from particle import literals as lp

logger = logging.getLogger("logger." + __name__)

from DarkNews import const
from DarkNews.const_dics import fourier_bessel_dic


# to replace certain lambda functions
def zero_func(x):
    return 0.0


class NuclearTarget:
    def __init__(self, name):
        """
        Main DarkNews class for the nucleus to be used in a neutrino scattering event.

        It contains target properties like number of protons, neutrons, informations on the mass, as well
        as all the Nuclear Data Table information on:
            nuclear_Eb,
            atomic_Eb,
            atomic_mass,
            excess_mass,
            nuclear_mass,
            beta_decay_energy.

        It also provides the nuclear form factors as functions to

        Its daughter class, BoundNucleon(), handles the nucleons inside the nucleus.

        Args:
            name (str): name of the target. Can be either "electron" or the name of the element
            following the Nuclear Data Table format (e.g. C12, Pb208).

        """

        self.name = name

        #####################################
        # free electron
        if name == "electron":
            self.is_hadron = False
            self.is_nucleus = False
            self.is_proton = False
            self.is_neutron = False
            self.is_free_nucleon = False

            self.mass = const.m_e
            self.charge = 1
            self.Z = 0
            self.N = 0
            self.A = 0
            self.pdgid = 11
        #####################################
        # hadronic *nuclear* target
        else:
            # Using the global dictionary of elements defined in nuclear_tools
            # Set all items as attributes of the class
            for k, v in elements_dic[name].items():
                setattr(self, k, v)
            self.mass = self.nuclear_mass
            self.charge = self.Z

            self.is_hadron = True
            self.is_nucleus = self.A > 1
            self.is_proton = self.Z == 1 and self.A == 1
            self.is_neutron = self.N == 1 and self.A == 1

            self.is_nucleon = self.is_neutron or self.is_proton
            self.is_free_nucleon = self.A == 1
            self.is_bound_nucleon = False

            if self.is_nucleus:
                # no hyperons and always ground state
                self.pdgid = int(f"100{self.Z:03d}{self.A:03d}0")
            elif self.is_neutron:
                self.pdgid = lp.neutron.pdgid
            elif self.is_proton:
                self.pdgid = lp.proton.pdgid
            else:
                logger.error(f"Error. Could not find the PDG ID of {self.name}.")
                raise ValueError

            if self.is_neutron and self.is_free_nucleon:
                logger.error(f"Error. Target {self.name} is a free neutron.")
                raise ValueError

            self.tau3 = self.Z * 2 - 1  # isospin +1 proton / -1 neutron

            assign_form_factors(self)

    # hadronic *constituent* target
    def get_constituent_nucleon(self, name):
        return self.BoundNucleon(self, name)

    # partonic target for deep inelastic scattering
    def get_constituent_quarks(self, pdf=None):
        return self.PartonicContent(self, pdf=pdf)

    # atomic electrons, for neutrino-electron upscattering
    def get_constituent_electron(self):
        return self.AtomicElectron(self)

    class AtomicElectron:
        """A free electron at rest, one of the Z atomic electrons of the target. It is point-like."""

        def __init__(self, nucleus):
            self.nucleus = nucleus
            self.name = f"electron_in_{nucleus.name}"
            self.mass = const.m_e
            self.charge = -1
            self.Z = 0
            self.N = 0
            self.A = 0
            self.pdgid = 11

            self.is_hadron = False
            self.is_nucleus = False
            self.is_nucleon = False
            self.is_proton = False
            self.is_neutron = False
            self.is_bound_nucleon = False
            self.is_electron = True

    class PartonicContent:
        """Partonic (DIS) content of the nuclear target.

        For deep inelastic scattering the neutrino resolves the quarks inside the
        nucleons. We keep this object tied to the parent nucleus (it carries the
        same Z, N, A) so the rest of DarkNews still treats the scattering as
        happening "on the nucleus", but flag it as partonic so the DIS integrand
        and the PDF-convolved cross section are used. The scattering mass scale is
        the nucleon mass (partons carry a fraction x of it, handled in the
        kinematics).

        Args:
            nucleus: the parent NuclearTarget.
            pdf (DarkNews.pdf.PDFSet, optional): proton PDF set. Defaults to the
                UnavailablePDF placeholder, which raises if evaluated.
        """

        def __init__(self, nucleus, pdf=None):
            from DarkNews.pdf import UnavailablePDF

            self.nucleus = nucleus
            self.Z = nucleus.Z
            self.N = nucleus.N
            self.A = nucleus.A
            self.charge = nucleus.Z
            # DIS kinematics use the nucleon mass; the parton momentum fraction x
            # is an integration variable applied on top of it.
            self.mass = const.m_avg
            self.name = f"partons_in_{nucleus.name}"

            self.pdf = pdf if pdf is not None else UnavailablePDF()

            self.is_hadron = True
            self.is_nucleus = False
            self.is_nucleon = False
            self.is_proton = False
            self.is_neutron = False
            self.is_bound_nucleon = False
            self.is_partonic = True

            self.pdgid = nucleus.pdgid
            self.tau3 = 0

    class BoundNucleon:
        """for scattering on bound nucleon in the nuclear target

        Inner Class

        Args:
            nucleus: nucleus of which this particle is bound into (always the outer class)
            name: 'proton' or 'neutron'
        """

        def __init__(self, nucleus, name):

            self.nucleus = nucleus
            self.A = int(name == "proton" or name == "neutron")
            self.Z = int(name == "proton")
            self.N = int(name == "neutron")
            self.charge = self.Z
            self.mass = const.m_proton
            self.name = f"{name}_in_{nucleus.name}"

            self.is_hadron = True
            self.is_nucleus = False
            self.is_neutron = self.N == 1 and self.A == 1
            self.is_proton = self.Z == 1 and self.A == 1

            self.is_nucleon = self.is_neutron or self.is_proton
            self.is_false_nucleon = False
            self.is_bound_nucleon = True

            if self.is_neutron:
                self.pdgid = lp.neutron.pdgid
            elif self.is_proton:
                self.pdgid = lp.proton.pdgid
            else:
                logger.error(f"Error. Could not find the PDG ID of {self.name}.")
                raise ValueError

            self.tau3 = self.Z * 2 - 1  # isospin +1 proton / -1 neutron

            assign_form_factors(self)


def assign_form_factors(target):
    """
    Here we define nuclear form factors following:
    http://discovery.phys.virginia.edu/research/groups/ncd/index.html

    When available, we use data from Nuclear Data Tables (74, 87, and 95), stored in "include/aux_data/mass20.txt":
        "The Ame2020 atomic mass evaluation (I)"   by W.J.Huang, M.Wang, F.G.Kondev, G.Audi and S.Naimi
            Chinese Physics C45, 030002, March 2021.
        "The Ame2020 atomic mass evaluation (II)"  by M.Wang, W.J.Huang, F.G.Kondev, G.Audi and S.Naimi
            Chinese Physics C45, 030003, March 2021.

    Element properties are stored in elements_dic.To access individual elements we use the format:

        key = 'name+A', e.g. key = 'Pb208' or 'C12'.

    All units in GeV, except otherwise specified.

    Args:
        target (DarkNews.nuclear_tools.Target): instance of main DarkNews target object.
    """

    # Nucleus
    if target.is_nucleus:
        try:
            a = fourier_bessel_dic[target.name.lower()]  ## stored with lower case formatting
            fcoh = partial(nuclear_F1_fourier_bessel_EM, array_coeff=a)
        except KeyError:
            logger.warning(f"Warning: nuclear density for {target.name} not tabulated in Nuclear Data Table. Using symmetrized Fermi form factor instead.")
            fcoh = partial(nuclear_F1_Fsym_EM, A=target.A)
        except Exception:
            logger.warning(f"Warning: could not compute the nuclear form factor for {target.name}. Taking it to be vanishing.")
            fcoh = zero_func

        # One form factor for every mediator: the charge distribution, normalized to one at Q2 = 0.
        # We neglect nuclear magnetic moments and assume the same distribution for protons and neutrons.
        target.F1_EM = fcoh
        target.FS = fcoh

    # Nucleons
    elif target.is_nucleon:
        target.F1_EM = partial(nucleon_F1_EM, tau3=target.tau3)  # Dirac FF
        target.F2_EM = partial(nucleon_F2_EM, tau3=target.tau3)  # Pauli FF
        target.FS = partial(nucleon_FS, tau3=target.tau3)  # scalar FF

    else:
        logger.error(f"Could not find hadronic target {target.name}.")
        exit(0)


# covering the zero case 0
def sph_bessel_0(x):
    x = np.array(x)
    tolerance = x > 0.0
    j0 = ma.masked_array(data=np.ma.sin(x) / x, mask=~tolerance, fill_value=1.0)
    return j0.filled()


# all units in fm
def fourier_bessel_form_factor_terms(q, R, n):
    x = q * R
    return sph_bessel_0(x) * R**3 / ((n * np.pi) ** 2 - x**2) * (-1) ** n


# all units in fm
def fourier_bessel_integral_terms(R, n):
    return R**3 * (-1) ** n / np.pi**2 / n**2


# Q2 in GeV^2 and other units in fm
def nuclear_F1_fourier_bessel_EM(Q2, array_coeff):
    q = np.sqrt(Q2) * const.fm_to_GeV
    R = array_coeff[-1]
    ai = np.array(array_coeff[:-1])
    nonzero_terms = np.nonzero(ai)[0]
    # compute expansion for non-zero terms
    expansion = np.zeros((np.size(q)))
    for i in nonzero_terms:
        n = i + 1
        expansion += fourier_bessel_form_factor_terms(q, R, n) * ai[i]
    Q_total = np.sum(fourier_bessel_integral_terms(R, nonzero_terms + 1) * ai[nonzero_terms])
    return np.abs(expansion / Q_total)


#####################################
# Nested dic containing all elements
# approximate formula in D. Lunney, J.M. Pearson and C. Thibault, Rev. Mod. Phys.75, 1021 (2003)
def electron_binding_energy(Z):
    return (14.4381 * Z**2.39 + 1.55468e-6 * Z**5.35) * 1e-9  # GeV


elements_dic = {}
hydrogen_Eb = 13.5981e-9  # GeV
atomic_unit = 0.9314941024228  # mass of Carbon12 in GeV / 12

with files("DarkNews.include.aux_data").joinpath("mass20_1.txt").open() as ame:
    # Read lines in file starting at line 36
    for line in islice(ame, 36, None):
        Z = int(line[12:15])

        if Z < 93:  # no support for heavier elements
            name = "{}{}".format(line[20:22].strip(), int(line[16:19]))
            elements_dic[name] = {}

            elements_dic[name]["name"] = name
            elements_dic[name]["Z"] = Z
            elements_dic[name]["N"] = int(line[6:10])
            elements_dic[name]["A"] = int(line[16:20])

            # elements_dic[name]['atomic_Eb'] = float(line[56:61] + '.' + line[62:67])*1e-6*elements_dic[name]['A']
            elements_dic[name]["atomic_Eb"] = electron_binding_energy(Z)

            elements_dic[name]["nuclear_Eb"] = float(line[56:61] + "." + line[62:67]) * 1e-6 * elements_dic[name]["A"]
            # elements_dic[name]['atomic_Eb'] + Z*hydrogen_Eb - elements_dic[name]['electronic_Eb']

            # micro-mu = 1e-6 mu in GeV*u
            elements_dic[name]["atomic_mass"] = (float(line[106:109]) + 1e-6 * float(line[110:116] + "." + line[117:124])) * atomic_unit
            elements_dic[name]["excess_mass"] = float(line[30:35] + "." + line[36:42]) * 1e-6

            # nuclear mass corrected for electron mass and electron binding energy (note that Eb_e << MeV)
            elements_dic[name]["nuclear_mass"] = elements_dic[name]["atomic_mass"] - Z * const.m_e + elements_dic[name]["atomic_Eb"]

            decay = line[82:88] + "." + line[89:94]
            if "*" in decay:
                decay = np.nan
            elements_dic[name]["beta_decay_energy"] = float(decay) * 1e-6


################################################
# NUCLEAR AND NUCLEON FORM FACTORS
MAG_N = -1.913
MAG_P = 2.792


## dipole parametrization
def D(Q2):
    MV = 0.843  # GeV
    return 1.0 / ((1 + Q2 / MV**2) ** 2)


## nucleon
#
# All nucleon form factors are built from the Sachs form factors in the dipole approximation,
#
#     G_E^p = D,    G_M^p = mu_p D,    G_E^n = 0,    G_M^n = mu_n D,
#
# with mu_p = MAG_P and mu_n = MAG_N the total magnetic moments in nuclear magnetons, and
#
#     F1 = (G_E + tau G_M) / (1 + tau),    F2 = (G_M - G_E) / (1 + tau),    tau = Q2 / 4 M^2.
#
# The electromagnetic form factors carry the electric charge and nothing else. The couplings of a
# mediator to the nucleon are applied in DarkNews.amplitudes.target_currents, which combines the
# proton and neutron form factors with the quark couplings of the model (isospin symmetry, no strange
# quarks).
def _sachs(Q2, tau3):
    GE = D(Q2) * (1 + tau3) / 2.0
    GM = D(Q2) * (MAG_P + MAG_N + tau3 * (MAG_P - MAG_N)) / 2.0
    return GE, GM


def nucleon_F1_EM(Q2, tau3):
    """Dirac form factor of the proton (tau3 = +1) or the neutron (tau3 = -1)."""
    tau = Q2 / 4.0 / const.m_proton**2
    GE, GM = _sachs(Q2, tau3)
    return (GE + tau * GM) / (1 + tau)


def nucleon_F2_EM(Q2, tau3):
    """Pauli form factor of the proton (tau3 = +1) or the neutron (tau3 = -1)."""
    tau = Q2 / 4.0 / const.m_proton**2
    GE, GM = _sachs(Q2, tau3)
    return (GM - GE) / (1 + tau)


def nucleon_GA(Q2):
    """Isovector axial form factor, g_A (1 + Q2 / M_A^2)^-2, normalized to g_A = Delta u - Delta d."""
    MA = 1.02  # GeV
    gA = 1.26
    return gA / (1 + Q2 / MA**2) ** 2


def nucleon_GP(Q2):
    """Induced pseudoscalar form factor of the isovector axial current, from pion-pole dominance.

    In the convention of the vertex -GA gamma^mu gamma5 - GP q^mu gamma5 / M, partial conservation of
    the axial current gives GP = 2 M^2 GA / (m_pi^2 + Q2), so that the divergence of the current is
    2 M GA m_pi^2 / (m_pi^2 + Q2). It enters the cross section with the mass of the HNL and controls
    the longitudinal part of the exchange of a light vector with axial couplings.
    """
    return 2 * const.m_proton**2 * nucleon_GA(Q2) / (const.m_charged_pion**2 + Q2)


def nucleon_FS(Q2, tau3):
    """Scalar form factor of the nucleon, normalized to one at Q2 = 0.

    There is no model input here. We keep the choice of DarkNews 1.0, the Dirac form factor of a
    unit charge with the magnetic moment of the nucleon.
    """
    tau = Q2 / 4.0 / const.m_proton**2
    MAG = (MAG_P + MAG_N + tau3 * (MAG_P - MAG_N)) / 2.0
    return D(Q2) * (1 + tau * MAG) / (1 + tau)


# symmetrized fermi nuclear
def f(Q, a, r0):
    return (
        3.0
        * np.pi
        * a
        / (r0**2 + np.pi**2 * a**2)
        * (np.pi * a * (1.0 / np.tanh(np.pi * a * Q)) * np.sin(Q * r0) - r0 * np.cos(Q * r0))
        / (Q * r0 * np.sinh(np.pi * Q * a))
    )


def nuclear_F1_Fsym_EM(Q2, A):
    Q = np.sqrt(Q2)
    a = 0.523 * const.fm_to_GeV  # GeV^-1
    r0 = 1.03 * (A ** (1.0 / 3.0)) * const.fm_to_GeV  # GeV^-1
    # tolerance = Q < 5
    # clean_FF = ma.masked_array(
    #     data=3.0 * np.pi * a / (r0 ** 2 + np.pi ** 2 * a ** 2) *
    #         (np.pi * a * (1.0 / np.tanh(np.pi * a * Q)) * np.sin(Q * r0) - r0 * np.cos(Q * r0)) /
    #         (Q * r0 * np.sinh(np.pi * Q * a)),
    #     mask=~tolerance,
    #     fill_value=0.0,
    # )
    # return clean_FF.filled()
    return np.piecewise(Q, [Q < 5, Q >= 5], [partial(f, a=a, r0=r0), zero_func])


def j1(z):
    z = np.array(z)
    tolerance = z > 0.0
    clean_j1 = ma.masked_array(data=np.sin(z) / z / z - np.cos(z) / z, mask=~tolerance, fill_value=0.0)
    return clean_j1.filled()


def nuclear_F1_FHelmz_NC(Q2, A):
    Q = np.sqrt(Q2)
    a = 0.523 * const.fm_to_GeV  # noqa: F841  (Fermi diffuseness; unused by the Helm FF, kept for reference)
    s = 0.9 * const.fm_to_GeV  # fm to GeV^-1
    R = 3.9 * const.fm_to_GeV * (A / 40.0) ** (1.0 / 3.0)  # fm to GeV^-1
    return (3 * np.abs(j1(Q * R) / Q / R)) * np.exp(-Q * Q * s * s / 2)
