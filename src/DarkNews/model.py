import logging
import math

import numpy as np
from particle import literals as lp

from DarkNews import const, pdg

logger = logging.getLogger("logger." + __name__)
prettyprinter = logging.getLogger("prettyprinter." + __name__)


class HNLModel:
    def __init__(self, model_file=None, **user_input):
        """HNL model class for models with HNLs + additional new physics

        Args:
            model_file (string, optional): The filename of the model file to load model parameters. Defaults to None.

        """
        self.model_file = model_file
        self.user_input = user_input
        self.name = "my_model"

        # DEFAULTS
        self.m4 = 0.150
        self.m5 = None
        self.m6 = None
        self.HNLtype = "dirac"

        self.mzprime = 1.25
        self.mhprime = None

        self.mu_tr_e4 = 0.0
        self.mu_tr_e5 = 0.0
        self.mu_tr_e6 = 0.0
        self.mu_tr_mu4 = 0.0
        self.mu_tr_mu5 = 0.0
        self.mu_tr_mu6 = 0.0
        self.mu_tr_tau4 = 0.0
        self.mu_tr_tau5 = 0.0
        self.mu_tr_tau6 = 0.0
        self.mu_tr_44 = 0.0
        self.mu_tr_45 = 0.0
        self.mu_tr_46 = 0.0
        self.mu_tr_55 = 0.0
        self.mu_tr_56 = 0.0
        self.mu_tr_66 = 0.0

        self.s_e4 = 0.0
        self.s_e5 = 0.0
        self.s_e6 = 0.0
        self.s_mu4 = 0.0
        self.s_mu5 = 0.0
        self.s_mu6 = 0.0
        self.s_tau4 = 0.0
        self.s_tau5 = 0.0
        self.s_tau6 = 0.0
        self.s_44 = 0.0
        self.s_45 = 0.0
        self.s_46 = 0.0
        self.s_55 = 0.0
        self.s_56 = 0.0
        self.s_66 = 0.0

        # Initilize nucleon couplings. These will be filled with the quark combination, which is what is actually set by the user
        self.cprotonV = None
        self.cprotonA = None
        self.cneutronV = None
        self.cneutronA = None
        self.dprotonV = None
        self.dprotonA = None
        self.dneutronV = None
        self.dneutronA = None
        self.dprotonS = None
        self.dneutronS = None
        self.dprotonP = None
        self.dneutronP = None

        # Now assign parameters based on user input
        self.__dict__.update(user_input)

    # For model comparison: models are equivalent if user_input and model_file are the same.
    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return NotImplemented
        return (self.user_input == other.user_input) and (self.model_file == other.model_file)

    def _initialize_spectrum(self):
        # Initialize spectrum
        self.nu_spectrum = [lp.nu_e, lp.nu_mu, lp.nu_tau]
        self._spectrum = ""
        self.hnl_masses = np.empty(0)

        if self.m4 is not None:
            self.hnl_masses = np.append(self.m4, self.hnl_masses)
            self.neutrino4 = pdg.neutrino4
            self.neutrino4.mass = self.m4
        if self.m5 is not None:
            self.hnl_masses = np.append(self.m5, self.hnl_masses)
            self.neutrino5 = pdg.neutrino5
            self.neutrino5.mass = self.m5
        if self.m6 is not None:
            self.hnl_masses = np.append(self.m6, self.hnl_masses)
            self.neutrino6 = pdg.neutrino6
            self.neutrino6.mass = self.m6

        # define new HNL particles and pass the masses in MeV units (default units for Particle...)
        for i in range(len(self.hnl_masses)):
            # PDGID  =  59(particle spin code: 0-scalar 1-fermion 2-vector)(generation number)
            # GeV units in particle module!
            hnl = pdg.new_particle(
                name=f"N{4 + i}",
                pdgid=5914 + i,
                latex_name=f"N_{{{4 + i}}}",
                mass=self.hnl_masses[i],
            )
            setattr(self, f"neutrino{4 + i}", hnl)
            self.nu_spectrum.append(getattr(self, f"neutrino{4 + i}"))

        self.HNL_spectrum = self.nu_spectrum[3:]
        self.n_nus = len(self.nu_spectrum)
        self.n_HNLs = len(self.HNL_spectrum)
        self._spectrum += f"\n\t{self.n_HNLs} {self.HNLtype} heavy neutrino(s)."

    def _update_spectrum(self):
        self.has_Zboson_coupling = np.any(self.c_aj[3:, :] != 0)
        if self.has_Zboson_coupling:
            self._spectrum += f"\n\t{np.sum(self.c_aj[3:, :] != 0)} non-zero Z boson coupling(s) beyond the SM."

        self.has_vector_coupling = np.any(self.d_aj != 0)
        if self.has_vector_coupling:
            # dark photon
            self.zprime = pdg.new_particle(
                name="zprime",
                pdgid=5921,
                mass=self.mzprime * 1e3,
                latex_name="Z^\\prime",
            )
            self._spectrum += f"\n\t{np.sum(self.d_aj != 0)} non-zero Z'-neutrino coupling(s)."

        self.has_scalar_coupling = np.any(self.s_aj != 0)
        if self.has_scalar_coupling:
            # dark scalar
            self.hprime = pdg.new_particle(
                name="hprime",
                pdgid=5901,
                mass=self.mhprime * 1e3,
                latex_name="h^\\prime",
            )
            self._spectrum += f"\n\t{np.sum(self.s_aj != 0)} non-zero h'-neutrino coupling(s)."

        self.has_TMM = np.any(self.t_aj != 0)
        if self.has_TMM:
            self._spectrum += f"\n\t{np.sum(self.t_aj != 0)} non-zero transition magnetic moment(s)."

    def _set_vertices_common(self):
        # Set some vertices that are treated the same in all models:

        # h' scalar couplings
        self.s_aj = np.array(
            [
                [0, 0, 0, self.s_e4, self.s_e5, self.s_e6],
                [0, 0, 0, self.s_mu4, self.s_mu5, self.s_mu6],
                [0, 0, 0, self.s_tau4, self.s_tau5, self.s_tau6],
                [0, 0, 0, self.s_44, self.s_45, self.s_46],
                [0, 0, 0, self.s_45, self.s_55, self.s_56],
                [0, 0, 0, self.s_46, self.s_56, self.s_66],
            ]
        )

        # transition mag moment scope (NOTE: dipole = t_aj = mu_tr / 2)
        self.t_aj = 0.5 * np.array(
            [
                [0, 0, 0, self.mu_tr_e4, self.mu_tr_e5, self.mu_tr_e6],
                [0, 0, 0, self.mu_tr_mu4, self.mu_tr_mu5, self.mu_tr_mu6],
                [0, 0, 0, self.mu_tr_tau4, self.mu_tr_tau5, self.mu_tr_tau6],
                [0, 0, 0, self.mu_tr_44, self.mu_tr_45, self.mu_tr_46],
                [0, 0, 0, self.mu_tr_45, self.mu_tr_55, self.mu_tr_56],
                [0, 0, 0, self.mu_tr_46, self.mu_tr_56, self.mu_tr_66],
            ]
        )


class GenericHNLModel(HNLModel):
    def __init__(self, model_file=None, **user_input):
        super().__init__(model_file, user_input=user_input)

        # set defaults
        self.c_e4 = 0.0
        self.c_e5 = 0.0
        self.c_e6 = 0.0
        self.c_mu4 = 0.0
        self.c_mu5 = 0.0
        self.c_mu6 = 0.0
        self.c_tau4 = 0.0
        self.c_tau5 = 0.0
        self.c_tau6 = 0.0
        self.c_44 = 0.0
        self.c_45 = 0.0
        self.c_46 = 0.0
        self.c_55 = 0.0
        self.c_56 = 0.0
        self.c_66 = 0.0

        self.d_e4 = 0.0
        self.d_e5 = 0.0
        self.d_e6 = 0.0
        self.d_mu4 = 0.0
        self.d_mu5 = 0.0
        self.d_mu6 = 0.0
        self.d_tau4 = 0.0
        self.d_tau5 = 0.0
        self.d_tau6 = 0.0
        self.d_44 = 0.0
        self.d_45 = 0.0
        self.d_46 = 0.0
        self.d_55 = 0.0
        self.d_56 = 0.0
        self.d_66 = 0.0

        # Z couplings of the charged fermions, fbar gamma^mu (cV - cA gamma5) f: Standard Model values
        # by default, (g / 2 c_W) (T3 - 2 Q s_W^2) and (g / 2 c_W) T3, in the scheme of const.py.
        _weak_vertex = const.gZ / 2.0
        self.ceV = _weak_vertex * (-0.5 + 2 * const.s2w)
        self.ceA = _weak_vertex * (-0.5)
        self.cuV = _weak_vertex * (0.5 - 4 * const.s2w / 3.0)
        self.cuA = _weak_vertex * 0.5
        self.cdV = _weak_vertex * (-0.5 + 2 * const.s2w / 3.0)
        self.cdA = _weak_vertex * (-0.5)

        self.deV = 0.0
        self.deA = 0.0
        self.duV = 0.0
        self.duA = 0.0
        self.ddV = 0.0
        self.ddA = 0.0

        self.deS = 0.0
        self.deP = 0.0
        # scalar couplings of the muon: those of the electron unless given
        self.dmuS = None
        self.dmuP = None
        self.duS = 0.0
        self.duP = 0.0
        self.ddS = 0.0
        self.ddP = 0.0

        self.cprotonV = None
        self.cneutronV = None
        self.cprotonA = None
        self.cneutronA = None
        self.dprotonV = None
        self.dneutronV = None
        self.dprotonA = None
        self.dneutronA = None
        self.dprotonS = None
        self.dneutronS = None
        self.dprotonP = None
        self.dneutronP = None

        # Now assign parameters based on user input
        self.__dict__.update(user_input)

        # initialize spectrum of HNLs
        self._initialize_spectrum()

        # and set vertices
        self.set_vertices()

    def set_vertices(self):

        self._set_vertices_common()

        ####################################################
        # SM Z boson couplings
        self.c_aj = np.array(
            [
                [const.gZ / 2, 0, 0, self.c_e4, self.c_e5, self.c_e6],
                [0, const.gZ / 2, 0, self.c_mu4, self.c_mu5, self.c_mu6],
                [0, 0, const.gZ / 2, self.c_tau4, self.c_tau5, self.c_tau6],
                [0, 0, 0, self.c_44, self.c_45, self.c_46],
                [0, 0, 0, self.c_45, self.c_55, self.c_56],
                [0, 0, 0, self.c_46, self.c_56, self.c_66],
            ]
        )

        ####################################################
        # Z' vector couplings
        self.d_aj = np.array(
            [
                [0, 0, 0, self.d_e4, self.d_e5, self.d_e6],
                [0, 0, 0, self.d_mu4, self.d_mu5, self.d_mu6],
                [0, 0, 0, self.d_tau4, self.d_tau5, self.d_tau6],
                [0, 0, 0, self.d_44, self.d_45, self.d_46],
                [0, 0, 0, self.d_45, self.d_55, self.d_56],
                [0, 0, 0, self.d_46, self.d_56, self.d_66],
            ]
        )

        prettyprinter.info(f"Model:{self._spectrum}")

        ####################################################
        # Nucleon couplings
        # n.b. lepton vertices already defined
        # for TMM, we already know it has to be (e*charge)

        if self.cprotonV is None:
            self.cprotonV = 2 * self.cuV + self.cdV
        if self.cprotonA is None:
            self.cprotonA = 2 * self.cuA + self.cdA
        if self.cneutronV is None:
            self.cneutronV = 2 * self.cdV + self.cuV
        if self.cneutronA is None:
            self.cneutronA = 2 * self.cdA + self.cuA

        if self.dprotonV is None:
            self.dprotonV = 2 * self.duV + self.ddV
        if self.dprotonA is None:
            self.dprotonA = 2 * self.duA + self.ddA
        if self.dneutronV is None:
            self.dneutronV = 2 * self.ddV + self.duV
        if self.dneutronA is None:
            self.dneutronA = 2 * self.ddA + self.duA

        if self.dmuS is None:
            self.dmuS = self.deS
        if self.dmuP is None:
            self.dmuP = self.deP

        if self.dprotonS is None:
            self.dprotonS = 2 * self.duS + self.ddS
        if self.dneutronS is None:
            self.dneutronS = 2 * self.ddS + self.duS
        if self.dprotonP is None:
            self.dprotonP = 2 * self.duP + self.ddP
        if self.dneutronP is None:
            self.dneutronP = 2 * self.ddP + self.duP

        self._update_spectrum()


class ThreePortalModel(HNLModel):
    def __init__(self, model_file=None, **user_input):
        super().__init__(model_file, user_input=user_input)

        # set defaults
        self.gD = 1.0
        self.alphaD = None

        self.epsilon = 1e-3
        self.epsilon2 = None
        self.chi = None
        self.alpha_epsilon2 = None

        self.epsilonZ = 0.0  # Z-Z' mass mixing

        self.theta = 0.0  # scalar mixing

        self.Ue4 = 0.0
        self.Ue5 = 0.0
        self.Ue6 = 0.0
        self.Umu4 = 1e-3
        self.Umu5 = 0.0
        self.Umu6 = 0.0
        self.Utau4 = 0.0
        self.Utau5 = 0.0
        self.Utau6 = 0.0
        self.UD4 = 1.0
        self.UD5 = 1.0
        self.UD6 = 1.0

        # Now assign parameters based on user input
        self.__dict__.update(user_input)

        # initialize spectrum of HNLs
        self._initialize_spectrum()

        # and set vertices
        self.set_vertices()

    def set_vertices(self):
        """
        set all other variables starting from base members

        """
        self._set_vertices_common()

        prettyprinter.info(f"Model:{self._spectrum}")

        # Kinetic mixing. epsilon is the mixing with the photon at low energy: a light Z' couples to
        # the electromagnetic current as -epsilon * eQED * Q_f, with eQED = sqrt(4 pi alpha(0)). The
        # algebra below is that of the hypercharge mixing -(sin(chi)/2) B.X at tree level, where the
        # same coupling reads -chi * cw * e_tree * Q_f with e_tree = g sw. We therefore take
        #
        #     chi = (epsilon / cw) * (eQED / e_tree) ,
        #
        # which keeps the tree-level cancellations exact (no coupling of a light Z' to neutrons or to
        # neutrinos) and gives the physical charge to the photon-like coupling.
        _chi_per_epsilon = const.eQED / const.e_tree / const.cw
        if self.chi is not None:
            self.epsilon = self.chi / _chi_per_epsilon
        elif self.epsilon2 is not None:
            self.epsilon = np.sqrt(self.epsilon2)
            self.chi = self.epsilon * _chi_per_epsilon
        elif self.alpha_epsilon2 is not None:
            self.epsilon = np.sqrt(self.alpha_epsilon2 / const.alphaQED)
            self.chi = self.epsilon * _chi_per_epsilon
        elif self.epsilon is not None:
            self.chi = self.epsilon * _chi_per_epsilon

        # dark coupling
        if self.alphaD is not None:
            self.gD = np.sqrt(4 * np.pi * self.alphaD)
        elif self.gD is not None:
            pass

        # CHARGED FERMION VERTICES
        # all the following is true to leading order in chi
        self.tanchi = math.tan(self.chi)
        self.sinof2chi = 2 * self.tanchi / (1.0 + self.tanchi**2)
        self.cosof2chi = (1.0 - self.tanchi**2) / (1.0 + self.tanchi**2)
        self.s2chi = (1.0 - self.cosof2chi) / 2.0
        self.c2chi = 1 - self.s2chi

        # Z-Z' mixing angle beta from kinetic mixing (chi) and mass mixing (epsilonZ).
        #
        # After the kinetic term is made canonical (B -> B - tan(chi) X, X -> X/cos(chi)), the
        # (Z0, X) mass matrix, in units of mZ^2, is
        #
        #     M11 = 1
        #     M12 = sw*tan(chi) + epsilonZ/cos(chi)
        #     M22 = sw^2*tan(chi)^2 + (mzprime/mZ)^2/cos(chi)^2 + 2*epsilonZ*sw*tan(chi)/cos(chi)
        #
        # with epsilonZ = deltaM^2/mZ^2 the coefficient of the Z X mass term. The rotation
        # Z = cbeta*Z0 + sbeta*X, Z' = -sbeta*Z0 + cbeta*X diagonalizes it for
        #
        #     tan(2 beta) = 2*M12/(M11 - M22) = _entry_11/_entry_22 ,
        #
        # which is Eq. (7) of Babu, Kolda, and March-Russell, hep-ph/9710441. Here mzprime and
        # mZ are the Lagrangian mass parameters. We also use them as the propagator masses,
        # which holds up to O(beta^2) shifts.
        self._entry_11 = const.sw * self.sinof2chi + 2 * self.epsilonZ * math.cos(self.chi)
        self._entry_22 = self.c2chi - const.s2w * self.s2chi - (self.mzprime / const.m_Z) ** 2 - 2 * self.epsilonZ * const.sw * math.sin(self.chi)
        self.tanof2beta = self._entry_11 / self._entry_22 if self._entry_22 != 0 else np.inf

        # Branch: beta = arctan(tan(2 beta))/2, in [-pi/4, pi/4], so that beta -> 0 when the
        # mixing vanishes for mzprime below AND above mZ (the Sign(1 - delta^2) of Eq. (2.7)
        # in Curtin, Essig, Gori, and Shelton, arXiv:1412.0018). The other branch, with
        # 2*beta in (pi/2, pi) for mzprime > mZ, swaps the labels of the two eigenstates and
        # sends the Z couplings to the SM fermions to zero (GitHub issue #40).
        _norm = np.hypot(self._entry_11, self._entry_22)
        if _norm > 0:
            _branch = 1.0 if self._entry_22 >= 0 else -1.0
            self.sinof2beta = _branch * self._entry_11 / _norm
            self.cosof2beta = abs(self._entry_22) / _norm
        else:
            self.sinof2beta = 0.0
            self.cosof2beta = 1.0

        self.cbeta = math.sqrt((1 + self.cosof2beta) / 2.0)  # >= 1/sqrt(2)
        self.sbeta = self.sinof2beta / (2 * self.cbeta)  # carries the sign of beta
        self.tbeta = self.sbeta / self.cbeta

        if abs(self.sbeta) > 0.1:
            logger.warning(
                f"Large Z-Z' mixing: sin(beta) = {self.sbeta:.3g} for mzprime = {self.mzprime} GeV. "
                "The Z and Z' masses are shifted from mZ and mzprime at O(beta^2), which DarkNews neglects, "
                "and the Z couplings to SM fermions depart from their SM values at O(beta)."
            )

        # some abbreviations
        self._weak_vertex = const.gZ / 2.0  # g / 2 cw, normalized to Gf with rho = 1
        # Coupling of the dark current g_D X_mu nubar_D gamma^mu P_L nu_D to the mass eigenstates. The
        # canonical field is X cos(chi), and it contains sin(beta) Z + cos(beta) Z'.
        self._gschi = self.gD * self.sbeta / math.cos(self.chi)
        self._gD_zprime = self.gD * self.cbeta / math.cos(self.chi)

        # dark couplings acquired by Z boson
        self._g_weak_correction = self.cbeta + self.tanchi * const.sw * self.sbeta
        self._g_dark_correction = self.cbeta * self.tanchi * const.sw - self.sbeta

        # Charged leptons
        self.ceV = self._weak_vertex * (self.cbeta * (2 * const.s2w - 0.5) + 3.0 / 2.0 * self.sbeta * const.sw * self.tanchi)
        self.ceA = self._weak_vertex * (-(self.cbeta + self.sbeta * const.sw * self.tanchi) / 2.0)

        # quarks
        self.cuV = self._weak_vertex * (self.cbeta * (0.5 - 4 * const.s2w / 3.0) - 5.0 / 6.0 * self.sbeta * const.sw * self.tanchi)
        self.cuA = self._weak_vertex * ((self.cbeta + self.sbeta * const.sw * self.tanchi) / 2.0)

        self.cdV = self._weak_vertex * (self.cbeta * (-0.5 + 2 * const.s2w / 3.0) + 1.0 / 6.0 * self.sbeta * const.sw * self.tanchi)
        self.cdA = self._weak_vertex * (-(self.cbeta + self.sbeta * const.sw * self.tanchi) / 2.0)

        # Z' couplings to SM fermions, in the convention  fbar gamma^mu (gV - gA gamma5) f Z'_mu.
        # Every fermion follows from the same expression (Eq. (2.10) of arXiv:1412.0018 and
        # Eq. (19) of hep-ph/9710441, up to the overall sign of the Z' field):
        #
        #     gV = (g/2cw) * [ (cbeta*sw*tanchi - sbeta)*T3 - 2*Q*(cbeta*sw*tanchi - sbeta*sw^2) ]
        #     gA = (g/2cw) * (cbeta*sw*tanchi - sbeta)*T3
        #
        # A light, kinetically-mixed Z' then couples to -eQED*epsilon*Q: +e*epsilon for the
        # electron, -e*epsilon for the proton, and 0 for the neutron.
        self.deV = self._weak_vertex * (3.0 / 2.0 * self.cbeta * const.sw * self.tanchi - self.sbeta * (-0.5 + 2 * const.s2w))
        self.deA = self._weak_vertex * ((self.sbeta - self.cbeta * const.sw * self.tanchi) / 2.0)

        self.duV = self._weak_vertex * (-5.0 / 6.0 * self.cbeta * const.sw * self.tanchi - self.sbeta * (0.5 - 4.0 / 3.0 * const.s2w))
        self.duA = self._weak_vertex * ((-self.sbeta + self.cbeta * const.sw * self.tanchi) / 2.0)

        self.ddV = self._weak_vertex * (1.0 / 6.0 * self.cbeta * const.sw * self.tanchi - self.sbeta * (-0.5 + 2 / 3.0 * const.s2w))
        self.ddA = self._weak_vertex * ((self.sbeta - self.cbeta * const.sw * self.tanchi) / 2.0)

        self.dprotonV = 2 * self.duV + self.ddV
        self.dprotonA = 2 * self.duA + self.ddA
        self.dneutronV = 2 * self.ddV + self.duV
        self.dneutronA = 2 * self.ddA + self.duA

        self.cprotonV = 2 * self.cuV + self.cdV
        self.cprotonA = 2 * self.cuA + self.cdA
        self.cneutronV = 2 * self.cdV + self.cuV
        self.cneutronA = 2 * self.cdA + self.cuA

        # ###################################################
        # NEUTRAL FERMION VERTICES
        self.Ue = [1, 0, 0, self.Ue4, self.Ue5, self.Ue6]
        self.Umu = [0, 1, 0, self.Umu4, self.Umu5, self.Umu6]
        self.Utau = [0, 0, 1, self.Utau4, self.Utau5, self.Utau6]
        self.Udark = [0, 0, 0, self.UD4, self.UD5, self.UD6]

        # FIX-ME -- expand to arbitrary number of dark flavors?
        self.n_dark_flavors = 1

        # list of dark flavors
        self.inds_dark = range(const.ind_tau + 1, 3 + self.n_dark_flavors)
        # list of heavy neutrinos
        self.inds_hnls = range(3, 6)

        # Mixing matrices
        # if PMNS, use dtype=complex
        self.Ulep = np.diag(np.full_like(self.Ue, np.longdouble(1)))
        # self.Ulep = np.diag(np.full(self.n_nus,1,dtype=complex))
        # self.Ulep[:3,:3] = const.UPMNS # massless light neutrinos

        # loop over HNL indices
        for i in range(3, self.n_HNLs + 3):
            self.Ulep[const.ind_e, i] = self.Ue[i]
            self.Ulep[i, const.ind_e] = self.Ue[i]

            self.Ulep[const.ind_mu, i] = self.Umu[i]
            self.Ulep[i, const.ind_mu] = self.Umu[i]

            self.Ulep[const.ind_tau, i] = self.Utau[i]
            self.Ulep[i, const.ind_tau] = self.Utau[i]

            self.Ulep[self.inds_dark, i] = self.Udark[i] / self.n_dark_flavors
            self.Ulep[i, self.inds_dark] = self.Udark[i] / self.n_dark_flavors

        # Matrices ------------------
        # 3 x n
        self.Ua = self.Ulep[const.inds_active, :]
        # 3 x 3
        self.Uactive_heavy = self.Ulep[const.inds_active, 3:]

        # n_dark_flavors x n
        self.UD = self.Ulep[self.inds_dark, :]
        # n_dark_flavors x 3
        self.UD_heavy = self.Ulep[self.inds_dark, 3:]

        # (Ua^dagger . Ua)_ij = Uei Uej + Umui Umuj + Utaui Utauj
        self.C_weak = np.dot(self.Ua.conjugate().T, self.Ua)
        # (UDi^dagger . UD)_ij
        self.D_dark = np.dot(self.UD.conjugate().T, self.UD)

        # Vectors ------------------
        # ( |Ua4|^2, |Ua5|^2, |Ua6|^2, ...)
        self.UactiveUactive_diag = np.diagonal(np.dot(self.Uactive_heavy.conjugate(), self.Uactive_heavy.T))
        # ( |UD4|^2, |UD5|^2, |UD6|^2, ...)
        self.UDUD_diag = np.diagonal(np.dot(self.UD_heavy.conjugate(), self.UD_heavy.T))
        # (Ua4* UD4, Ua5* UD5, Ua6* UD6,..)
        self.UactiveUD_diag = np.diagonal(np.dot(self.Uactive_heavy.conjugate(), self.UD_heavy.T))

        # ( |Ue4|^2 +  |Ue5|^2 + ... , |Umu4|^2 + |Umu5|^2 + ..., |Utau4|^2 + |Utau5|^2 + ...)
        self.UahUah_mass_summed = np.sum(np.dot(self.Uactive_heavy.conjugate(), self.Uactive_heavy.T), axis=0)
        # (Ue4* UD4 + Ue5* UD5+... , Umu4* Umu4 + Umu5* Umu5+..., Utau4* Utau4 + Utau5* Utau5+...)
        self.UDhUDh_mass_summed = np.sum(np.dot(self.UD_heavy.conjugate(), self.UD_heavy.T), axis=0)
        # (Ue4* UD4 + Ue5* UD5+... , Umu4* Umu4 + Umu5* Umu5+..., Utau4* Utau4 + Utau5* Utau5+...)
        self.UahUDh_mass_summed = np.sum(np.dot(self.Uactive_heavy.conjugate(), self.UD_heavy.T), axis=0)

        # Numbers ------------------
        # |U_a4|^2 + |U_{a5}|^2 + ...
        self.A_heavy_sum = np.sum(self.UactiveUactive_diag)
        # |U_D4|^2 + |U_{D5}|^2 + ...
        self.D_heavy_sum = np.sum(self.UDUD_diag)
        # U_A4* U_D4 + U_A5* U_D5 + ..
        self.AD_heavy_sum = np.sum(self.UactiveUD_diag)

        self.A4 = self.Ue4**2 + self.Umu4**2 + self.Utau4**2
        self.A5 = self.Ue5**2 + self.Umu5**2 + self.Utau5**2
        self.A6 = self.Ue6**2 + self.Umu6**2 + self.Utau6**2

        self.D4 = self.UD4**2  # self.UD4#(1.0 - self.A4 - self.A5)/(1.0+self.R)
        self.D5 = self.UD5**2  # self.UD5#(1.0 - self.A4 - self.A5)/(1.0+1.0/self.R)
        self.D6 = self.UD6**2  # self.UD6#(1.0 - self.A4 - self.A5)/(1.0+1.0/self.R)

        # Interaction vertices between neutral leptons (matrices) ------------------

        # Z vertices c_ij (3 x 3) where ij are the heavy mass eigenstate indices
        # c^{ij} ~ (g/2c_W) (U_{\alpha i}^* U_{\alpha j} ( 1 + s_W \chi \beta )) + U_{Di}^* U_{Dj} g_X Q_X \beta
        self.c_ij = self._weak_vertex * self.C_weak * self._g_weak_correction + self.D_dark * self._gschi

        # Z' vertices d_ij (n x n) where ij are mass eigenstate indices
        # d^{ij} ~ (g/2c_W) (U_{\alpha i}^* U_{\alpha j} ( s_W \chi  - \beta)) + U_{Di}^* U_{Dj} g_X Q_X
        self.d_ij = self._weak_vertex * self.C_weak * self._g_dark_correction + self.D_dark * self._gD_zprime

        # Leptonic mixing matrix with all zeros except the active and dark sub-blocks
        Ulep_active_only = np.kron(np.diag([1, 0]), self.Ulep[:3, :3])
        Ulep_dark_only = np.diag(6 * [0])
        Ulep_dark_only[self.inds_dark, self.inds_dark] = self.Ulep[self.inds_dark, self.inds_dark]

        # normalization of low-energy flavor states
        # sqrt( 1- Sum_i=4^6 |U_ai|^2)
        # self.le_state_norms = np.sqrt(1 - np.sum((self.Ulep.conjugate()*self.Ulep)[:,3:], axis=1))

        # Z and Z' couplings between the LOW-ENERGY flavor states and the mass eigenstates,
        # c_aj and d_aj (n x n):
        #   rows: flavors (0 - e, 1 - mu, 2 - tau, 3 - dark_flavor1, 4 - dark_flavor2 or sterile, 4 - dark_flavor3 or sterile)
        #   columns: mass eigenstate indices
        #
        # The active flavors couple to the Z through C_ij = sum_alpha U*_{alpha i} U_{alpha j} and the
        # dark flavor to the Z' through D_ij = U*_{D i} U_{D j}. Unitarity gives C_ij + D_ij = delta_ij,
        # so that the light-heavy entries of the two have OPPOSITE signs: for the light state alpha and
        # the heavy state N,
        #
        #     C_{alpha N} = + U_{alpha N} ,        D_{alpha N} = - U_{alpha N} |U_{D N}|^2 ,
        #
        # to leading order in the active-heavy mixing. The relative sign sets the Z-Z' interference
        # in upscattering and in decays. Before version 1.1 both entries were negative.
        active_part = np.array(Ulep_active_only - np.dot(self.Ulep[:, :3], self.C_weak[:3]), dtype=float)
        active_part[:3, 3:] *= -1
        dark_part = Ulep_dark_only - np.dot(self.Ulep[:, 3:], self.D_dark[3:])

        self.c_aj = self._weak_vertex * self._g_weak_correction * active_part + self._gschi * dark_part
        self.c_aj[3:, 3:] = self.c_ij[3:, 3:]

        self.d_aj = self._weak_vertex * self._g_dark_correction * active_part + self._gD_zprime * dark_part
        # now we make the HH subblock couple like genuine mass states
        self.d_aj[3:, 3:] = self.d_ij[3:, 3:]

        # ########################
        # Scalar couplings
        self.tantheta = np.tan(self.theta)
        self.sintheta = np.sin(self.theta)
        self.costheta = np.cos(self.theta)

        # light quark couplings determine higgs coupling to nucleon
        # see e.g. arxiv.org/abs/1306.4710
        self.sigma_l = 0.058  # GeV
        self.sigma_0 = 0.055  # GeV
        z = 1.49  # isospin breaking parameter
        y = 1 - self.sigma_0 / self.sigma_l
        _prefactor = 1 / (const.m_u + const.m_d) * self.sigma_l / const.m_avg
        self.fu = _prefactor * const.m_u * (2 * z + y * (1 - z)) / (1 + z)
        self.fd = _prefactor * const.m_d * (2 - y * (1 - z)) / (1 + z)
        self.fs = _prefactor * const.m_s * y

        self.fN_higgs = 2 / 9 + 7 / 9 * (self.fu + self.fd + self.fs)
        self.c_nucleon_higgs = self.fN_higgs * const.m_avg / const.vev_EW

        # Higgs portal. The SM Higgs couples as -(m_f / v) h0 fbar f, with v = 246 GeV, and the
        # mass eigenstates are h0 = cos(theta) h + sin(theta) h'. The h' therefore couples to every
        # fermion as -sin(theta) m_f / v, and to the nucleon as -sin(theta) f_N m_N / v.
        self.cnucleonS = -self.sintheta * self.c_nucleon_higgs

        # isospin
        self.dprotonS = self.cnucleonS
        self.dneutronS = self.cnucleonS
        self.deS = -self.sintheta * const.m_e / const.vev_EW
        self.dmuS = -self.sintheta * const.m_mu / const.vev_EW

        # no pseudo-scalar coupling
        self.deP = 0.0
        self.dmuP = 0.0

        self._update_spectrum()

