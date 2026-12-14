import json
import logging

import numpy as np
import vegas as vg

from DarkNews import MC, const, integrands, pdg
from DarkNews import amplitudes as amps
from DarkNews import decay_rates as dr
from DarkNews import phase_space as ps

from . import Cfourvec as Cfv

logger = logging.getLogger("logger." + __name__)


def _with_extras(value, norm, integrator, return_norm, return_integrator):
    """Optionally return the integrand normalisation and the vegas integrator next to a result.

    With neither flag set this is just ``value``, so existing callers are unaffected.
    Otherwise it is the list ``[value, norm, integrator]`` restricted to the requested
    extras, in that order -- the convention of the ``return_norm`` / ``return_dec`` /
    ``return_xsec`` keywords that SIREN's DarkNews interface relies on to keep an adapted
    integrator in memory instead of going through files (``savefile_norm`` /
    ``savefile_dec``, which remain available). ``norm`` and ``integrator`` are None when
    no integration was needed (analytic widths, energies below threshold).
    """
    if not (return_norm or return_integrator):
        return value
    out = [value]
    if return_norm:
        out.append(norm)
    if return_integrator:
        out.append(integrator)
    return out


def _all_zero(vectors):
    """True if every effective coupling of every diagram vanishes."""
    return all(np.all(np.asarray(c) == 0) for couplings in vectors.values() for c in couplings)


class UpscatteringProcess:
    def __init__(self, nu_projectile, nu_upscattered, nuclear_target, scattering_regime, TheoryModel, helicity, dis_pdf=None):
        """
        A class to describe the process of neutrino upscattering, which involves a neutrino scattering off a target and gaining energy in the process.
        This class supports various scattering regimes (coherent, proton elastic, and neutron elastic), and allows for the calculation of total and differential cross sections for these processes.

        Attributes:
            nuclear_target (object): The nuclear target involved in the scattering process.
            scattering_regime (str): The regime of scattering: 'coherent', 'p-el' (proton elastic), 'n-el' (neutron elastic), 'DIS', or 'electron' (atomic electrons).
            target (object): The actual target of the scattering, which could be the whole nucleus, a constituent nucleon, or constituent quarks, depending on the scattering regime.
            target_multiplicity (int): The number of targets involved in the scattering process, relevant for calculating cross sections.
            nu_projectile (object): The incoming neutrino involved in the upscattering process.
            nu_upscattered (object): The upscattered neutrino resulting from the scattering process.
            TheoryModel (object): The theoretical model used to describe the interactions in the upscattering process.
            helicity (str): The helicity configuration of the upscattering process, either 'conserving' or 'flipping'.
            MA (float): The mass of the target involved in the scattering.
            mzprime (float): The mass of the Z' boson in the theory model, if applicable.
            mhprime (float): The mass of the H' boson in the theory model, if applicable.
            m_ups (float): The mass of the upscattered neutrino.
            Cij, Vij, Sij, Tij (float): Couplings of the projectile and the upscattered neutrino to the Z, Z', h', and photon (dipole).
            Ethreshold (float): The minimum energy threshold for the upscattering process to occur.
            vectorized_total_xsec (function): A vectorized function to calculate the total cross section for the upscattering process.
            calculable_diagrams (list): A list of diagrams that can be calculated for the upscattering process.

        Methods:
            __init__(self, nu_projectile, nu_upscattered, nuclear_target, scattering_regime, TheoryModel, helicity): Initializes the upscattering process with specified parameters.
            scalar_total_xsec(self, Enu, diagram="total", NINT=MC.NINT, NEVAL=MC.NEVAL, NINT_warmup=MC.NINT_warmup, NEVAL_warmup=MC.NEVAL_warmup, savefile_xsec=None, savefile_norm=None): Calculates the scalar total cross section for a given neutrino energy and diagram.
            total_xsec(self, Enu, diagrams=["total"], NINT=MC.NINT, NEVAL=MC.NEVAL, NINT_warmup=MC.NINT_warmup, NEVAL_warmup=MC.NEVAL_warmup, seed=None, savestr=None): Calculates the total cross section for the upscattering process for a fixed neutrino energy.
            diff_xsec_Q2(self, Enu, Q2, diagrams=["total"]): Calculates the differential cross section for the upscattering process as a function of the squared momentum transfer Q2.
        """

        self.nuclear_target = nuclear_target
        self.scattering_regime = scattering_regime
        if self.scattering_regime == "coherent":
            self.target = self.nuclear_target
        elif self.scattering_regime == "p-el":
            self.target = self.nuclear_target.get_constituent_nucleon("proton")
        elif self.scattering_regime == "n-el":
            self.target = self.nuclear_target.get_constituent_nucleon("neutron")
        elif self.scattering_regime == "DIS":
            self.target = self.nuclear_target.get_constituent_quarks(pdf=dis_pdf)
        elif self.scattering_regime == "electron":
            self.target = self.nuclear_target.get_constituent_electron()
        else:
            logger.error(f"Scattering regime {scattering_regime} not supported.")

        # How many constituent targets inside scattering regime?
        if self.scattering_regime == "coherent":
            self.target_multiplicity = 1
        elif self.scattering_regime == "p-el":
            self.target_multiplicity = self.nuclear_target.Z
        elif self.scattering_regime == "n-el":
            self.target_multiplicity = self.nuclear_target.N
        elif self.scattering_regime == "DIS":
            # The DIS cross section (amplitudes.dis_diff_xsec_dxdy_terms) already sums over the
            # Z protons and N neutrons of the nucleus, so no extra multiplicity is applied here.
            self.target_multiplicity = 1
        elif self.scattering_regime == "electron":
            self.target_multiplicity = self.nuclear_target.Z
        else:
            logger.error(f"Scattering regime {self.scattering_regime} not supported.")

        self.nu_projectile = nu_projectile
        self.nu_upscattered = nu_upscattered
        self.TheoryModel = TheoryModel
        self.helicity = helicity

        self.MA = self.target.mass
        self.mzprime = TheoryModel.mzprime if TheoryModel.mzprime is not None else 1e10
        self.mhprime = TheoryModel.mhprime if TheoryModel.mhprime is not None else 1e10
        self.m_ups = self.nu_upscattered.mass

        if self.helicity == "conserving":
            self.h_upscattered = -1
        elif self.helicity == "flipping":
            self.h_upscattered = +1
        else:
            logger.error(f"Error! Could not find helicity case {self.helicity}")

        # Neutrino vs antineutrino. pdg.get_lepton_index returns the DOUBLET index, which
        # is deliberately the same for nu_mu and nu_mu_bar, so the couplings below cannot
        # distinguish them. The physical difference is the sign of the parity-odd
        # vector x axial interference, which amplitudes.py applies by flipping the
        # hadronic axial form factor with this sign (see the FFNCga assignment there).
        self.is_antineutrino = int(nu_projectile.pdgid) < 0
        self.projectile_axial_sign = -1.0 if self.is_antineutrino else +1.0

        # The model matrices multiply the operators nubar_a (...) N_j, which mediate the decay. Production
        # runs through their Hermitian conjugates, hence the complex conjugation (a no-op for real couplings).
        a, j = pdg.get_lepton_index(nu_projectile), pdg.get_HNL_index(nu_upscattered)
        self.Cij = np.conj(TheoryModel.c_aj[a, j])
        self.Vij = np.conj(TheoryModel.d_aj[a, j])
        self.Sij = np.conj(TheoryModel.s_aj[a, j])
        self.Tij = np.conj(TheoryModel.t_aj[a, j])

        # The couplings and form factors of the target are assembled in amplitudes.target_currents from the
        # quark and nucleon couplings of the model.

        # W exchange, nu_e e -> e (W e -> N): electron targets and electron neutrinos only. It needs
        # the mixing U_eN, which only the three-portal model defines. The s-channel diagram of
        # electron antineutrinos is not implemented.
        self.w_mixing = None
        if getattr(self.target, "is_electron", False) and pdg.get_lepton_index(nu_projectile) == const.ind_e and hasattr(TheoryModel, "Ulep"):
            if self.is_antineutrino:
                logger.warning("W exchange is not implemented for electron antineutrinos on electrons. Only the neutral-current diagrams are included.")
            else:
                self.w_mixing = TheoryModel.Ulep[const.ind_e, pdg.get_HNL_index(nu_upscattered)]

        # Neutrino energy threshold
        self.Ethreshold = self.m_ups**2 / 2.0 / self.MA + self.m_ups

        # vectorize total cross section calculator using vegas integration
        self.vectorized_total_xsec = np.vectorize(
            self.scalar_total_xsec,
            excluded=["self", "diagram", "NINT", "NEVAL", "NINT_warmup", "NEVAL_warmup", "savefile_xsec", "savefile_norm", "return_xsec", "return_norm"],
        )

        self.calculable_diagrams = find_calculable_diagrams(TheoryModel)

    def vanishes(self):
        """True if the cross section is identically zero in this model.

        This is the case if the projectile does not couple to the upscattered state, or if the target
        does not couple to any mediator that they exchange. We evaluate the effective couplings of all
        diagrams at three values of Q2, with the same functions as the cross section. For DIS only the
        couplings of the neutral leptons are checked.
        """
        if self.scattering_regime == "DIS":
            return all(c == 0 for c in (self.Cij, self.Vij, self.Sij, self.Tij))
        M = self.target.mass
        Enu = 2 * self.Ethreshold + 1.0
        s = M**2 + 2 * M * Enu
        Q2min, Q2max = ps.upscattering_Q2min(Enu, self.m_ups, M), ps.upscattering_Q2max(Enu, self.m_ups, M)
        Q2 = np.minimum(Q2min + np.array([1e-4, 1e-3, 1e-2]), 0.9 * Q2max)
        t = -Q2
        u = 2 * M**2 + self.m_ups**2 - s - t
        return _all_zero(amps._effective_couplings(self, amps.target_currents(self, Q2), t, u, M))

    def scalar_total_xsec(
        self,
        Enu,
        diagram="total",
        NINT=MC.NINT,
        NEVAL=MC.NEVAL,
        NINT_warmup=MC.NINT_warmup,
        NEVAL_warmup=MC.NEVAL_warmup,
        savefile_xsec=None,
        savefile_norm=None,
        return_xsec=False,
        return_norm=False,
    ):
        """
        Total upscattering cross section in cm^2 at a single neutrino energy, for the
        whole nuclear target.

        With return_norm and/or return_xsec the result is the list
        [xsec, integrand normalisation (dict), vegas integrator], restricted to the
        requested extras (both None below threshold).

        Like total_xsec and diff_xsec_Q2, this INCLUDES the constituent multiplicity:
        Z for "p-el", N for "n-el", 1 for "coherent" and "DIS" (whose structure function
        already sums the nucleons). It used to be the only one of the three that returned
        the cross section per single nucleon, so integrating diff_xsec_Q2 gave Z times
        scalar_total_xsec for proton-elastic scattering.
        """
        # below threshold
        if Enu < (self.Ethreshold):
            return _with_extras(0.0, None, None, return_norm, return_xsec)
        else:
            # DIS integrates over (x, y); the elastic regimes over Q2 alone.
            DIM = 2 if self.scattering_regime == "DIS" else 1
            batch_f = integrands.UpscatteringXsec(dim=DIM, Enu=Enu, ups_case=self, diagram=diagram)
            integ = vg.Integrator(DIM * [[0.0, 1.0]])  # unit hypercube

            if savefile_norm is not None:
                # Save normalization information
                with open(savefile_norm, "w") as f:
                    json.dump(batch_f.norm, f)
            integrals = MC.run_vegas(
                batch_f, integ, adapt_to_errors=True, NINT=NINT, NEVAL=NEVAL, NINT_warmup=NINT_warmup, NEVAL_warmup=NEVAL_warmup, savestr=savefile_xsec
            )
            logger.debug("Main VEGAS run completed.")

            xsec = integrals["diff_xsec"].mean * batch_f.norm["diff_xsec"] * self.target_multiplicity
            return _with_extras(xsec, batch_f.norm, integ, return_norm, return_xsec)

    def total_xsec(
        self, Enu, diagrams=["total"], NINT=MC.NINT, NEVAL=MC.NEVAL, NINT_warmup=MC.NINT_warmup, NEVAL_warmup=MC.NEVAL_warmup, seed=None, savestr=None
    ):
        """
        Returns the total upscattering xsec for a fixed neutrino energy in cm^2
        """

        if seed is not None:
            np.random.seed(seed)

        self.Enu = Enu
        all_xsecs = 0.0
        for diagram in diagrams:
            if diagram in self.calculable_diagrams or diagram == "total":
                tot_xsec = self.vectorized_total_xsec(
                    Enu, diagram=diagram, NINT=NINT, NEVAL=NEVAL, NINT_warmup=NINT_warmup, NEVAL_warmup=NEVAL_warmup, savefile_xsec=savestr
                )
            else:
                logger.warning(f"Warning: Diagram not found. Either not implemented or misspelled. Setting tot xsec it to zero: {diagram}")
                tot_xsec = 0.0 * Enu

            #############
            # integrated xsec in cm^2 (scalar_total_xsec already carries the multiplicity)
            all_xsecs += tot_xsec
            logger.debug(f"Total cross section for {diagram} calculated.")

        return all_xsecs

    def diff_xsec_Q2(self, Enu, Q2, diagrams=["total"]):
        """
        Returns the differential upscattering xsec for a fixed neutrino energy in cm^2,
        for the whole nuclear target (constituent multiplicity included, as in
        total_xsec and scalar_total_xsec -- also when a dictionary of diagrams is returned).
        """
        s = Enu * self.MA * 2 + self.MA**2
        physical = (Q2 > ps.upscattering_Q2min(Enu, self.m_ups, self.MA)) & (Q2 < ps.upscattering_Q2max(Enu, self.m_ups, self.MA))
        u = 2 * self.MA**2 + self.m_ups**2 - s + Q2
        diff_xsecs = amps.upscattering_dxsec_dQ2([s, -Q2, u], process=self, diagrams=diagrams)
        if type(diff_xsecs) is dict:
            return {key: diff_xsecs[key] * physical * self.target_multiplicity for key in diff_xsecs.keys()}
        else:
            return diff_xsecs * physical * self.target_multiplicity


class FermionDileptonDecay:
    def __init__(self, nu_parent, nu_daughter, final_lepton1, final_lepton2, TheoryModel, h_parent=-1, conjugate=False):
        """
        The decay N_i -> N_j l^- l^+ of an HNL with helicity label h_parent.

        conjugate=True describes the HNL made by an antineutrino: the Nbar for a Dirac HNL, and the N
        of opposite helicity for a Majorana HNL. Its helicity is -h_parent (see UpscatteringProcess).
        By CP its decay is that of an N of helicity h_parent with l^- and l^+ exchanged, so the rate is
        evaluated with the same expressions and the two leptons trade places in the events and in
        differential_width. The exchange matters when the leptons have axial couplings or W exchange
        contributes. Two-body decays need no exchange.
        """

        self.TheoryModel = TheoryModel
        self.HNLtype = TheoryModel.HNLtype
        self.h_parent = h_parent
        self.conjugate = conjugate

        self.nu_parent = nu_parent
        self.nu_daughter = nu_daughter
        self.secondaries = [final_lepton1, final_lepton2]

        # particle masses
        self.mzprime = TheoryModel.mzprime if TheoryModel.mzprime is not None else 1e10
        self.mhprime = TheoryModel.mhprime if TheoryModel.mhprime is not None else 1e10
        self.mm = final_lepton1.mass * const.MeV_to_GeV
        self.mp = final_lepton2.mass * const.MeV_to_GeV

        # Neutral lepton vertices
        if nu_daughter == pdg.nulight:
            self.Cih = np.sqrt(np.sum(np.abs(TheoryModel.c_aj[const.inds_active, pdg.get_HNL_index(nu_parent)]) ** 2))
            self.Dih = np.sqrt(np.sum(np.abs(TheoryModel.d_aj[const.inds_active, pdg.get_HNL_index(nu_parent)]) ** 2))
            self.Sih = np.sqrt(np.sum(np.abs(TheoryModel.s_aj[const.inds_active, pdg.get_HNL_index(nu_parent)]) ** 2))
            self.Tih = np.sqrt(np.sum(np.abs(TheoryModel.t_aj[const.inds_active, pdg.get_HNL_index(nu_parent)]) ** 2))
        else:
            self.Cih = TheoryModel.c_aj[pdg.get_HNL_index(nu_daughter), pdg.get_HNL_index(nu_parent)]
            self.Dih = TheoryModel.d_aj[pdg.get_HNL_index(nu_daughter), pdg.get_HNL_index(nu_parent)]
            self.Sih = TheoryModel.s_aj[pdg.get_HNL_index(nu_daughter), pdg.get_HNL_index(nu_parent)]
            self.Tih = TheoryModel.t_aj[pdg.get_HNL_index(nu_daughter), pdg.get_HNL_index(nu_parent)]

        # Charged lepton vertices
        self.Cv = TheoryModel.ceV
        self.Ca = TheoryModel.ceA
        self.Dv = TheoryModel.deV
        self.Da = TheoryModel.deA
        # The gauge couplings are universal. The scalar couplings are those of the lepton in the final
        # state: in the three-portal model they are proportional to its mass.
        is_muon = abs(int(final_lepton1.pdgid)) == 13
        self.Ds = getattr(TheoryModel, "dmuS", TheoryModel.deS) if is_muon else TheoryModel.deS
        self.Dp = getattr(TheoryModel, "dmuP", TheoryModel.deP) if is_muon else TheoryModel.deP

        if nu_parent == pdg.neutrino4:
            self.m_parent = TheoryModel.m4
        elif nu_parent == pdg.neutrino5:
            self.m_parent = TheoryModel.m5
        elif nu_parent == pdg.neutrino6:
            self.m_parent = TheoryModel.m6
        else:
            self.m_parent = 0.0

        if nu_daughter == pdg.neutrino4:
            self.m_daughter = TheoryModel.m4
        elif nu_daughter == pdg.neutrino5:
            self.m_daughter = TheoryModel.m5
        elif nu_daughter == pdg.neutrino6:
            self.m_daughter = TheoryModel.m6
        else:
            self.m_daughter = 0.0

        # Couplings of each daughter state, for the three-body rate (decay_rates.diff_gamma_Ni_to_Nj_ell_ell).
        #
        # A light daughter is not observed, and the rate is the sum over the three light states, taken
        # here in the flavor basis. Each entry holds the neutral couplings (c, d, s, t) of one state and
        # the mixing products of the two W diagrams,
        #
        #   cc_lnc:  N -> l1^- W^+,  W^+ -> l2^+ nu      contributes to the daughter flavor of l2,
        #   cc_lnv:  N -> l2^+ W^-,  W^- -> l1^- nubar   contributes to the daughter flavor of l1 (Majorana only),
        #
        # with l1 = final_lepton1 (negative) and l2 = final_lepton2 (positive). The sum over flavors is
        # exact. The single couplings Cih, Dih, Sih, and Tih above are exact for the squared terms and
        # for the two-body rates, and are not used in the three-body interference terms.
        Ulep = getattr(TheoryModel, "Ulep", None)
        i_parent = pdg.get_HNL_index(nu_parent)
        f1, f2 = pdg.get_lepton_index(final_lepton1), pdg.get_lepton_index(final_lepton2)
        self.daughter_states = []
        if nu_daughter == pdg.nulight:
            for alpha in const.inds_active:
                self.daughter_states.append(
                    dict(
                        c=TheoryModel.c_aj[alpha, i_parent],
                        d=TheoryModel.d_aj[alpha, i_parent],
                        s=TheoryModel.s_aj[alpha, i_parent],
                        t=TheoryModel.t_aj[alpha, i_parent],
                        cc_lnc=Ulep[f1, i_parent] if (Ulep is not None and alpha == f2) else 0.0,
                        cc_lnv=Ulep[f2, i_parent] if (Ulep is not None and alpha == f1) else 0.0,
                    )
                )
        else:
            i_daughter = pdg.get_HNL_index(nu_daughter)
            self.daughter_states.append(
                dict(
                    c=self.Cih,
                    d=self.Dih,
                    s=self.Sih,
                    t=self.Tih,
                    cc_lnc=Ulep[f1, i_parent] * Ulep[f2, i_daughter] if Ulep is not None else 0.0,
                    cc_lnv=Ulep[f2, i_parent] * Ulep[f1, i_daughter] if Ulep is not None else 0.0,
                )
            )

        if self.m_parent - self.m_daughter - self.mm - self.mp < 0:
            logger.error(f"Error! Final states are above the mass of parent particle: mass excess = {self.m_parent - self.m_daughter - self.mm - self.mp}.")
            raise ValueError("Energy not conserved.")

        # Is the mediator on shell?
        self.vector_on_shell = (
            (TheoryModel.mzprime is not None) and (self.m_parent - self.m_daughter > TheoryModel.mzprime) and (TheoryModel.mzprime > self.mm + self.mp)
        )
        self.vector_off_shell = not self.vector_on_shell

        self.scalar_on_shell = (
            (TheoryModel.mhprime is not None) and (self.m_parent - self.m_daughter > TheoryModel.mhprime) and (TheoryModel.mhprime > self.mm + self.mp)
        )
        self.scalar_off_shell = not self.scalar_on_shell

        # does it have transition magnetic moment?
        self.TMM = TheoryModel.has_TMM

    def vanishes(self):
        """True if the decay rate is identically zero in this model: no diagram has a non-zero coupling."""
        m2 = self.m_parent**2 / 3  # a generic point, away from every pole
        return all(_all_zero(dr._decay_effective_couplings(self, state, m2, m2, m2)) for state in self.daughter_states)

    def SamplePS(
        self,
        NINT=MC.NINT,
        NEVAL=MC.NEVAL,
        NINT_warmup=MC.NINT_warmup,
        NEVAL_warmup=MC.NEVAL_warmup,
        NINT_sample=1,
        NEVAL_sample=10_000,
        savefile_norm=None,
        savefile_dec=None,
        existing_integrator=None,
        return_norm=False,
        return_dec=False,
    ):
        """
        Samples the phase space of the differential decay width in the rest frame of the HNL.

        Returns (unit-hypercube samples, dict of weights). With return_norm and/or
        return_dec it returns [that tuple, integrand normalisation (dict), vegas
        integrator] restricted to the requested extras; the integrator can be passed back
        as existing_integrator to draw more samples without adapting again.
        """
        if self.vector_on_shell and self.scalar_on_shell:
            logger.error("Vector and scalar simultaneously on shell is not implemented.")
            raise NotImplementedError("Feature not implemented.")
        elif (self.vector_off_shell and self.scalar_on_shell) or (self.vector_on_shell and self.scalar_off_shell):
            DIM = 1
        elif self.vector_off_shell and self.scalar_off_shell:
            DIM = 4
        batch_f = integrands.HNLDecay(dim=DIM, dec_case=self)
        if existing_integrator is None:
            # need to define a new integrator
            integ = vg.Integrator(DIM * [[0.0, 1.0]])  # unit hypercube

            if savefile_norm is not None:
                # Save normalization information
                with open(savefile_norm, "w") as f:
                    json.dump(batch_f.norm, f)
            # run the integrator
            MC.run_vegas(batch_f, integ, adapt_to_errors=True, NINT=NINT, NEVAL=NEVAL, NINT_warmup=NINT_warmup, NEVAL_warmup=NEVAL_warmup, savestr=savefile_dec)
            logger.debug("Main VEGAS run completed for decay sampler.")
            # Run one more time without adaptation to fix integration points to sample
            # Save the resulting integrator to a pickle file
            existing_integrator = integ
        existing_integrator(batch_f, adapt=False, nitn=NINT_sample, neval=NEVAL_sample)
        return _with_extras(MC.get_samples(existing_integrator, batch_f), batch_f.norm, existing_integrator, return_norm, return_dec)

    def total_width(
        self,
        NINT=MC.NINT,
        NEVAL=MC.NEVAL,
        NINT_warmup=MC.NINT_warmup,
        NEVAL_warmup=MC.NEVAL_warmup,
        savefile_norm=None,
        savefile_dec=None,
        return_norm=False,
        return_dec=False,
    ):
        """
        Width of this decay channel in GeV.

        Analytic when a mediator is on shell; a vegas integral of the three-body rate
        otherwise. With return_norm and/or return_dec it returns [width, integrand
        normalisation (dict), vegas integrator] restricted to the requested extras. The
        integrator is the adapted four-dimensional one, which SamplePS accepts as
        existing_integrator; both extras are None for the analytic cases.
        """
        norm, integ = None, None
        if self.vector_on_shell and self.scalar_on_shell:
            logger.error("Vector and scalar simultaneously on shell is not implemented.")
            raise NotImplementedError("Feature not implemented.")
        elif self.vector_on_shell and self.scalar_off_shell:
            width = dr.gamma_Ni_to_Nj_V(vertex_ij=self.Dih, mi=self.m_parent, mj=self.m_daughter, mV=self.mzprime, HNLtype=self.HNLtype)
        elif self.vector_off_shell and self.scalar_on_shell:
            width = dr.gamma_Ni_to_Nj_S(vertex_ij=self.Sih, mi=self.m_parent, mj=self.m_daughter, mS=self.mhprime, HNLtype=self.HNLtype)
        elif self.vector_off_shell and self.scalar_off_shell:
            # We need to integrate the differential decay rate
            batch_f = integrands.HNLDecay(dim=4, dec_case=self)
            norm = batch_f.norm

            integ = vg.Integrator(4 * [[0.0, 1.0]])  # unit hypercube
            if savefile_norm is not None:
                # Save normalization information
                with open(savefile_norm, "w") as f:
                    json.dump(batch_f.norm, f)
            # run the integrator
            integrals = MC.run_vegas(batch_f, integ, adapt_to_errors=True, NINT=NINT, NEVAL=NEVAL, NINT_warmup=NINT_warmup, NEVAL_warmup=NEVAL_warmup)
            logger.debug("Main VEGAS run completed for decay total width calculation.")
            width = integrals["diff_decay_rate_0"].mean * batch_f.norm["diff_decay_rate_0"]
        return _with_extras(width, norm, integ, return_norm, return_dec)

    def differential_width(self, momenta):
        PN_LAB, Plepminus_LAB, Plepplus_LAB, Pnu_LAB = momenta
        if self.conjugate:
            # the expressions below are those of the CP-conjugate decay, with the leptons exchanged
            Plepminus_LAB, Plepplus_LAB = Plepplus_LAB, Plepminus_LAB
        # Calculate kinematics of HNL
        CosThetaPNLab = Cfv.get_cosTheta(PN_LAB)
        PhiPNLab = np.arctan2(PN_LAB.T[2], PN_LAB.T[1])
        pN_LAB = np.sqrt(PN_LAB.T[0] ** 2 - self.m_parent**2)
        if self.vector_on_shell and self.scalar_on_shell:
            logger.error("Vector and scalar simultaneously on shell is not implemented.")
            raise NotImplementedError("Feature not implemented.")
        elif self.vector_on_shell and self.scalar_off_shell:
            # The polarized two-body rates in decay_rates.py take the cosine of the DAUGHTER
            # NEUTRINO with the parent's direction of flight (the boson is back to back).
            # Boost the daughter to the HNL rest frame
            Pnu_CM = Cfv.T(Pnu_LAB, -pN_LAB / PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
            PS = Cfv.get_cosTheta(Pnu_CM)
            return dr.diff_gamma_Ni_to_Nj_V(
                cost=PS, vertex_ij=self.Dih, mi=self.m_parent, mj=self.m_daughter, mV=self.mzprime, HNLtype=self.HNLtype, h=self.h_parent
            ) * dr.gamma_V_to_ell_ell(vertex=self.TheoryModel.deV, mV=self.mzprime, m_ell=self.mm)
        elif self.vector_off_shell and self.scalar_on_shell:
            # Cosine of the daughter neutrino in the HNL rest frame (see the vector branch)
            Pnu_CM = Cfv.T(Pnu_LAB, -pN_LAB / PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
            PS = Cfv.get_cosTheta(Pnu_CM)
            return dr.diff_gamma_Ni_to_Nj_S(
                cost=PS, vertex_ij=self.Sih, mi=self.m_parent, mj=self.m_daughter, mS=self.mhprime, HNLtype=self.HNLtype, h=self.h_parent
            ) * dr.gamma_S_to_ell_ell(vertex=self.Ds, mS=self.mhprime, m_ell=self.mm)
        elif self.vector_off_shell and self.scalar_off_shell:
            # Ni (k1) --> ell-(k2)  ell+(k3)  Nj(k4)

            # t = m23^2
            t = self.mm**2 + self.mp**2 + 2.0 * Cfv.dot4(Plepminus_LAB, Plepplus_LAB)

            # u = m24^2
            u = self.mm**2 + self.m_daughter**2 + 2.0 * Cfv.dot4(Plepminus_LAB, Pnu_LAB)

            # c3 = cosine of polar angle of k3
            # Boost ell+ to HNL rest frame
            Plepplus_CM = Cfv.T(Plepplus_LAB, -pN_LAB / PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
            c3 = Cfv.get_cosTheta(Plepplus_CM)

            # phi34 = azimuth of k4 about the k3 AXIS, measured from the plane containing
            # the z axis (the HNL direction of flight) and k3. This is the angle the
            # generator samples and the matrix element is written in:
            # phase_space.three_body_decay builds k4 with k3 along z at (theta34, phi34)
            # and only then rotates by (theta3, phi3). It is NOT the difference of the two
            # azimuths about z, which is what this used to compute -- that left the
            # returned rate off by up to a factor ~6 point by point, even with t and u
            # right. Projecting k4 onto the unit vectors of increasing theta3 and phi3
            # gives the correct angle; tests/test_decays.py closes the loop against the
            # generator's own integrand.
            # Boost Nj to HNL rest frame
            Pnu_CM = Cfv.T(Pnu_LAB, -pN_LAB / PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
            sin3 = np.sqrt(np.clip(1.0 - c3**2, 0.0, None))
            phi3 = np.arctan2(Plepplus_CM.T[2], Plepplus_CM.T[1])
            k4_along_theta3 = c3 * (Pnu_CM.T[1] * np.cos(phi3) + Pnu_CM.T[2] * np.sin(phi3)) - sin3 * Pnu_CM.T[3]
            k4_along_phi3 = -Pnu_CM.T[1] * np.sin(phi3) + Pnu_CM.T[2] * np.cos(phi3)
            phi34 = np.arctan2(k4_along_phi3, k4_along_theta3)

            m1 = self.m_parent
            m2 = self.mm
            m3 = self.mp
            m4 = self.m_daughter
            masses = np.array([m1, m2, m3, m4])

            v = np.sum(masses**2) - u - t

            return dr.diff_gamma_Ni_to_Nj_ell_ell([t, u, v, c3, phi34], self)


class FermionSinglePhotonDecay:
    def __init__(self, nu_parent, nu_daughter, TheoryModel, h_parent=-1):

        self.TheoryModel = TheoryModel
        self.HNLtype = TheoryModel.HNLtype
        self.h_parent = h_parent

        self.nu_parent = nu_parent
        self.nu_daughter = nu_daughter
        self.secondaries = [pdg.photon]

        # mass of the HNLs
        if nu_daughter == pdg.neutrino4:
            self.m_daughter = TheoryModel.m4
        elif nu_daughter == pdg.neutrino5:
            self.m_daughter = TheoryModel.m5
        elif nu_daughter == pdg.neutrino6:
            self.m_daughter = TheoryModel.m6
        else:
            self.m_daughter = 0.0

        if nu_parent == pdg.neutrino4:
            self.m_parent = TheoryModel.m4
        elif nu_parent == pdg.neutrino5:
            self.m_parent = TheoryModel.m5
        elif nu_parent == pdg.neutrino6:
            self.m_parent = TheoryModel.m6
        else:
            self.m_parent = 0.0

        # transition magnetic moment parameter
        if nu_daughter == pdg.nulight:
            # |T| = sqrt(|T_ei|^2 + |T_mui|^2 + |T_taui|^2)
            self.Tih = np.sqrt(np.sum(np.abs(self.TheoryModel.t_aj[const.inds_active, pdg.get_HNL_index(nu_parent)]) ** 2))
            self.m_daughter = 0.0
        else:
            self.Tih = self.TheoryModel.t_aj[pdg.get_HNL_index(nu_daughter), pdg.get_HNL_index(nu_parent)]

    def vanishes(self):
        """True if the decay rate is identically zero in this model: no transition magnetic moment."""
        return bool(np.all(self.Tih == 0))

    def SamplePS(
        self,
        NINT=MC.NINT,
        NEVAL=MC.NEVAL,
        NINT_warmup=MC.NINT_warmup,
        NEVAL_warmup=MC.NEVAL_warmup,
        NINT_sample=1,
        NEVAL_sample=10_000,
        savefile_norm=None,
        savefile_dec=None,
        existing_integrator=None,
        return_norm=False,
        return_dec=False,
    ):
        """
        Samples the phase space of the differential decay width in the rest frame of the HNL.

        Returns (unit-hypercube samples, dict of weights). With return_norm and/or
        return_dec it returns [that tuple, integrand normalisation (dict), vegas
        integrator] restricted to the requested extras; the integrator can be passed back
        as existing_integrator to draw more samples without adapting again.
        """
        DIM = 1
        batch_f = integrands.HNLDecay(dim=DIM, dec_case=self)
        if existing_integrator is None:
            # need to define a new integrator
            integ = vg.Integrator(DIM * [[0.0, 1.0]])  # unit hypercube

            if savefile_norm is not None:
                # Save normalization information
                with open(savefile_norm, "w") as f:
                    json.dump(batch_f.norm, f)
            # run the integrator
            MC.run_vegas(batch_f, integ, adapt_to_errors=True, NINT=NINT, NEVAL=NEVAL, NINT_warmup=NINT_warmup, NEVAL_warmup=NEVAL_warmup)
            logger.debug("Main VEGAS run completed for decay sampler.")
            # Run one more time without adaptation to fix integration points to sample
            # Save the resulting integrator to a pickle file
            integ(batch_f, adapt=False, nitn=NINT_sample, neval=NEVAL_sample, saveall=savefile_dec)
            existing_integrator = integ
        return _with_extras(MC.get_samples(existing_integrator, batch_f), batch_f.norm, existing_integrator, return_norm, return_dec)

    def total_width(self, return_norm=False, return_dec=False):
        """Analytic width in GeV. The extras exist for symmetry with FermionDileptonDecay and are both None."""
        width = dr.gamma_Ni_to_Nj_gamma(vertex_ij=self.Tih, mi=self.m_parent, mj=self.m_daughter, HNLtype=self.HNLtype)
        return _with_extras(width, None, None, return_norm, return_dec)

    def differential_width(self, momenta):
        PN_LAB, Pgamma_LAB = momenta
        # Calculate kinematics of HNL
        CosThetaPNLab = Cfv.get_cosTheta(PN_LAB)
        PhiPNLab = np.arctan2(PN_LAB.T[2], PN_LAB.T[1])
        pN_LAB = np.sqrt(PN_LAB.T[0] ** 2 - self.m_parent**2)
        # Boost gamma to the HNL rest frame
        Pgamma_CM = Cfv.T(Pgamma_LAB, -pN_LAB / PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
        # PN_CM = Cfv.T(PN_LAB, -pN_LAB/PN_LAB.T[0], np.arccos(CosThetaPNLab), PhiPNLab)
        # decay_rates.diff_gamma_Ni_to_Nj_gamma takes the cosine of the DAUGHTER NEUTRINO,
        # which is back to back with the photon in the HNL rest frame.
        PS = -Cfv.get_cosTheta(Pgamma_CM)
        return dr.diff_gamma_Ni_to_Nj_gamma(cost=PS, vertex_ij=self.Tih, mi=self.m_parent, mj=self.m_daughter, HNLtype=self.HNLtype, h=self.h_parent)


def find_calculable_diagrams(bsm_model):
    """
    Args:
        bsm_model (DarkNews.model.Model): main BSM model class of DarkNews

    Returns:
        list: with all non-zero upscattering diagrams to be computed in this model.
    """

    calculable_diagrams = []
    calculable_diagrams.append("NC_SQR")
    if bsm_model.has_vector_coupling:
        calculable_diagrams.append("KinMix_SQR")
        calculable_diagrams.append("KinMix_NC_inter")
    if bsm_model.has_TMM:
        calculable_diagrams.append("TMM_SQR")
        calculable_diagrams.append("TMM_NC_inter")
        if bsm_model.has_vector_coupling:
            calculable_diagrams.append("TMM_KinMix_inter")
    if bsm_model.has_scalar_coupling:
        calculable_diagrams.append("Scalar_SQR")
        calculable_diagrams.append("Scalar_NC_inter")
        if bsm_model.has_vector_coupling:
            calculable_diagrams.append("Scalar_KinMix_inter")
        if bsm_model.has_TMM:
            calculable_diagrams.append("Scalar_TMM_inter")
    return calculable_diagrams
