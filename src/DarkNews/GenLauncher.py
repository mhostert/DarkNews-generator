import itertools
import logging
import os
from collections import Counter
from pathlib import Path

import numpy as np
from particle import literals as lp

import DarkNews as dn
from DarkNews import configure_loggers
from DarkNews.AssignmentParser import AssignmentParser

logger = logging.getLogger("logger.DarkNews")
prettyprinter = logging.getLogger("prettyprinter.DarkNews")


# Scattering regimes DarkNews can compute. Validated up front so a typo fails here with a
# clear message instead of surfacing later as a missing attribute inside processes.py.
VALID_SCATTERING_REGIMES = ("coherent", "p-el", "n-el", "DIS")

# mass of the charged lepton of each dilepton final state (looked up when needed, after DarkNews is imported)
_DILEPTON_MASSES = {"e+e-": lambda: dn.const.m_e, "mu+mu-": lambda: dn.const.m_mu}

GENERATOR_ARGS = [
    # scope
    "decay_product",
    "experiment",
    "nopelastic",
    "nocoh",
    "include_nelastic",
    "scattering_regimes",
    "dis_pdf",
    "noHC",
    "noHF",
    "nu_flavors",
    "sample_geometry",
    "make_summary_plots",
    "enforce_prompt",
    #
    # generator
    "loglevel",
    "verbose",
    "logfile",
    "neval",
    "nint",
    "neval_warmup",
    "nint_warmup",
    "seed",
    #
    # output
    "pandas",
    "parquet",
    "numpy",
    "hepevt",
    "hepevt_legacy",
    "hepmc2",
    "hepmc3",
    "hep_unweight",
    "unweighted_hep_events",
    "sparse",
    "print_to_float32",
    "path",
]

COMMON_MODEL_ARGS = [
    "name",
    "m4",
    "m5",
    "m6",
    "mzprime",
    "mhprime",
    "HNLtype",
    "mu_tr_e4",
    "mu_tr_e5",
    "mu_tr_e6",
    "mu_tr_mu4",
    "mu_tr_mu5",
    "mu_tr_mu6",
    "mu_tr_tau4",
    "mu_tr_tau5",
    "mu_tr_tau6",
    "mu_tr_44",
    "mu_tr_45",
    "mu_tr_46",
    "mu_tr_55",
    "mu_tr_56",
    "s_e4",
    "s_e5",
    "s_e6",
    "s_mu4",
    "s_mu5",
    "s_mu6",
    "s_tau4",
    "s_tau5",
    "s_tau6",
    "s_44",
    "s_45",
    "s_46",
    "s_55",
    "s_56",
    "s_66",
]

THREE_PORTAL_ARGS = [
    "gD",
    "epsilon",
    "epsilonZ",
    "alphaD",
    "epsilon2",
    "chi",
    "alpha_epsilon2",
    "theta",
    "Ue4",
    "Ue5",
    "Ue6",
    "Umu4",
    "Umu5",
    "Umu6",
    "Utau4",
    "Utau5",
    "Utau6",
    "UD4",
    "UD5",
    "UD6",
]

GENERIC_MODEL_ARGS = [
    "c_e4",
    "c_e5",
    "c_e6",
    "c_mu4",
    "c_mu5",
    "c_mu6",
    "c_tau4",
    "c_tau5",
    "c_tau6",
    "c_44",
    "c_45",
    "c_46",
    "c_55",
    "c_56",
    "c_66",
    "d_e4",
    "d_e5",
    "d_e6",
    "d_mu4",
    "d_mu5",
    "d_mu6",
    "d_tau4",
    "d_tau5",
    "d_tau6",
    "d_44",
    "d_45",
    "d_46",
    "d_55",
    "d_56",
    "d_66",
    "ceV",
    "ceA",
    "cuV",
    "cuA",
    "cdV",
    "cdA",
    "deV",
    "deA",
    "duV",
    "duA",
    "ddV",
    "ddA",
    "deS",
    "deP",
    "dmuS",
    "dmuP",
    "duS",
    "duP",
    "ddS",
    "ddP",
    "cprotonV",
    "cneutronV",
    "cprotonA",
    "cneutronA",
    "dprotonV",
    "dneutronV",
    "dprotonA",
    "dneutronA",
    "dprotonS",
    "dneutronS",
    "dprotonP",
    "dneutronP",
]


class GenLauncher:
    banner = r"""
   ______           _        _   _
   |  _  \         | |      | \ | |
   | | | |__ _ _ __| | __   |  \| | _____      _____
   | | | / _  | ___| |/ /   | .   |/ _ \ \ /\ / / __|
   | |/ / (_| | |  |   <    | |\  |  __/\ V  V /\__ \
   |___/ \__,_|_|  |_|\_\   \_| \_/\___| \_/\_/ |___/
   """

    # handle parameters that can assume only certain values
    _choices = {
        "HNLtype": ["dirac", "majorana"],
        "decay_product": ["e+e-", "mu+mu-", "photon"],
        "nu_flavors": ["nu_e", "nu_mu", "nu_tau", "nu_e_bar", "nu_mu_bar", "nu_tau_bar"],
        "sparse": [0, 1, 2, 3, 4],
    }

    def __init__(self, param_file=None, **kwargs):
        """GenLauncher launches the generator with user-defined model parameters, experimental configs, and generation settings.

            It instantiates an object to that can run the generator for the user-defined settings.
            There are different ways to accomplish this:
                - file: read the file in input, parsing it looking for the different variables' values;
                - other arguments: variables' values.
            If a variable is not provided, it sets the default.
            at the end it looks inside the kwargs (so kwargs overwrite file definitions).

        Args:
            param_file (str, optional): path to model file. Defaults to None, which uses the parameters set at run-time.
            **kwargs: list of user-defined parameters

        Raises:
            AttributeError: when unused parameters are specified (raise only a
                warning if unused parameters are specified within the model file).
            FileNotFoundError: when param_file is specified, but the path is invalid.
            ValueError: when model, experiment, or generation parameters are not well defined.
        """

        # Scope parameters
        self.name = None
        self.nu_flavors = ["nu_mu"]
        self.decay_product = "e+e-"
        self.experiment = "miniboone_fhc"
        self.nopelastic = False
        self.include_nelastic = False
        self.nocoh = False
        # Which scattering regimes to generate, among VALID_SCATTERING_REGIMES. This is the preferred
        # way to choose them, and the list is used as given. If it is None, the regimes follow the
        # older switches: coherent unless nocoh, p-el unless nopelastic, and n-el only with
        # include_nelastic. "DIS" is opt-in because it needs a PDF set, which DarkNews does not bundle.
        self.scattering_regimes = None
        # PDF set for the DIS regime: either a DarkNews.pdf.PDFSet or a set name to
        # hand to DarkNews.pdf.mkPDF. Required when "DIS" is requested, e.g.
        # GenLauncher(..., scattering_regimes=["DIS"], dis_pdf="CT18NNLO").
        self.dis_pdf = None
        self.noHC = False
        self.noHF = False
        self.sample_geometry = False
        self.make_summary_plots = False
        self.enforce_prompt = False

        # Generator parameters
        self.loglevel = kwargs.get("loglevel", "INFO")
        self.verbose = kwargs.get("verbose", False)
        self.logfile = kwargs.get("logfile", None)
        self.neval = int(1e4)
        self.nint = 20
        self.neval_warmup = int(1e3)
        self.nint_warmup = 10
        self.seed = None

        # Output parameters
        self.pandas = True
        self.parquet = False
        self.numpy = False
        self.hepevt = False
        self.hepevt_legacy = False
        self.hepmc2 = False
        self.hepmc3 = False
        self.hep_unweight = False
        self.unweighted_hep_events = 100
        self.sparse = 0
        self.print_to_float32 = False
        self.path = "."

        ####################################################
        # Set up loggers --- log parameters set above ahead of all others
        configure_loggers(
            loglevel=self.loglevel,
            verbose=self.verbose,
            logfile=self.logfile,
        )
        prettyprinter.info(self.banner)

        ####################################################
        # Loading parameters

        # the argument dictionaries (will contain valid arguments extracted from **kwargs)

        # load file if not None
        if param_file is not None:
            self._load_file(param_file, kwargs)

        self.model_args_dict = {}
        self._determine_model(kwargs)

        # load constructor parameters
        self._load_parameters(raise_errors=True, **kwargs)

        if self.parquet and not dn.HAS_PYARROW:
            logger.error("Error: pyarrow is not installed.")
            raise ModuleNotFoundError("pyarrow is not installed.")

        if (self.hepmc2 or self.hepmc3 or self.hepevt) and not dn.HAS_PYHEPMC3:
            logger.error("Error: pyhepmc is not installed.")
            raise ModuleNotFoundError("pyhepmc is not installed.")

        ####################################################
        # Choose the model to be used in this generation
        self.bsm_model = self._model_class(**self.model_args_dict)

        ####################################################
        # Choose experiment and scope of simulation
        self.experiment = dn.detector.Detector(self.experiment)

        ####################################################
        # MC evaluations and iterations
        dn.MC.NEVAL_warmup = self.neval_warmup
        dn.MC.NINT_warmup = self.nint_warmup
        dn.MC.NEVAL = self.neval
        dn.MC.NINT = self.nint

        # random number generator to be used by vegas
        if self.seed is not None:
            np.random.seed(self.seed)
            self.rng = np.random.default_rng(self.seed).random
        else:
            self.rng = np.random.random  # defaults to vegas' default

        # get the initial projectiles
        self.projectiles = [getattr(lp, nu) for nu in self.nu_flavors]

        # decide which helicities to use
        self.helicities = []
        if not self.noHC:
            self.helicities.append("conserving")
        if not self.noHF:
            self.helicities.append("flipping")

        ####################################################
        # Default data path based on model and experimental definitioons

        # set the path of the experiment name (needed in the case of custom experiment path)
        # it uses the name of the detector object
        _exp_path_part = os.path.basename(str(self.experiment)).rsplit(".", maxsplit=1)[0]

        _boson_string = ""
        # append vector mediator mass
        if self.bsm_model.mzprime is not None:
            _boson_string += f"mzprime_{self.bsm_model.mzprime:.4g}_"
        # append scalar mediator mass
        if self.bsm_model.mhprime is not None:
            _boson_string += f"mhprime_{self.bsm_model.mhprime:.4g}_"
        # append all transition magnetic moments
        _TMMs = [f"{x}_{getattr(self.bsm_model, x):.4g}_" for x in self.bsm_model.__dict__.keys() if ("mu_tr_" in x and getattr(self.bsm_model, x) != 0)]
        if len(_TMMs) > 0:
            _boson_string += "".join(_TMMs)

        # HNL masses
        _mass_strings = [f"{m}_{getattr(self.bsm_model, m)}_" for m in ["m6", "m5", "m4"] if getattr(self.bsm_model, m) is not None]
        _top_path = f"{''.join(_mass_strings)}{_boson_string}{self.bsm_model.HNLtype}"

        # if path name is too long, replace by current asci time
        if len(_top_path) > 200:
            import time

            _top_path = time.asctime().replace(" ", "_")

        # final path
        self.data_path = Path(f"{self.path}/data/{_exp_path_part}/3plus{len(_mass_strings)}/{_top_path}/")

        ####################################################
        # Determine scope of upscattering given the heavy nu spectrum
        # 3+1
        if len(_mass_strings) == 1:
            self.upscattered_nus = [dn.pdg.neutrino4]
            self.outgoing_nus = [dn.pdg.nulight]
        # 3+2
        elif len(_mass_strings) == 2:
            # FIXING 3+2 process chain to be nualpha --> N5 --> N4
            self.upscattered_nus = [dn.pdg.neutrino5]
            self.outgoing_nus = [dn.pdg.neutrino4]
        # 3+3
        elif len(_mass_strings) == 3:
            self.upscattered_nus = [dn.pdg.neutrino4, dn.pdg.neutrino5, dn.pdg.neutrino6]
            self.outgoing_nus = [dn.pdg.nulight, dn.pdg.neutrino4, dn.pdg.neutrino5]
        else:
            logger.error("Error! Mass spectrum not allowed (m4,m5,m6) = ({self.bsm_model.m4:.4g},{self.bsm_model.m5:.4g},{self.bsm_model.m6:.4g}) GeV.")
            raise ValueError("Could not find a heavy neutrino spectrum from user input.")

        ####################################################
        # Miscellaneous checks
        if self.hep_unweight:
            logger.warning(
                f"""
                Unweighted events requested.
                This feature requires a large number of weighted events with respect to the requested number of hep-formatted events.
                Currently: n_unweighted/n_eval = {self.unweighted_hep_events / self.neval * 100}%.
                """
            )

        ####################################################
        # Create all MC cases
        self._create_all_MC_cases()

        # end __init__

    def _determine_model(self, kwargs):
        # Choose what model to initialize
        captured_3portal_args = set(THREE_PORTAL_ARGS).intersection(kwargs.keys())
        captured_generic_args = set(GENERIC_MODEL_ARGS).intersection(kwargs.keys())

        if len(captured_3portal_args) >= 0 and len(captured_generic_args) == 0:
            logger.info("Initializing the three-portal model.")
            self._model_parameters = COMMON_MODEL_ARGS + THREE_PORTAL_ARGS
            self._model_class = dn.model.ThreePortalModel
        elif len(captured_3portal_args) == 0 and len(captured_generic_args) > 0:
            logger.info("Initializing a generic model.")
            self._model_parameters = COMMON_MODEL_ARGS + GENERIC_MODEL_ARGS
            self._model_class = dn.model.GenericHNLModel
        elif len(captured_3portal_args) > 0 and len(captured_generic_args) > 0:
            logger.error(
                f"Generic Model parameters {captured_generic_args} set at the same time as {captured_3portal_args}. Cannot mix generic and three-portal model arguments together."
            )
            raise ValueError("Two types of parameters were found. You cannot mix Generic Model parameters with three-portal Model parameters.")
        else:
            raise ValueError(f"Could not determine what model type to use with kwargs.keys = {kwargs.keys()}")

        self._parameters = GENERATOR_ARGS + self._model_parameters

    def _load_file(self, file, user_input_dict={}):
        logger.info(f"Reading input file: {file}")
        parser = AssignmentParser({})
        try:
            parser.parse_file(file=file, comments="#")
        except FileNotFoundError:
            logger.error(f"Error! File '{file}' not found.")
            raise

        # Used to load parameters directly, but this bypasses determination of model type
        # self._load_parameters(raise_errors=False, **parser.parameters)

        # Update user
        for key in parser.parameters:
            if key in user_input_dict:
                logger.warning(
                    f"""Warning! The keyword argument '{key} = {user_input_dict[key]}' was passed to GenLauncher
                    but also appears in input file ('{key} = {parser.parameters[key]}').
                    Overridding file with keyword argument.
                    """
                )
                continue
            user_input_dict[key] = parser.parameters[key]

        return user_input_dict

    def _load_parameters(self, raise_errors=True, **kwargs):
        # start from the list of parameters available
        for parameter in self._parameters:
            # take the value from the kwargs, if not provided, go to next parameter
            try:
                value = kwargs.pop(parameter)
            except KeyError:
                continue

            # check the value against the allowed choices. Some parameters (e.g.
            # nu_flavors) are list-valued, so validate each element in that case.
            if parameter in self._choices:
                allowed = self._choices[parameter]
                to_check = value if isinstance(value, (list, tuple)) else [value]
                invalid = [v for v in to_check if v not in allowed]
                if invalid:
                    raise ValueError(f"Parameter '{parameter}', invalid choice: {invalid}, (choose among " + ", ".join([f"{el}" for el in allowed]) + ")")

            # set the parameter
            setattr(self, parameter, value)

            # save the parameters that pertain to the model classes in a dict
            if parameter in self._model_parameters:
                self.model_args_dict[parameter] = value

        # at the end, if kwargs is not empty, that would mean some parameters were unused, i.e. they are spelled wrong or do not exist: raise AttributeError
        if len(kwargs) != 0:
            if raise_errors:
                raise AttributeError("Parameters " + ", ".join(kwargs.keys()) + " were unused. Either not supported or misspelled.")
            else:
                logger.warning("Parameters " + ", ".join(kwargs.keys()) + " will not be used.")

    def _resolve_dis_pdf(self):
        """Turn the user's ``dis_pdf`` into a PDFSet, loading it at most once.

        Accepts either a ready PDFSet or a set name to pass to DarkNews.pdf.mkPDF.
        """
        if self._dis_pdf_resolved is not None:
            return self._dis_pdf_resolved

        from DarkNews import pdf as dn_pdf

        if isinstance(self.dis_pdf, dn_pdf.PDFSet):
            self._dis_pdf_resolved = self.dis_pdf
        else:
            logger.debug(f"Loading PDF set {self.dis_pdf!r} for the DIS regime.")
            self._dis_pdf_resolved = dn_pdf.mkPDF(self.dis_pdf)
        return self._dis_pdf_resolved

    def _skip_reason(self, regime, nuclear_target, scope):
        """Why this (regime, target) pair produces no MC case, or None to keep it.

        Two different kinds of skip live here, and the distinction matters when reading
        a log: some combinations are physically empty (a target with no neutrons cannot
        scatter neutron-elastically; "coherent" on hydrogen IS proton-elastic), while
        others are simply switched off by the user.
        """
        if regime == "n-el" and nuclear_target.N < 1:
            return f"{nuclear_target.name} has no neutrons"
        if regime == "coherent" and not nuclear_target.is_nucleus:
            return f"coherent scattering on {nuclear_target.name} is identical to p-el"
        if regime == "coherent" and scope["NO_COH"]:
            return "coherent disabled by nocoh"
        if regime == "p-el" and scope["NO_PELASTIC"]:
            return "proton-elastic disabled by nopelastic"
        if regime == "n-el" and not scope["INCLUDE_NELASTIC"]:
            return "neutron-elastic not requested (set include_nelastic=True)"
        return None

    def _validate_scope(self, scope):
        """Reject an unusable configuration up front, with an actionable message.

        Every one of these used to be a bare ``raise ValueError`` whose explanation went
        only to the logger, so the exception itself carried nothing.
        """
        required_non_empty = {
            "SCATTERING_REGIMES": f"No scattering regime specified -- pass at least one of {VALID_SCATTERING_REGIMES} via scattering_regimes.",
            "DECAY_PRODUCTS": "No visible decay products specified -- pass at least one final state (e+e-, mu+mu- or photon).",
            "HELICITIES": "No helicity structure allowed -- enable at least one of HC or HF (see noHC / noHF).",
            "FLAVORS": "No projectile neutrino flavors specified -- pass at least one via nu_flavors.",
        }
        for key, message in required_non_empty.items():
            if len(scope[key]) == 0:
                logger.error(message)
                raise ValueError(message)

        unknown_regimes = [r for r in scope["SCATTERING_REGIMES"] if r not in VALID_SCATTERING_REGIMES]
        if unknown_regimes:
            # Previously a typo here sailed through to processes.py, which only logs and
            # then dies later on a missing attribute.
            message = f"Unknown scattering regime(s) {unknown_regimes}; choose from {list(VALID_SCATTERING_REGIMES)}."
            logger.error(message)
            raise ValueError(message)

        if "DIS" in scope["SCATTERING_REGIMES"] and self.dis_pdf is None:
            message = (
                "The DIS regime needs a parton distribution set, but no `dis_pdf` was given. "
                "Pass a set name (e.g. dis_pdf='CT18NNLO') or a DarkNews.pdf.PDFSet. Install a "
                "set once with DarkNews.pdf.install_set('CT18NNLO'); DarkNews does not bundle them."
            )
            logger.error(message)
            raise ValueError(message)

    def _create_all_MC_cases(self, **kwargs):
        """Build one MC_events object per physical combination to be generated.

        The combinations are the Cartesian product of projectile flavor, upscattered HNL,
        outgoing neutrino, decay product, nuclear target, scattering regime and helicity,
        minus the ones that are kinematically or physically empty (see :meth:`_skip_reason`).

        NOTE: the iteration order is load-bearing. Every MC_events shares ``self.rng``, so
        reordering the cases changes which random numbers each one draws and therefore the
        generated events. The order below matches the original nested loops exactly.

        Args:
            **kwargs: overrides for the scope keys listed in ``scope`` below. Unknown keys
                are rejected rather than silently ignored.

        Returns:
            list[DarkNews.MC.MC_events]: one entry per combination to generate.

        Raises:
            ValueError: if the configuration is empty, names an unknown scattering regime,
                requests DIS without a PDF set, or yields no cases at all.
        """
        # An explicit list of regimes is used as given: "n-el" in it needs no include_nelastic. nocoh
        # and nopelastic still remove their regime. The regimes are generated in a fixed order, so
        # that the events do not depend on the order of the list.
        explicit_regimes = self.scattering_regimes is not None
        if explicit_regimes:
            requested = [self.scattering_regimes] if isinstance(self.scattering_regimes, str) else list(self.scattering_regimes)
            regimes = [r for r in VALID_SCATTERING_REGIMES if r in requested] + [r for r in requested if r not in VALID_SCATTERING_REGIMES]
        else:
            regimes = ["coherent", "p-el", "n-el"]

        scope = {
            "NO_COH": self.nocoh,
            "NO_PELASTIC": self.nopelastic,
            "INCLUDE_NELASTIC": self.include_nelastic or explicit_regimes,
            "HELICITIES": self.helicities,
            "FLAVORS": self.projectiles,
            "UPSCATTERED_NUS": self.upscattered_nus,
            "OUTGOING_NUS": self.outgoing_nus,
            "DECAY_PRODUCTS": [self.decay_product],
            "SCATTERING_REGIMES": regimes,
        }

        unknown_keys = sorted(set(kwargs) - set(scope))
        if unknown_keys:
            # scope.update(kwargs) used to accept these silently, so a misspelled key
            # simply had no effect.
            message = f"Unknown argument(s) {unknown_keys} to _create_all_MC_cases; expected {sorted(scope)}."
            logger.error(message)
            raise ValueError(message)
        scope.update(kwargs)

        self._validate_scope(scope)

        logger.debug("Creating instances of MC cases:")
        self._dis_pdf_resolved = None
        self.gen_cases = []
        skipped = Counter()
        vanishing = Counter()

        combinations = itertools.product(
            scope["FLAVORS"],
            scope["UPSCATTERED_NUS"],
            scope["OUTGOING_NUS"],
            scope["DECAY_PRODUCTS"],
            self.experiment.NUCLEAR_TARGETS,
            scope["SCATTERING_REGIMES"],
            scope["HELICITIES"],
        )
        for flavor, nu_upscattered, nu_outgoing, decay_product, nuclear_target, regime, helicity in combinations:
            # the HNL must be heavier than what it decays into
            if abs(nu_outgoing.pdgid) >= abs(nu_upscattered.pdgid):
                continue

            reason = self._skip_reason(regime, nuclear_target, scope)
            if reason is not None:
                skipped[f"{regime} on {nuclear_target.name}: {reason}"] += 1
                continue

            # a decay that is kinematically closed cannot be built
            if decay_product in _DILEPTON_MASSES and nu_upscattered.mass - nu_outgoing.mass <= 2 * _DILEPTON_MASSES[decay_product]():
                vanishing[f"the decay {nu_upscattered.name} --> {nu_outgoing.name} {decay_product} is kinematically closed"] += 1
                continue

            mc_case = dn.MC.MC_events(
                self.experiment,
                bsm_model=self.bsm_model,
                enforce_prompt=self.enforce_prompt,
                sparse=self.sparse,
                rng=self.rng,
                nuclear_target=nuclear_target,
                scattering_regime=regime,
                dis_pdf=self._resolve_dis_pdf() if regime == "DIS" else None,
                nu_projectile=flavor,
                nu_upscattered=nu_upscattered,
                nu_outgoing=nu_outgoing,
                decay_product=decay_product,
                helicity=helicity,
            )
            reason = mc_case.vanishing_reason()
            if reason is not None:
                vanishing[reason] += 1
                continue
            self.gen_cases.append(mc_case)
            logger.debug(f"Created an MC instance of {mc_case.underl_process_name}.")

        for reason, count in skipped.items():
            logger.debug(f"Skipped {count} case(s): {reason}")
        # Channels that were requested but have no events. They are not sampled.
        self.vanishing_cases = dict(vanishing)
        for reason, count in vanishing.items():
            logger.warning(f"Skipping {count} requested channel(s) with a vanishing event rate: {reason}.")

        if not self.gen_cases and vanishing:
            message = "Every requested channel has a vanishing event rate, so there is nothing to generate:\n" + "\n".join(
                f"  - {reason} ({count} channel(s))" for reason, count in vanishing.items()
            )
            logger.error(message)
            raise ValueError(message)

        if not self.gen_cases:
            # Previously this returned an empty list and failed further downstream with a
            # much less informative error.
            message = (
                "No MC cases to generate: every combination of flavor, HNL, target, regime "
                "and helicity was skipped. Check the HNL mass spectrum (the outgoing neutrino "
                "must be lighter than the upscattered one) and the enabled scattering regimes."
            )
            logger.error(message)
            raise ValueError(message)

        return self.gen_cases

    def _scramble_df(self):
        self.df = self.df.sample(frac=1, axis=0).reset_index(drop=True)

    def _drop_zero_weight_samples(self):
        zero_entries = self.df["w_event_rate"] == 0
        if zero_entries.sum() / len(self.df.index) > 0.01:
            logger.warning(
                f"""
                Warning: number of entries with w_event_rate = 0 surpasses 1% of number of samples.
                Found: {zero_entries.sum() / len(self.df.index) * 100:.2f}%.
                Sampling is likely not convering or integrand is too sparse.
                """
            )
        self.df = self.df.drop(self.df[zero_entries].index).reset_index(drop=True)

    def run(self, loglevel=None, verbose=None, logfile=None, overwrite_path=None):
        """
        Run GenLauncher generation of events

        Args:
            loglevel (int, optional): what logging level to use. Can be logging.(DEBUG, INFO, WARNING, or ERROR). Defaults to logging.INFO.

            verbose (bool, optional): If true, keep date and time in the logger format. Defaults to False.

            logfile (str, optional): path to file where to log the output. Defaults to None.

            overwrite_path (str, optional): new path to save the data, it overwrites the default.

        Returns:
            pd.DataFrame: the final pandas dataframe with all the events
        """

        ####################################################
        args = {"loglevel": loglevel, "verbose": verbose, "logfile": logfile}
        for attr in args.keys():
            if args[attr] is not None:
                setattr(self, attr, args[attr])

        ############
        # superseed original logger configuration
        configure_loggers(
            loglevel=self.loglevel,
            verbose=self.verbose,
            logfile=self.logfile,
        )

        ############
        # temporarily overwrite path
        if overwrite_path:
            old_path = self.data_path
            self.data_path = Path(overwrite_path + "/")

        ############
        # create directory tree
        try:
            os.makedirs(self.data_path)
        except OSError:
            logger.warning("Directory tree for this run already exists. Overriding it.")

        ######################################
        # run generator
        logger.debug("Now running the generator for each instance.")
        # Set theory params and run generation of events

        prettyprinter.info("Generating Events using the neutrino-nucleus upscattering engine")

        # Merge the simulation dataframes from each MC case
        self.df = dn.MC.get_merged_MC_output([mc.get_MC_events() for mc in self.gen_cases])

        # A channel that passed the checks on its couplings can still integrate to zero (e.g., a flux
        # that vanishes where the cross section does not). Without events there is nothing to return.
        rates = np.nan_to_num(self.df["w_event_rate"].to_numpy(dtype=float))
        if not np.any(rates > 0):
            message = "The event rate of every generated channel is zero. No events were generated."
            logger.error(message)
            raise RuntimeError(message)

        # scramble events for minimum bias
        self._drop_zero_weight_samples()
        # eliminate events with zero weights. If too many, raise warning.
        self._scramble_df()

        #################################################
        # Save attrs
        self.df.attrs["data_path"] = self.data_path

        prettyprinter.info(
            f"Generation successful\n\nTotal events predicted:\n({np.sum(self.df['w_event_rate']):.3g} +/- {np.sqrt(np.sum(self.df['w_event_rate'] ** 2)):.3g}) events."
        )

        ############################################################################
        # Print events to file
        self.dn_printer = dn.printer.Printer(self.df, print_to_float32=self.print_to_float32, decay_product=self.decay_product, sparse=self.sparse)
        if self.pandas:
            self.dn_printer.print_events_to_pandas()
        if self.parquet:
            self.dn_printer.print_events_to_parquet()
        if self.numpy:
            self.dn_printer.print_events_to_ndarray()
        if self.hepevt_legacy:
            self.dn_printer.print_events_to_hepevt_legacy(hep_unweight=self.hep_unweight, unweighted_hep_events=self.unweighted_hep_events)
        if self.hepmc2:
            self.dn_printer.print_events_to_hepmc2(hep_unweight=self.hep_unweight, unweighted_hep_events=self.unweighted_hep_events)
        if self.hepmc3:
            self.dn_printer.print_events_to_hepmc3(hep_unweight=self.hep_unweight, unweighted_hep_events=self.unweighted_hep_events)
        if self.hepevt:
            self.dn_printer.print_events_to_hepevt(hep_unweight=self.hep_unweight, unweighted_hep_events=self.unweighted_hep_events)

        #############################################################################
        # Make summary plots?
        if self.make_summary_plots:
            logger.info("Making summary plots of the kinematics of the process...")
            try:
                import matplotlib  # noqa: F401  (availability probe before making plots)
            except ImportError:
                logger.warning("Warning! Could not find matplotlib -- stopping the making of summary plots.")
            else:
                self.path_to_summary_plots = Path(self.data_path) / "summary_plots/"
                dn.plot_tools.batch_plot(self.df, self.path_to_summary_plots, title=rf"{self.name}")
                logger.info(f"Plots saved in {self.path_to_summary_plots}.")

        # restore overwritten path
        if overwrite_path:
            self.data_path = old_path

        return self.df
