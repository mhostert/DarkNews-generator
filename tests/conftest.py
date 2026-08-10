import numpy as np
import pytest

import DarkNews as dn
from DarkNews import const
from DarkNews.GenLauncher import GenLauncher

# Statistics for the physics regression fixtures. neval=100 gives a ~10% (1 sigma)
# seed-to-seed spread, which is why the reference values used to be machine-specific;
# at 1e4 the spread drops to ~0.5%, so a few-percent tolerance is meaningful.
NEVAL_REGRESSION = 10_000
NINT_REGRESSION = 10

MODEL_KWARGS = {"HNLtype": "dirac", "UD4": 1.0, "alphaD": 0.25, "Umu4": np.sqrt(9e-7), "epsilon": np.sqrt(2e-10 / const.alphaQED)}

GENERIC_MODEL_KWARGS = {"HNLtype": "dirac", "deV": 1, "duV": 1, "ddV": 1, "d_mu4": 1, "d_mu5": 1, "d_mu6": 1, "d_45": 1, "d_56": 1, "d_46": 1}

MOST_GENERIC_MODEL_KWARGS = {
    "HNLtype": "majorana",
    # Turn on all lepton couplings
    "deV": 1e-3,
    "duV": 1e-3,
    "ddV": 1e-3,
    "deA": 1e-3,
    "duA": 1e-3,
    "ddA": 1e-3,
    "deS": 1e-3,
    "duS": 1e-3,
    "ddS": 1e-3,
    "ceV": 1e-3,
    "cuV": 1e-3,
    "cdV": 1e-3,
    "ceA": 1e-3,
    "cuA": 1e-3,
    "cdA": 1e-3,
    # all neutral lepton couplings
    "c_mu4": 1e-3,
    "c_mu5": 1e-3,
    "c_mu6": 1e-3,
    "d_mu4": 1e-3,
    "d_mu5": 1e-3,
    "d_mu6": 1e-3,
    "s_mu4": 1e-3,
    "s_mu5": 1e-3,
    "s_mu6": 1e-3,
    "d_45": 1,
    "d_56": 1,
    "d_46": 1,
    "c_45": 1,
    "c_56": 1,
    "c_46": 1,
    "s_45": 1,
    "s_56": 1,
    "s_46": 1,
    "mu_tr_mu4": 2e-8,
    "mu_tr_mu5": 2e-8,
    "mu_tr_mu6": 2e-8,
    "mu_tr_45": 2,
    "mu_tr_56": 2,
    "mu_tr_46": 2,
}


@pytest.fixture(scope="session")
def gen_simplest_benchmarks():
    np.random.seed(42)
    gen = GenLauncher(
        mzprime=0.03,
        m4=0.420,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        HNLtype="dirac",
        UD4=1.0,
        alphaD=0.25,
        Umu4=np.sqrt(9e-7),
        epsilon=np.sqrt(2e-10 / const.alphaQED),
    )
    df_light = gen.run()

    gen = GenLauncher(
        mzprime=1.25,
        m4=0.150,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        HNLtype="dirac",
        UD4=1.0,
        alphaD=0.25,
        Umu4=np.sqrt(9e-7),
        epsilon=np.sqrt(2e-10 / const.alphaQED),
    )
    df_heavy = gen.run()

    gen = GenLauncher(
        mu_tr_mu4=2e-6,
        m4=0.150,
        epsilon=0.0,
        gD=0.0,
        Umu4=0.0,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
    )
    df_TMM = gen.run()

    return df_light, df_heavy, df_TMM


# generate a specific set of events to be tested in a session
@pytest.fixture(scope="session")
def SM_gen():
    gen = GenLauncher(
        gD=0.0,
        Umu4=1e-3,
        epsilon=0.0,
        m4=0.01,
        loglevel="ERROR",
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        seed=42,
    )
    return gen.run()


@pytest.fixture(scope="session")
def portal_vs_simplified():

    gen_1 = GenLauncher(
        experiment="miniboone_fhc",
        seed=42,
        loglevel="ERROR",
        HNLtype="majorana",
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        m5=0.15,
        m4=0.1,
        mzprime=1.25,
        d_mu5=1e-3,
        d_45=1 / 2,
        dprotonV=3.4e-4 * const.eQED,
        deV=3.4e-4 * const.eQED,
    )
    gen_2 = GenLauncher(
        experiment="miniboone_fhc",
        seed=42,
        loglevel="ERROR",
        HNLtype="majorana",
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        m5=0.15,
        m4=0.1,
        mzprime=1.25,
        UD4=1 / np.sqrt(2),
        UD5=1 / np.sqrt(2),
        Umu5=1e-3,
        Umu4=1e-3,
        gD=1,
        epsilon=3.4e-4,
    )

    return gen_1.run(), gen_2.run()


@pytest.fixture(scope="session")
def light_DP_gen_all_outputs():
    gen = GenLauncher(
        mzprime=0.03,
        m4=0.430,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        parquet=dn.HAS_PYARROW,
        numpy=True,
        # hepevt is written through pyhepmc's WriterHEPEVT; only hepevt_legacy
        # is written natively and so is always available.
        hepevt=dn.HAS_PYHEPMC3,
        hepevt_legacy=True,
        hepmc2=dn.HAS_PYHEPMC3,
        hepmc3=dn.HAS_PYHEPMC3,
        **MODEL_KWARGS,
    )
    return gen.run()


@pytest.fixture(scope="session")
def light_DP_gen_all_outputs_sparse():
    gen = GenLauncher(
        mzprime=0.03,
        m4=0.425,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        parquet=dn.HAS_PYARROW,
        numpy=True,
        # hepevt is written through pyhepmc's WriterHEPEVT; only hepevt_legacy
        # is written natively and so is always available.
        hepevt=dn.HAS_PYHEPMC3,
        hepevt_legacy=True,
        hepmc2=dn.HAS_PYHEPMC3,
        hepmc3=dn.HAS_PYHEPMC3,
        sparse=4,
        print_to_float32=True,
        **MODEL_KWARGS,
    )
    return gen.run()


@pytest.fixture(scope="session")
def gen_other_final_states():
    gen = GenLauncher(
        mzprime=0.3,
        m4=0.5,
        decay_product="mu+mu-",
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_light = gen.run()

    gen = GenLauncher(
        mzprime=1.25,
        m4=0.5,
        decay_product="mu+mu-",
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_heavy = gen.run()

    gen = GenLauncher(
        mu_tr_mu4=2e-6,
        m4=0.5,
        epsilon=0.0,
        gD=0.0,
        decay_product="mu+mu-",
        Umu4=0.0,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        HNLtype="dirac",
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
    )
    df_TMM_mumu = gen.run()

    gen = GenLauncher(
        mu_tr_mu4=2e-6,
        m4=0.5,
        epsilon=0.0,
        gD=0.0,
        decay_product="photon",
        Umu4=0.0,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        HNLtype="dirac",
        experiment="miniboone_fhc",
        loglevel="ERROR",
        seed=42,
    )
    df_TMM_photon = gen.run()

    return df_light, df_heavy, df_TMM_mumu, df_TMM_photon


@pytest.fixture(scope="session")
def gen_most_generic_model():
    light_gen = GenLauncher(
        mzprime=1.25,
        mhprime=0.06,
        m4=0.100,
        m5=0.200,
        m6=0.300,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        include_nelastic=True,
        loglevel="ERROR",
        seed=42,
        pandas=False,
        **MOST_GENERIC_MODEL_KWARGS,
    )
    heavy_gen = GenLauncher(
        mzprime=1.0,
        mhprime=2.0,
        m4=0.100,
        m5=0.200,
        m6=0.300,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc",
        include_nelastic=True,
        loglevel="ERROR",
        seed=42,
        pandas=False,
        **MOST_GENERIC_MODEL_KWARGS,
    )

    photon_gen = GenLauncher(
        mzprime=1.0,
        mhprime=2.0,
        m4=0.100,
        m5=0.200,
        m6=0.300,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        decay_product="photon",
        experiment="miniboone_fhc",
        include_nelastic=True,
        loglevel="ERROR",
        seed=42,
        pandas=False,
        **MOST_GENERIC_MODEL_KWARGS,
    )

    return light_gen.run(), heavy_gen.run(), photon_gen.run()


@pytest.fixture(scope="session")
def gen_dirt_cases():
    gen = GenLauncher(
        mzprime=1.25,
        m4=0.5,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="sbnd_dirt",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_1 = gen.run()

    gen = GenLauncher(
        mzprime=1.25,
        m4=0.5,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="microboone_dirt",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_2 = gen.run()

    gen = GenLauncher(
        mzprime=1.25,
        m4=0.5,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="icarus_dirt",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_3 = gen.run()

    gen = GenLauncher(
        mzprime=1.25,
        m4=0.5,
        neval=NEVAL_REGRESSION,
        nint=NINT_REGRESSION,
        neval_warmup=NEVAL_REGRESSION,
        nint_warmup=NINT_REGRESSION,
        experiment="miniboone_fhc_dirt",
        loglevel="ERROR",
        seed=42,
        **MODEL_KWARGS,
    )
    df_4 = gen.run()

    return df_1, df_2, df_3, df_4
