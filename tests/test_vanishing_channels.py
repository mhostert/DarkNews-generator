#!/usr/bin/env python3
"""Channels with no events (issue #30).

A requested channel whose event rate is identically zero is not sampled: the generator warns and
moves on. If every requested channel vanishes, the generator raises before any integration. The
checks are exact (thresholds, flux, and couplings), so a channel with a small rate is never dropped.
"""

import logging

import numpy as np
import pytest

import DarkNews as dn
from DarkNews.GenLauncher import GenLauncher
from DarkNews.ModelContainer import ModelContainer

QUICK = dict(neval=300, nint=2, neval_warmup=200, nint_warmup=1, experiment="miniboone_fhc", loglevel="ERROR", seed=3)


def _upscattering(model, projectile=dn.pdg.numu, regime="coherent", target="C12"):
    return dn.UpscatteringProcess(
        nu_projectile=projectile,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget(target),
        scattering_regime=regime,
        helicity="conserving",
        TheoryModel=model,
    )


# ---------------------------------------------------------------------------------------
# The processes know when they vanish
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("regime", ["coherent", "p-el", "n-el", "electron"])
def test_upscattering_vanishes_only_without_couplings(regime):
    """vanishes() is True exactly when dsigma/dQ2 is zero everywhere, and is decided without integrating."""
    cases = {
        # projectile flavor with and without mixing
        "mixing": (dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=1e-3, epsilon=1e-3), dn.pdg.numu, False),
        "other flavor": (dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=1e-3, epsilon=1e-3), dn.pdg.nue, True),
        # no kinetic mixing: the Z' does not couple to the target, but the Z still does
        "Z only": (dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=1e-3, epsilon=0.0), dn.pdg.numu, False),
        "nothing": (dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=0.0, epsilon=0.0), dn.pdg.numu, True),
        "dipole": (dn.model.ThreePortalModel(m4=0.2, mu_tr_mu4=1e-6, Umu4=0.0, epsilon=0.0, gD=0.0), dn.pdg.numu, False),
    }
    for name, (model, projectile, expected) in cases.items():
        process = _upscattering(model, projectile, regime, "Ar40")
        assert process.vanishes() is expected, name
        M, Enu = process.target.mass, 2 * process.Ethreshold + 1.0
        s = M**2 + 2 * M * Enu
        Q2 = np.geomspace(1.01 * dn.phase_space.upscattering_Q2min(Enu, 0.2, M), 0.99 * dn.phase_space.upscattering_Q2max(Enu, 0.2, M), 30)
        dsigma = dn.amplitudes.upscattering_dxsec_dQ2([s, -Q2, 2 * M**2 + 0.2**2 - s + Q2], process)
        assert bool(np.all(dsigma == 0)) is expected, name


def test_decays_vanish_only_without_couplings():
    """The same statement for N -> nu l+ l- and N -> nu gamma."""
    with_mixing = dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=1e-3, epsilon=1e-3)
    nothing = dn.model.ThreePortalModel(m4=0.2, mzprime=1.25, Umu4=0.0, epsilon=0.0)
    dipole = dn.model.ThreePortalModel(m4=0.2, mu_tr_mu4=1e-6, Umu4=0.0, epsilon=0.0, gD=0.0)

    def dilepton(model):
        return dn.processes.FermionDileptonDecay(
            nu_parent=model.neutrino4, nu_daughter=dn.pdg.nulight, final_lepton1=dn.pdg.electron, final_lepton2=dn.pdg.electron, TheoryModel=model
        )

    def photon(model):
        return dn.processes.FermionSinglePhotonDecay(nu_parent=model.neutrino4, nu_daughter=dn.pdg.nulight, TheoryModel=model)

    assert not dilepton(with_mixing).vanishes()
    assert dilepton(nothing).vanishes()
    assert not dilepton(dipole).vanishes()  # through the off-shell photon
    assert photon(with_mixing).vanishes() and photon(with_mixing).total_width() == 0
    assert not photon(dipole).vanishes() and photon(dipole).total_width() > 0


# ---------------------------------------------------------------------------------------
# The generator: warn for the channels that vanish, raise if all of them do
# ---------------------------------------------------------------------------------------
def test_vanishing_channels_are_skipped_with_a_warning(tmp_path, caplog):
    """nu_e is requested, but only nu_mu mixes: the nu_e channels are dropped and the rest is generated."""
    with caplog.at_level(logging.WARNING):
        gen = GenLauncher(m4=0.14, mzprime=1.25, nu_flavors=["nu_e", "nu_mu"], path=str(tmp_path), **{**QUICK, "loglevel": "WARNING"})
    only_mu = GenLauncher(m4=0.14, mzprime=1.25, nu_flavors=["nu_mu"], path=str(tmp_path), **QUICK)

    assert len(gen.gen_cases) == len(only_mu.gen_cases) > 0
    assert all(case.nu_projectile == dn.pdg.numu for case in gen.gen_cases)
    assert sum(gen.vanishing_cases.values()) == len(only_mu.gen_cases)
    assert only_mu.vanishing_cases == {}
    warnings = [r.getMessage() for r in caplog.records if "vanishing event rate" in r.getMessage()]
    assert warnings and all("nu(e) --> N4 upscattering" in message for message in warnings)

    df = gen.run()
    rates = df["w_event_rate"].to_numpy()
    assert len(df) > 0 and np.all(np.isfinite(rates)) and np.all(rates > 0)
    assert set(df["projectile_pdgid"].to_numpy().ravel()) == {14}


@pytest.mark.parametrize(
    "parameters, reason",
    [
        (dict(m4=0.14, mzprime=1.25, Umu4=0.0, epsilon=0.0), "has no non-zero coupling"),
        (dict(m4=0.14, mzprime=1.25, decay_product="photon"), "N4 --> nu_light photon has no non-zero coupling"),
        (dict(m4=0.14, mzprime=1.25, decay_product="mu+mu-"), "kinematically closed"),
        (dict(m4=20.0, mzprime=1.25), "too heavy to be produced"),
        (dict(m4=0.14, mzprime=1.25, nu_flavors=["nu_tau"]), "has no flux of nu(tau)"),
    ],
)
def test_generation_stops_if_every_channel_vanishes(tmp_path, parameters, reason):
    """Nothing is integrated, and the error says why each channel is empty."""
    with pytest.raises(ValueError, match="Every requested channel has a vanishing event rate") as error:
        GenLauncher(path=str(tmp_path), **parameters, **QUICK)
    assert reason in str(error.value)


def test_a_single_channel_refuses_to_generate_without_events():
    """MC_events used on its own: the reason is in the exception, where it used to be an empty ValueError or NaN weights."""
    model = dn.model.ThreePortalModel(m4=0.14, mzprime=1.25, Umu4=0.0, epsilon=0.0)
    case = dn.MC.MC_events(dn.detector.Detector("miniboone_fhc"), bsm_model=model, nu_upscattered=model.neutrino4, decay_product="e+e-")
    assert "no non-zero coupling" in case.vanishing_reason()
    with pytest.raises(ValueError, match="No events to generate"):
        case.get_MC_events()

    model = dn.model.ThreePortalModel(m4=0.14, mzprime=1.25)
    case = dn.MC.MC_events(dn.detector.Detector("miniboone_fhc"), bsm_model=model, nu_upscattered=model.neutrino4, decay_product="e+e-")
    assert case.vanishing_reason() is None


def test_model_container_warns_but_keeps_its_processes(caplog):
    """The container serves other generators, which look processes up by key: it reports the empty ones and keeps them."""
    arguments = dict(m4=0.14, mzprime=1.25, nuclear_targets=["C12"], loglevel="WARNING")
    reference = ModelContainer(**arguments)
    with caplog.at_level(logging.WARNING):
        container = ModelContainer(Umu4=0.0, epsilon=0.0, **arguments)
    assert len(container.ups_cases) == len(reference.ups_cases) > 0
    assert len(container.dec_cases) == len(reference.dec_cases) > 0
    assert reference.vanishing_cases == {}
    assert any("upscattering" in reason for reason in container.vanishing_cases)
    assert any("decay" in reason for reason in container.vanishing_cases)
    assert any("vanishing rate" in r.getMessage() for r in caplog.records)
