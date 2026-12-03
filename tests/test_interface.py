#!/usr/bin/env python3
"""The part of the DarkNews API that downstream generators call directly.

SIREN (https://github.com/Harvard-Neutrino/SIREN) does not go through GenLauncher. It
builds UpscatteringProcess / FermionDileptonDecay / FermionSinglePhotonDecay objects and
calls a handful of their methods, in two styles:

* its older interface keeps the adapted vegas integrator on disk, through
  ``SamplePS(savefile_norm=..., savefile_dec=...)``;
* its current one keeps it in memory, through ``SamplePS(return_norm=True, return_dec=True)``
  and ``total_width(return_norm=True, return_dec=True)``, and hands the integrator back
  as ``existing_integrator``.

Both must keep working. The return_* keywords were proposed in DarkNews PR #37 and never
released, so SIREN's current interface could not run against any DarkNews release; they
are implemented here next to the savefile_* ones rather than instead of them.
"""

import json

import numpy as np
import pytest
import vegas

import DarkNews as dn
from DarkNews import pdg
from DarkNews.processes import FermionDileptonDecay, FermionSinglePhotonDecay, UpscatteringProcess

FAST = dict(NINT=3, NEVAL=500, NINT_warmup=2, NEVAL_warmup=200)


def _dilepton(m4, mzprime):
    model = dn.model.ThreePortalModel(m4=m4, mzprime=mzprime, epsilon=1e-3, Umu4=1e-3, gD=1.0, HNLtype="dirac")
    return FermionDileptonDecay(
        nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, final_lepton1=pdg.electron, final_lepton2=pdg.positron, TheoryModel=model, h_parent=-1
    )


def _photon():
    model = dn.model.ThreePortalModel(m4=0.47, mu_tr_mu4=2.5e-6, epsilon=0.0, gD=0.0, Umu4=0.0, HNLtype="dirac")
    return FermionSinglePhotonDecay(nu_parent=pdg.neutrino4, nu_daughter=pdg.nulight, TheoryModel=model, h_parent=+1)


@pytest.mark.parametrize(
    "case, dim", [(_dilepton(0.150, 1.25), 4), (_dilepton(0.420, 0.03), 1), (_photon(), 1)], ids=["off-shell dilepton", "on-shell dilepton", "photon"]
)
def test_SamplePS_return_arguments(case, dim):
    np.random.seed(1)
    plain = case.SamplePS(NEVAL_sample=500, **FAST)
    assert len(plain) == 2, "SamplePS() must keep returning (samples, weights)"

    (samples, weights), norm, integrator = case.SamplePS(return_norm=True, return_dec=True, NEVAL_sample=500, **FAST)
    assert np.shape(samples)[0] == dim and "diff_decay_rate_0" in weights
    assert isinstance(norm, dict) and "diff_decay_rate_0" in norm
    assert isinstance(integrator, vegas.Integrator)

    # one extra at a time, in the documented order
    assert len(case.SamplePS(return_norm=True, NEVAL_sample=500, **FAST)) == 2
    only_dec = case.SamplePS(return_dec=True, NEVAL_sample=500, **FAST)
    assert isinstance(only_dec[1], vegas.Integrator)

    # the integrator is reusable, which is the whole point
    more_samples, more_weights = case.SamplePS(existing_integrator=integrator, NEVAL_sample=500)
    assert np.shape(more_samples)[0] == dim and np.all(np.isfinite(more_weights["diff_decay_rate_0"]))


def test_SamplePS_savefile_arguments_still_work(tmp_path):
    norm_file = tmp_path / "decay_norm.json"
    samples, weights = _photon().SamplePS(savefile_norm=str(norm_file), NEVAL_sample=500, **FAST)
    assert np.shape(samples)[0] == 1
    assert "diff_decay_rate_0" in json.loads(norm_file.read_text())


def test_total_width_return_arguments():
    np.random.seed(1)
    off_shell = _dilepton(0.150, 1.25)
    width, norm, integrator = off_shell.total_width(return_norm=True, return_dec=True, **FAST)
    assert width > 0 and "diff_decay_rate_0" in norm and isinstance(integrator, vegas.Integrator)
    # ... and that integrator drives SamplePS, as SIREN does
    samples, _ = off_shell.SamplePS(existing_integrator=integrator, NEVAL_sample=500)
    assert np.shape(samples)[0] == 4
    assert isinstance(off_shell.total_width(**FAST), float)

    # analytic widths: nothing was integrated, so the extras are None
    for case in (_dilepton(0.420, 0.03), _photon()):
        width, norm, integrator = case.total_width(return_norm=True, return_dec=True)
        assert width > 0 and norm is None and integrator is None
        assert float(case.total_width()) == pytest.approx(float(width))


def test_scalar_total_xsec_return_arguments():
    model = dn.model.ThreePortalModel(m4=0.47, mu_tr_mu4=2.5e-6, epsilon=0.0, gD=0.0, Umu4=0.0, HNLtype="dirac")
    proc = UpscatteringProcess(
        nu_projectile=pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("C12"),
        scattering_regime="coherent",
        TheoryModel=model,
        helicity="flipping",
    )
    np.random.seed(1)
    xsec, norm, integrator = proc.scalar_total_xsec(2.0, return_norm=True, return_xsec=True, **FAST)
    assert xsec > 0 and "diff_xsec" in norm and isinstance(integrator, vegas.Integrator)
    assert isinstance(proc.scalar_total_xsec(2.0, **FAST), float)
    # below threshold there is nothing to integrate
    assert proc.scalar_total_xsec(0.1, return_norm=True, return_xsec=True) == [0.0, None, None]
    # total_xsec, the entry point SIREN uses, is unaffected by the new keywords
    assert float(proc.total_xsec(2.0, **FAST)) > 0
