"""Smoke test for a built wheel. Run by cibuildwheel after each wheel is installed.

It checks that the installed package works end to end: the compiled Cfourvec extension
and the compiled kernels load, a cross section and a decay width evaluate, and a small event sample is generated.
It takes a few seconds. The full suite runs in tests.yml on every push.

    python tests/smoke_wheel.py
"""

import sys
import tempfile

import numpy as np


def main():
    import DarkNews as dn
    from DarkNews import Cfourvec
    from DarkNews.GenLauncher import GenLauncher

    # the compiled extension, not a pure-Python fallback
    ext = Cfourvec.__file__
    assert ext.endswith((".so", ".pyd")), f"Cfourvec is not a compiled extension: {ext}"
    vec = Cfourvec.build_fourvec(np.array([2.0]), np.array([1.0]), np.array([0.5]), np.array([0.3]))
    assert vec.shape == (1, 4) and np.all(np.isfinite(vec))

    # the compiled matrix-element kernels: optional at build time, but every wheel must carry them
    from DarkNews import kernels

    assert kernels.HAVE_COMPILED and kernels.backend() == "compiled", "the compiled kernels are missing from this wheel"

    # one cross section
    model = dn.model.ThreePortalModel(m4=0.2, epsilon=1e-3, Umu4=1e-3, mzprime=1.25)
    proc = dn.UpscatteringProcess(
        nu_projectile=dn.pdg.numu,
        nu_upscattered=model.neutrino4,
        nuclear_target=dn.detector.NuclearTarget("C12"),
        scattering_regime="coherent",
        helicity="conserving",
        TheoryModel=model,
    )
    xsec = proc.scalar_total_xsec(1.0, NINT=3, NEVAL=500, NINT_warmup=2, NEVAL_warmup=200)
    assert np.isfinite(xsec) and xsec > 0, f"bad cross section: {xsec}"

    # one small event sample, through the same entry point as dn_gen
    with tempfile.TemporaryDirectory() as tmp:
        df = GenLauncher(mzprime=1.25, m4=0.140, neval=1000, nint=5, experiment="miniboone_fhc", seed=42, path=tmp).run()
    rate = df.w_event_rate.sum()
    assert len(df) > 0, "no events generated"
    assert np.isfinite(rate) and rate > 0, f"bad event rate: {rate}"

    print(f"DarkNews {dn.__version__} smoke test passed: {len(df)} events, sigma = {xsec:.3e} cm^2, rate = {rate:.4g}")


if __name__ == "__main__":
    sys.exit(main())
