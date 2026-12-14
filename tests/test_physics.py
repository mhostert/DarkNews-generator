#!/usr/bin/env python3

import numpy as np

import DarkNews as dn

from .helpers import assert_all, close_enough, soft_assert, soft_compare

# These pin seeded Monte-Carlo event rates. That works, and cheaply, because the
# generation IS fully and portably seeded: GenLauncher seeds both the legacy MT19937
# stream (used by the phase-space helpers) and a PCG64 Generator handed to vegas as
# ran_array_generator, and numpy guarantees both streams are bit-identical across
# platforms and architectures. So the same seed draws the same points everywhere, and
# only the integrand values can differ -- by ~1e-16, from libm's freedom in exp/log.
#
# Measured, rather than assumed: injecting a shape-changing 1e-12 relative jitter into
# the amplitude (standing in for a libm ulp difference) moves the integral by 3e-15 to
# 3e-13, i.e. an amplification of 0.003x-0.27x. vegas' adaptation averages that noise
# DOWN; it does not magnify it. Consequently neval=100 is plenty, and no amount of
# extra statistics would buy reproducibility that the seeding does not already give.
#
# These were previously gated to macOS 14. That gate was unnecessary: the stored values
# reproduce bit-for-bit here on a different macOS version and a different architecture.
# The historical cross-machine failures were almost certainly a vegas or numpy UPGRADE
# changing the sampling, not a platform difference.
#
# Hence a tight tolerance. If these fail, check tests/test_amplitudes.py first:
#   * amplitudes pass, rates moved  -> a vegas/numpy upgrade changed the sampling.
#     Re-mint these values and note the versions.
#   * amplitudes fail too           -> a real physics regression.
RATE_TOL = 1e-6

# Looser than RATE_TOL for one specific, understood reason: these references predate the
# catastrophic-cancellation fix in upscattering_dxsec_dQ2, which legitimately moved them
# by ~8e-6 (the old expression was losing precision in exactly this region). 1e-4 covers
# that while still being four orders tighter than any real regression.
#
# Note also that total_xsec advances the global RNG, so these values depend on the order
# the models are evaluated in below. Re-mint by running this test, not a standalone
# script, or the ordering will not match.
XSEC_TOL = 1e-4


# Seeded references re-minted on 2026-12-02 after the decay-sector corrections (dipole and
# scalar chirality, dipole normalisation, Majorana three-body dipole). Those change the SHAPE
# of the decay distributions and the reported widths, but not the event rate: at high
# statistics (neval=2e4, nint=10, miniboone_fhc) the rates of the dark-photon, dipole and
# scalar benchmarks agree before and after to within the 0.6% Monte-Carlo error. The values
# below moved only because, at neval=100, a different decay distribution makes vegas adapt
# differently and so draws different samples -- the dipole benchmark went from 83495 to
# 50499, towards its converged value of 5.23e4. The vector-portal references did not move.
# Re-minted again for version 1.1 (2026-12-12), which changes the upscattering rates on purpose
# (CHANGELOG.md). At the level of dsigma/dQ2 every term is unchanged for the same couplings and form
# factors (tests/test_kernels.py). The rates below moved because of:
#   * the relative sign of the Z and Z' couplings of the neutral leptons (c_aj), which makes the
#     Z-Z' interference destructive: -14% in coherent scattering for mzprime = 1.25 GeV, below 0.1%
#     for mzprime = 30 MeV;
#   * neutron-elastic scattering through the magnetic moment of the neutron, for the Z' and for
#     the dipole: 20% of the proton-elastic rate for mzprime = 1.25 GeV, 0.5% for mzprime = 30 MeV;
#   * the normalization of Z exchange on nucleons, a factor 350 on protons and 4 on neutrons, which
#     sets the Standard-Model-like benchmark;
#   * the sign of the scalar-vector interference and the new interference terms of the dipole, in
#     the most generic model, which switches on every coupling at once.
# The dipole and scalar benchmarks did not move.
#
# Minted once more on 2026-12-13 for the induced pseudoscalar form factor of the nucleon and the
# q_mu q_nu / M^2 term of the Z' propagator. Both change the cross sections of these benchmarks by
# less than 0.5%. The dirt and muon benchmarks (m4 = 0.5 GeV) moved by up to 14% here only because
# at neval = 100 a slightly different integrand makes vegas draw different samples: at neval = 5000,
# nint = 10 the miniboone_fhc_dirt rate is 539.7 with the two terms and 537.2 without.
#
# Minted again on 2026-12-13 for the low-energy electroweak input scheme (const.py): alpha(0) in
# e * epsilon, G_F with rho = 1 for the Z, and sin^2(theta_W) = 0.23863. Every term of dsigma/dQ2
# follows its expected scaling to 1e-5: (eQED / e_1.0)^2 = 0.9628 for Z' exchange, 1.1395 for Z
# exchange on C12 (weak charge), 1.0474 for their interference, and 1 for the dipole and the scalar.
# Integrated over Q2 at 1 GeV, the total cross section changes by 0.9628 for mzprime = 30 MeV, by
# 0.956 (coherent) and 0.959 (proton) for mzprime = 1.25 GeV, and for Z exchange alone by 1.1395
# (coherent), 0.963 (proton), and 0.980 (neutron). At neval = 3000, nint = 10, the event rates of
# these benchmarks change by 0.962 (light Z'), 0.950 (heavy Z'), 1.000 (dipole), 0.977 (SM-like),
# 0.964 and 0.955 (muon final states), and 0.949 to 0.973 (dirt). The seeded values below, at
# neval = 100, scatter around those ratios by a few percent for the reason given above.
def test_MB_benchmarks(gen_simplest_benchmarks):
    df_light, df_heavy, df_TMM = gen_simplest_benchmarks

    with assert_all() as assertions:
        # check seeded generation
        expect = 12727.048443186519
        assertions.append(soft_compare(df_light.w_event_rate.sum(), expect, "seeded light dark photon has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 7.389193270009704
        assertions.append(soft_compare(df_heavy.w_event_rate.sum(), expect, "seeded heavy dark photon has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 50499.03861692286
        assertions.append(soft_compare(df_TMM.w_event_rate.sum(), expect, "seeded TMM has changed!", tol=RATE_TOL))


def test_MB_SM(SM_gen):
    expect = 0.35783638126568623
    # soft_compare RETURNS its verdict; without the assert this test could never fail.
    outcome = soft_compare(SM_gen.w_event_rate.sum(), expect, "seeded SM generation has changed!", tol=RATE_TOL)
    assert outcome == "Passed", outcome


def test_MB_other_final_states(gen_other_final_states):
    df_light, df_heavy, df_TMM_mumu, df_TMM_photon = gen_other_final_states

    with assert_all() as assertions:
        # check seeded generation
        expect = 184.5148155773591
        assertions.append(soft_compare(df_light.w_event_rate.sum(), expect, "seeded light dark photon to muons has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 2.6776592613288615
        assertions.append(soft_compare(df_heavy.w_event_rate.sum(), expect, "seeded heavy dark photon to muons has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 3422.9903384153304
        assertions.append(soft_compare(df_TMM_mumu.w_event_rate.sum(), expect, "seeded TMM to muons has changed!", tol=RATE_TOL))
        assertions.append(soft_assert(("P_decay_ell_plus" in df_TMM_mumu.columns), "Could not find ell+ in the decay products!"))
        assertions.append(
            soft_assert(df_TMM_mumu["P_decay_ell_plus", "0"].min() > dn.const.m_mu, "Mu+ energy smaller than its mass? Not generating for muons?")
        )
        assertions.append(
            soft_assert(df_TMM_mumu["P_decay_ell_minus", "0"].min() > dn.const.m_mu, "Mu- energy smaller than its mass? Not generating for muons?")
        )

        # check seeded generation
        expect = 3608.3957524891566
        assertions.append(soft_compare(df_TMM_photon.w_event_rate.sum(), expect, "seeded heavy dark photon to muons has changed!", tol=RATE_TOL))
        assertions.append(soft_assert(("P_decay_photon" in df_TMM_photon.columns), "Could not find photon in the decay products!"))


# Re-minted again on 2026-12-02 after the Majorana neutral-current fix in the scattering
# amplitudes. This fixture is a Majorana model with Z, Z' and mass-mixing couplings all on,
# so unlike the decay corrections this one changes the RATE: Z-mediated upscattering of a
# Majorana HNL was counted twice. At high statistics a mixing-only Majorana benchmark goes
# to 0.503 of its old rate (and now equals the Dirac one), and the heavy-Z' Majorana
# benchmark to 0.711; the light-Z' and dipole benchmarks do not move.
def test_MB_generic_model(gen_most_generic_model):
    df_light, df_heavy, df_photon = gen_most_generic_model

    with assert_all() as assertions:
        # check seeded generation
        expect = 21060607.44535536
        assertions.append(soft_compare(df_light.w_event_rate.sum(), expect, "seeded light dark photon to muons has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 170814.34082341156
        assertions.append(soft_compare(df_heavy.w_event_rate.sum(), expect, "seeded heavy most-generic model has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 163577.19548868394
        assertions.append(soft_compare(df_photon.w_event_rate.sum(), expect, "seeded heavy most-generic model has changed!", tol=RATE_TOL))


def test_MB_dirt(gen_dirt_cases):
    df_1, df_2, df_3, df_4 = gen_dirt_cases

    with assert_all() as assertions:
        # check seeded generation
        expect = 92959.4098770193
        assertions.append(soft_compare(df_1.w_event_rate.sum(), expect, "seeded sbnd dirt generation has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 37.37134221043932
        assertions.append(soft_compare(df_2.w_event_rate.sum(), expect, "seeded microboone dirt generation has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 294.3329158886668
        assertions.append(soft_compare(df_3.w_event_rate.sum(), expect, "seeded icarus dirt generation has changed!", tol=RATE_TOL))

        # check seeded generation
        expect = 507.9630594735553
        assertions.append(soft_compare(df_4.w_event_rate.sum(), expect, "seeded miniboone dirt generation has changed!", tol=RATE_TOL))


def test_portal_vs_simplified(portal_vs_simplified):
    df_1, df_2 = portal_vs_simplified

    # simplified model approach generates similar output to 3 portal model
    with assert_all() as assertions:
        assertions.append(soft_assert((df_1.w_event_rate.sum() / df_2.w_event_rate.sum() < 1.5), "3 portal and general models do not agree."))
        assertions.append(soft_assert((df_1.w_decay_rate_0.sum() / df_2.w_decay_rate_0.sum() < 1.5), "3 portal and general models do not agree."))


def test_xsecs():
    # targets
    C12 = dn.detector.NuclearTarget("C12")

    # create models
    dipole = dn.model.ThreePortalModel(name="dipole", m4=0.200, mu_tr_mu4=2e-6)
    vector_h = dn.model.ThreePortalModel(name="heavy vector", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=1.25)
    vector_l = dn.model.ThreePortalModel(name="light vector", m4=0.200, epsilon=1e-3, Umu4=1e-3, mzprime=0.03)
    scalar_h = dn.model.ThreePortalModel(name="heavy scalar", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=1.25, epsilon=0.0, gD=0.0)
    scalar_l = dn.model.ThreePortalModel(name="light scalar", m4=0.200, s_mu4=1e-3, Umu4=0.0, theta=1e-3, mhprime=0.03, epsilon=0.0, gD=0.0)

    # dipole interaction flips helicity while dark photon conserves it -- the other helicity channel can be computed, but will be subdominant.
    common_kwargs = {"nu_projectile": dn.pdg.numu, "scattering_regime": "coherent", "nuclear_target": C12}
    calculator_dipole = dn.UpscatteringProcess(TheoryModel=dipole, nu_upscattered=dipole.neutrino4, helicity="flipping", **common_kwargs)
    calculator_vector_h = dn.UpscatteringProcess(TheoryModel=vector_h, nu_upscattered=vector_h.neutrino4, helicity="conserving", **common_kwargs)
    calculator_vector_l = dn.UpscatteringProcess(TheoryModel=vector_l, nu_upscattered=vector_l.neutrino4, helicity="conserving", **common_kwargs)
    calculator_scalar_h = dn.UpscatteringProcess(TheoryModel=scalar_h, nu_upscattered=scalar_h.neutrino4, helicity="flipping", **common_kwargs)
    calculator_scalar_l = dn.UpscatteringProcess(TheoryModel=scalar_l, nu_upscattered=scalar_l.neutrino4, helicity="flipping", **common_kwargs)

    common_kwargs["scattering_regime"] = "p-el"
    calculator_dipole_pel = dn.UpscatteringProcess(TheoryModel=dipole, nu_upscattered=dipole.neutrino4, helicity="flipping", **common_kwargs)
    calculator_vector_h_pel = dn.UpscatteringProcess(TheoryModel=vector_h, nu_upscattered=vector_h.neutrino4, helicity="conserving", **common_kwargs)
    calculator_vector_l_pel = dn.UpscatteringProcess(TheoryModel=vector_l, nu_upscattered=vector_l.neutrino4, helicity="conserving", **common_kwargs)
    calculator_scalar_h_pel = dn.UpscatteringProcess(TheoryModel=scalar_h, nu_upscattered=scalar_h.neutrino4, helicity="flipping", **common_kwargs)
    calculator_scalar_l_pel = dn.UpscatteringProcess(TheoryModel=scalar_l, nu_upscattered=scalar_l.neutrino4, helicity="flipping", **common_kwargs)

    # dipole interaction flips helicity while dark photon conserves it -- the other helicity channel can be computed, but will be subdominant.
    common_kwargs = {"nu_projectile": dn.pdg.numu, "scattering_regime": "coherent", "nuclear_target": C12}
    calculator_dipole_subd = dn.UpscatteringProcess(TheoryModel=dipole, nu_upscattered=dipole.neutrino4, helicity="conserving", **common_kwargs)
    calculator_vector_h_subd = dn.UpscatteringProcess(TheoryModel=vector_h, nu_upscattered=vector_h.neutrino4, helicity="flipping", **common_kwargs)
    calculator_vector_l_subd = dn.UpscatteringProcess(TheoryModel=vector_l, nu_upscattered=vector_l.neutrino4, helicity="flipping", **common_kwargs)
    calculator_scalar_h_subd = dn.UpscatteringProcess(TheoryModel=scalar_h, nu_upscattered=scalar_h.neutrino4, helicity="conserving", **common_kwargs)
    calculator_scalar_l_subd = dn.UpscatteringProcess(TheoryModel=scalar_l, nu_upscattered=scalar_l.neutrino4, helicity="conserving", **common_kwargs)

    common_kwargs["scattering_regime"] = "p-el"
    calculator_dipole_pel_subd = dn.UpscatteringProcess(TheoryModel=dipole, nu_upscattered=dipole.neutrino4, helicity="conserving", **common_kwargs)
    calculator_vector_h_pel_subd = dn.UpscatteringProcess(TheoryModel=vector_h, nu_upscattered=vector_h.neutrino4, helicity="flipping", **common_kwargs)
    calculator_vector_l_pel_subd = dn.UpscatteringProcess(TheoryModel=vector_l, nu_upscattered=vector_l.neutrino4, helicity="flipping", **common_kwargs)
    calculator_scalar_h_pel_subd = dn.UpscatteringProcess(TheoryModel=scalar_h, nu_upscattered=scalar_h.neutrino4, helicity="conserving", **common_kwargs)
    calculator_scalar_l_pel_subd = dn.UpscatteringProcess(TheoryModel=scalar_l, nu_upscattered=scalar_l.neutrino4, helicity="conserving", **common_kwargs)

    xs_kwargs = {"Enu": np.linspace(0.1, 10, 5), "NEVAL": 1000, "NINT": 10, "seed": 42}
    # dominant
    dipole_xs = (calculator_dipole.total_xsec(**xs_kwargs), calculator_dipole_pel.total_xsec(**xs_kwargs))
    vector_h_xs = (calculator_vector_h.total_xsec(**xs_kwargs), calculator_vector_h_pel.total_xsec(**xs_kwargs))
    vector_l_xs = (calculator_vector_l.total_xsec(**xs_kwargs), calculator_vector_l_pel.total_xsec(**xs_kwargs))
    scalar_h_xs = (calculator_scalar_h.total_xsec(**xs_kwargs), calculator_scalar_h_pel.total_xsec(**xs_kwargs))
    scalar_l_xs = (calculator_scalar_l.total_xsec(**xs_kwargs), calculator_scalar_l_pel.total_xsec(**xs_kwargs))

    # sub-dominant
    dipole_xs_subd = (calculator_dipole_subd.total_xsec(**xs_kwargs), calculator_dipole_pel_subd.total_xsec(**xs_kwargs))
    vector_h_xs_subd = (calculator_vector_h_subd.total_xsec(**xs_kwargs), calculator_vector_h_pel_subd.total_xsec(**xs_kwargs))
    vector_l_xs_subd = (calculator_vector_l_subd.total_xsec(**xs_kwargs), calculator_vector_l_pel_subd.total_xsec(**xs_kwargs))
    scalar_h_xs_subd = (calculator_scalar_h_subd.total_xsec(**xs_kwargs), calculator_scalar_h_pel_subd.total_xsec(**xs_kwargs))
    scalar_l_xs_subd = (calculator_scalar_l_subd.total_xsec(**xs_kwargs), calculator_scalar_l_pel_subd.total_xsec(**xs_kwargs))

    kwargs = {"tol": XSEC_TOL}
    if True:  # kept as a block so the reference values stay grouped and easy to re-mint
        with assert_all() as assertions:
            assertions.append(
                soft_assert(
                    close_enough(np.sum(dipole_xs[0] + dipole_xs_subd[0] + dipole_xs[1] + dipole_xs_subd[1]) * 1e38, 1.1676788882664357, **kwargs),
                    "seeded dipole_xs_subd prediction changed.",
                )
            )
            assertions.append(
                soft_assert(
                    close_enough(np.sum(vector_l_xs[0] + vector_l_xs_subd[0] + vector_l_xs[1] + vector_l_xs_subd[1]) * 1e38, 45.93749473155065, **kwargs),
                    "seeded vector_l_xs_subd prediction changed.",
                )
            )
            assertions.append(
                soft_assert(
                    close_enough(np.sum(scalar_l_xs[0] + scalar_l_xs_subd[0] + scalar_l_xs[1] + scalar_l_xs_subd[1]) * 1e38, 1.2924621111785963e-06, **kwargs),
                    "seeded scalar_l_xs_subd prediction changed.",
                )
            )
            assertions.append(
                soft_assert(
                    close_enough(np.sum(scalar_l_xs[0] + scalar_l_xs_subd[0] + scalar_l_xs[1] + scalar_l_xs_subd[1]) * 1e38, 1.2924621111785963e-06, **kwargs),
                    "seeded scalar_l_xs_subd prediction changed.",
                )
            )
            assertions.append(
                soft_assert(
                    close_enough(np.sum(vector_h_xs[0] + vector_h_xs_subd[0] + vector_h_xs[1] + vector_h_xs_subd[1]) * 1e38, 0.0009587439873498676, **kwargs),
                    "seeded vector_h_xs_subd prediction changed.",
                )
            )
            assertions.append(
                soft_assert(
                    close_enough(np.sum(scalar_h_xs[0] + scalar_h_xs_subd[0] + scalar_h_xs[1] + scalar_h_xs_subd[1]) * 1e38, 5.916678389830642e-11, **kwargs),
                    "seeded scalar_h_xs_subd prediction changed.",
                )
            )


def test_geometries(SM_gen):
    df = SM_gen

    dn.geom.microboone_geometry(df)
    dn.geom.sbnd_geometry(df)
    dn.geom.icarus_geometry(df)
    dn.geom.miniboone_dirt_geometry(df)
    dn.geom.microboone_dirt_geometry(df)
    dn.geom.microboone_tpc_geometry(df)
    dn.geom.icarus_dirt_geometry(df)
    dn.geom.microboone_tpc_geometry(df)
    dn.geom.sbnd_dirt_geometry(df)
    dn.geom.miniboone_geometry(df)
    dn.geom.point_geometry(df)
