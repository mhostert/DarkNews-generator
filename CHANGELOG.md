# Changelog

## 1.1.0

The matrix elements for upscattering and for three-body decays are now evaluated from the kernels derived in `mathematica/Upscattering.nb` and `mathematica/DecayRates.nb`. The pasted expressions of `amplitudes.py` and `decay_rates.py` are gone. Public names and signatures are unchanged.

### What stays the same

For the same couplings and form factors, every squared term and every Z–Z′ and scalar–vector term of version 1.0 is reproduced, for Dirac and Majorana HNLs, neutrinos and antineutrinos (`tests/test_kernels.py`, against the frozen modules in `tests/legacy`). The two-body decay rates are untouched. The dipole and scalar benchmarks of `tests/test_physics.py` did not move.

Conventions that downstream code relies on are unchanged:

- `amplitudes.upscattering_dxsec_dQ2([s, t, u], process, diagrams)` returns dσ/dQ² in cm² per target particle.
- `h_upscattered = -1` is helicity conserving. For antineutrinos it is minus the helicity of the N̄.
- `decay_rates.diff_gamma_Ni_to_Nj_ell_ell([t, u, v, c3, phi34], process, diagrams)` and the attributes `Cih`, `Dih`, `Sih`, `Tih`, `Cv`, `Ca`, `Dv`, `Da`, `Ds`, `Dp`, and the on-shell flags of `FermionDileptonDecay`.
- The cosine of the two-body rates is that of the daughter neutrino.

### Corrections that change numbers

| Change | Effect |
| --- | --- |
| Sign of `c_aj[α, N]` in `ThreePortalModel`. Unitarity fixes the Z and Z′ couplings of a light flavor to a heavy state to have opposite signs. Both were negative. | The Z–Z′ interference changes sign. Coherent scattering: −14% for `mzprime` = 1.25 GeV, below 0.1% for `mzprime` = 30 MeV (ε = 10⁻³, U = 10⁻³). |
| Z exchange on nucleons. The form factors already contain the weak charges and were multiplied by the vector charge of the nucleon again. | Neutral-current elastic rates: × 350 on protons, × 4 on neutrons. Now matches the Llewellyn Smith formula. |
| Nucleon form factors of the Z. The magnetic terms used the total magnetic moment of the proton where the anomalous one belongs. | Part of the factor 4 on neutrons above. |
| Scalar–vector interference in upscattering had the wrong sign for neutrinos. `Scalar_MassMix_inter` used the Z coupling and propagator. | Models with a scalar and a vector portal. |
| Z exchange in DIS applied the Z propagator twice. | Relevant for Q² ≳ M_Z². |
| Majorana dipole decay N → N′ ℓℓ to a massive daughter lacked a mass-insertion term. | Massive daughters only. |
| Pseudoscalar lepton coupling is now `dS + i dP γ5`. | Interference terms with `deP` ≠ 0 only. |
| The Z′ propagator keeps its q_μq_ν/M² term, in upscattering and in decays. | Z′ with axial couplings only, i.e., with Z–Z′ mass mixing (`epsilonZ`). For kinetic mixing alone the effect is below 0.5%. For the Z and W the term is dropped (m_N M/M_Z²). |
| The nucleon axial current has an induced pseudoscalar form factor from pion-pole dominance, G_P = 2M² G_A/(m_π² + Q²). | Enters with m_N². Below 0.5% in the benchmarks. Required for the longitudinal Z′ term to respect partial conservation of the axial current. |
| `GenericHNLModel` takes Standard Model values for the Z couplings of charged leptons and quarks (`ceV`, `ceA`, `cuV`, `cuA`, `cdV`, `cdA`) by default. They were zero. | Z exchange in all regimes and in decays for generic models that set `c_αN`. Pass zeros to recover the old behavior. |
| `diff_gamma_Ni_to_Nj_V` and `gamma_Ni_to_Nj_V` raised for a complex coupling with a Majorana HNL. | Fixed. |
| Decays of the HNL made by an antineutrino exchange ℓ⁻ and ℓ⁺ (`FermionDileptonDecay(conjugate=True)`, set by the generator). By CP, the N̄ of helicity −h decays as the N of helicity h with the two leptons exchanged. The momenta were assigned without the exchange. | Antineutrino runs with axial lepton couplings or W exchange, where the two leptons have different spectra. No effect for a vector-coupled Z′, the dipole, or two-body decays. |

### New physics

- **Neutron magnetic moment.** A mediator couples to the nucleon through F = g_N F^p + g_N′ F^n. A dark photon and the dipole portal now scatter on neutrons: 20% of the proton-elastic rate for `mzprime` = 1.25 GeV, 0.5% for 30 MeV.
- **Dipole interference** with the Z, Z′, and scalar, in upscattering (`TMM_NC_inter`, `TMM_KinMix_inter`, `Scalar_TMM_inter`) and in decays (`TMM_NC_inter`, `TMM_KinMix_inter`, `Scalar_TMM_inter`, `CC_TMM_inter`).
- **Z′ axial couplings** to quarks and nucleons, in the elastic and DIS regimes. The `MassMix_*` diagrams are removed: the Z′ diagram (`KinMix_*`) now contains all couplings of the Z′, from kinetic and from mass mixing, as defined by `duV`, `ddV`, `duA`, `ddA`.
- **DIS** sums all mediators at the amplitude level on each quark, with the couplings of the model. `amplitudes.dis_diff_xsec_dxdy_terms` returns the terms by diagram.
- **Charged current in N → ν ℓℓ.** The rate is summed over the three light daughters (`FermionDileptonDecay.daughter_states`), with the W diagrams in the flavors that allow them, including the lepton-number-violating one for Majorana HNLs.
- **ν e → N e.** `UpscatteringProcess(..., scattering_regime="electron")`, including W exchange for ν_e. It is available for cross-section calculations and is not yet wired into `GenLauncher`.
- **N → ν ν ν.** `decay_rates.gamma_Ni_to_nu_nu_nu` and `gamma_N_to_three_neutrinos`.
- **Complex couplings** in upscattering and in three-body decays, including a complex `mu_tr`. The phase of the dipole relative to the other portals sets their interference, and gives a T-odd term in polarized three-body decays, proportional to sin φ₃₄. The matrices `c_aj`, `d_aj`, `s_aj`, and `t_aj` multiply the operators ν̄_a (…) N_j that mediate the decay. Upscattering uses their complex conjugates.

### Numerics

Upscattering is evaluated from helicity amplitudes. The suppressed helicity of the vector portals is positive and stable at all energies, where it was round-off above about 500 GeV. The dipole amplitudes on a neutron are less stable: double precision keeps 2e-6 of the helicity-summed dσ/dQ² at 500 GeV and 2e-3 at 10⁵ GeV.

**Compiled kernels.** The kernels are also built as Cython extensions (`DarkNews.kernels._upscattering_c` and `_decay_c`), from sources that `kernels/cython_source.py` writes from the Python kernels at build time. The notebooks remain the single source of the expressions. The two implementations agree to round-off (`tests/test_compiled_kernels.py`).

- DarkNews uses the compiled kernels if they are available. It falls back to the Python kernels if the extensions were not built, if the arguments are not real arrays with scalar masses, or if the compiled evaluation raises (a warning is logged once).
- `DarkNews.kernels.use_compiled(False)`, or `DARKNEWS_KERNELS=python` in the environment, forces the Python kernels. `DarkNews.kernels.backend()` reports the choice.
- The extensions are optional at build time: a failed compilation does not fail the installation. The wheel smoke test requires them.
- Timing on an Apple M-series laptop, 2·10⁴ points per call: the upscattering kernel is 8 times faster and dσ/dQ² is 2.5 (coherent) to 4 (nucleon) times faster. The decay kernel is 4 times faster and the differential width of N → ν ℓ⁺ℓ⁻ is 1.5 to 2 times faster.

**Limits of Q².** `phase_space.upscattering_Q2min` and `upscattering_Q2max` are now array functions of exact, cancellation-free form (Q2min as a product, Q2max = Q2min + 4 E_ν |p_N| in the CM frame). `upscattering_Q2min_of_s` and `upscattering_Q2max_of_s` take s directly, and the amplitudes measure the scattering angle from the same Q2min. The earlier Q2min was a Python function under `np.vectorize` and took half of the generation time. It was also inaccurate: by 1e-8 at high energy, and by up to 74% within 0.01% of threshold for a 1 MeV HNL on a nucleus, where its small-mass expansion does not apply. dσ/dQ² at fixed Q² is unchanged. The stored cross sections of the tests were regenerated because their Q² points are fractions of the range.

**Output.** `pandas_df.pckl` is written with the standard pickler for the events and dill only for `df.attrs`. The file loads as before, with `pd.read_pickle` or `dill.load`, as the same DataFrame. Writing 1.1·10⁶ events takes 2 s instead of about 30 s.

**Full generation.** With the three changes, the heavy-Z′ MiniBooNE benchmark takes 1.1 s for 1.1·10⁴ events (1.8 s before), 5.0 s for 1.1·10⁵ (11.1 s), and 46 s for 1.1·10⁶ (107 s), on an Apple M-series laptop with the compiled kernels. The remaining time is mostly inside vegas.

### Channels with no events

A requested channel whose event rate is identically zero is no longer sampled (issue #30). The checks are exact: the production threshold against the flux range, the flux of the projectile, the couplings of the upscattering, the couplings of the decay, and the kinematics of the decay.

- `GenLauncher` warns once per reason and skips these channels. If every requested channel vanishes, it raises a `ValueError` that lists the reasons, before any integration. These runs used to return events with zero or NaN weights.
- `UpscatteringProcess.vanishes()`, `FermionDileptonDecay.vanishes()`, and `FermionSinglePhotonDecay.vanishes()` report a rate that is identically zero. `MC_events.vanishing_reason()` gives the reason for a channel, and `get_MC_events()` raises with it. `MC_events` no longer raises an empty `ValueError` at construction for an HNL above the flux range.
- `GenLauncher.run()` raises a `RuntimeError` if the generated channels integrate to zero.
- `ModelContainer` warns about processes with a vanishing rate and keeps them, so that its keys do not depend on the couplings.
- Runs that requested a vanishing channel next to others now draw different random numbers, since the empty channel no longer consumes any.

### For downstream users (SIREN)

- Tabulated cross sections and widths must be regenerated. SIREN keys its tables by the DarkNews version.
- Removed attributes: `Chad`, `Vhad`, `Shad`, `Cprimehad`, `Cji`, `Vji`, `Sji`, `Tji` of `UpscatteringProcess`, `CC_mixing1` and `CC_mixing2` of `FermionDileptonDecay`, and `is_mass_mixed` of the models. The couplings of the target are assembled in `amplitudes.target_currents`.
- Removed functions: `amplitudes.dis_diff_xsec_dxdy_NC`, `_KinMix`, and `_TMM` (use `dis_diff_xsec_dxdy_terms` with `diagrams=[...]`), `decay_rates.tau_GeV_to_s` and `L_GeV_to_cm` (unused), `phase_space.upscattering_Q2min_s` (`upscattering_Q2min` takes numbers and arrays), `nuclear_tools.nucleon_F1_NC`, `nucleon_F2_NC`, and `nucleon_F3_NC` with the target attributes `F1_NC`, `F2_NC`, `F3_NC` (and `F2_EM` on nuclei), which the cross section no longer reads, and all commented-out code in `decay_rates.py` and `model.py`. `amplitudes.dis_diff_xsec_dxdy`, the helicity-summed dipole formula of arXiv:2204.10347, stays as a reference.
- A `FermionDileptonDecay` restored from a pickle of an earlier version still evaluates, with a single daughter state and no W exchange.
- The Dirac three-body rate with a pseudoscalar lepton coupling is now positive and can be supported.
- `diff_gamma_Ni_to_Nj_ell_ell` depends on the sign of `phi34` when couplings have a relative phase or `deP` ≠ 0. Pass the signed angle, as `FermionDileptonDecay.differential_width` does, not `arccos(cos(phi34))`.
- `amplitudes.LONGITUDINAL_ZPRIME` and `decay_rates.LONGITUDINAL_ZPRIME` switch the q_μq_ν/M² term off.
- `FermionDileptonDecay.conjugate` marks the HNL made by an antineutrino. `differential_width` and the generated events exchange the leptons for it. `diff_gamma_Ni_to_Nj_ell_ell` itself does not: it always takes the momenta in the roles of the N decay, as SIREN's `_leptons_exchanged` assumes.
