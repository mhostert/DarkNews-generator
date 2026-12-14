# Changelog

> These notes have been co-written by MH and Claude during development. 
> They record significant changes to DarkNews over time.

## 1.1.0

The matrix elements for upscattering and for three-body decays are now evaluated from the kernels derived in `mathematica/Upscattering.nb` and `mathematica/DecayRates.nb`. Public function and class names remain the same.

### What stays the same

For the same couplings and form factors, every squared term and every $Z$-$Z^\prime$ and scalar-vector term of version 1.0 is reproduced, for Dirac and Majorana HNLs, neutrinos and antineutrinos (`tests/test_kernels.py`, against the frozen modules in `tests/legacy`). The two-body decay rates are untouched. The dipole and scalar benchmarks of `tests/test_physics.py` did not move.

Conventions that downstream code relies on are unchanged:

- `amplitudes.upscattering_dxsec_dQ2([s, t, u], process, diagrams)` returns $d\sigma/dQ^2$ in cm$^2$ per target particle.
- `h_upscattered = -1` is helicity conserving. For antineutrinos it is minus the helicity of the $\overline{N}$.
- `decay_rates.diff_gamma_Ni_to_Nj_ell_ell([t, u, v, c3, phi34], process, diagrams)` and the attributes `Cih`, `Dih`, `Sih`, `Tih`, `Cv`, `Ca`, `Dv`, `Da`, `Ds`, `Dp`, and the on-shell flags of `FermionDileptonDecay`.
- The cosine of the two-body rates is that of the daughter neutrino.

### Corrections that change numbers

| Change | Effect |
| --- | --- |
| Sign of `c_aj` (light flavor $\alpha$, heavy state $N$) in `ThreePortalModel`. Unitarity fixes the $Z$ and $Z^\prime$ couplings of a light flavor to a heavy state to have opposite signs. Both were negative. | The $Z$-$Z^\prime$ interference changes sign. Coherent scattering: $-14$% for `mzprime` = 1.25 GeV, below 0.1% for `mzprime` = 30 MeV ($\epsilon = 10^{-3}$, $U = 10^{-3}$). |
| $Z$ exchange on nucleons. The form factors already contain the weak charges and were multiplied by the vector charge of the nucleon again. | Neutral-current elastic rates: $\times 350$ on protons, $\times 4$ on neutrons. Now matches the Llewellyn Smith formula. |
| Nucleon form factors of the $Z$. The magnetic terms used the total magnetic moment of the proton where the anomalous one belongs. | Part of the factor 4 on neutrons above. |
| Scalar-vector interference in upscattering had the wrong sign for neutrinos. `Scalar_MassMix_inter` used the $Z$ coupling and propagator. | Models with a scalar and a vector portal. |
| $Z$ exchange in DIS applied the $Z$ propagator twice. | Relevant for $Q^2 \gtrsim M_Z^2$. |
| Majorana dipole decay $N \to N^\prime \ell\ell$ to a massive daughter lacked a mass-insertion term. | Massive daughters only. |
| Pseudoscalar lepton coupling is now $d_S + i\, d_P \gamma_5$. | Interference terms with `deP` $\neq 0$ only. |
| The $Z^\prime$ propagator keeps its $q_\mu q_\nu/M^2$ term, in upscattering and in decays. | $Z^\prime$ with axial couplings only, i.e., with $Z$-$Z^\prime$ mass mixing (`epsilonZ`). For kinetic mixing alone the effect is below 0.5%. For the $Z$ and $W$ the term is dropped ($m_N M/M_Z^2$). |
| The nucleon axial current has an induced pseudoscalar form factor from pion-pole dominance, $G_P = 2M^2 G_A/(m_\pi^2 + Q^2)$. | Enters with $m_N^2$. Below 0.5% in the benchmarks. Required for the longitudinal $Z^\prime$ term to respect partial conservation of the axial current. |
| `GenericHNLModel` takes Standard Model values for the $Z$ couplings of charged leptons and quarks (`ceV`, `ceA`, `cuV`, `cuA`, `cdV`, `cdA`) by default. They were zero. | $Z$ exchange in all regimes and in decays for generic models that set `c_aN` (e.g., `c_mu4`). Pass zeros to recover the old behavior. |
| `diff_gamma_Ni_to_Nj_V` and `gamma_Ni_to_Nj_V` raised for a complex coupling with a Majorana HNL. | Fixed. |
| Scalar couplings of the three-portal model now follow from the Higgs portal, $h^0 = c_\theta h + s_\theta h^\prime$ with $-\frac{m_f}{v} h^0 \overline{f} f$ and $v = 246$ GeV: $d_S^f = -s_\theta m_f / v$. The electron coupling was a factor $\sqrt{2}$ too small, muons took the electron coupling, and the sign was positive. | Scalar decays to $e^+e^-$: $\times 2$. Scalar decays to $\mu^+\mu^-$: $\times 2\,(m_\mu/m_e)^2$. Scalar interference terms change sign for a given `s_mu4`. Squared scalar terms in upscattering are unchanged. New inputs `dmuS` and `dmuP` (default: the electron values in `GenericHNLModel`). |
| The couplings of the dark current to the $Z^\prime$ and to the $Z$ carry their exact factors, $g_D c_\beta / c_\chi$ and $g_D s_\beta / c_\chi$. They were $g_D$ and $g_D s_\beta$. | Second order in the mixing: $3\times 10^{-6}$ in the benchmarks. `tests/test_model.py` now diagonalizes the kinetic and mass mixing numerically and compares every $Z$ and $Z^\prime$ coupling. |
| Electroweak inputs: one scheme everywhere, the low-energy effective one (`const.py`, README "Physics Model"). $\alpha(0)$ for every photon vertex including $e\,\epsilon$, $G_F$ with $\rho = 1$ for the $Z$ (`const.gZ`), and $\sin^2\theta_W = 0.23863$ at $Q^2 \to 0$. Version 1.0 used the on-shell 0.22343, $g/c_W$ from $G_F$ and $m_W$, and the tree-level charge $g\,s_W$ (i.e., $\alpha = 1/131.9$) in $e\,\epsilon$. | $Z^\prime$ exchange through kinetic mixing: $\times 0.9628$. $Z$ exchange, coherent: $\times 1.14$ on C12 and $\times 1.11$ on Ar40, from the weak charge. $Z$ exchange on protons: $\times 0.963$. $Z$-$Z^\prime$ interference on C12: $\times 1.047$. Total cross sections at 1 GeV for `mzprime` = 1.25 GeV: $\times 0.956$ (coherent), $\times 0.959$ (proton). The dipole and scalar portals are unchanged. Each term of $d\sigma/dQ^2$ follows its expected scaling to $10^{-5}$. |
| `ThreePortalModel(chi=...)` computed $\epsilon$ from the default $\epsilon$ and not from the given $\chi$. | Runs that set `chi` directly. The couplings used $\chi$ and were correct; the stored `epsilon` was not. |
| Decays of the HNL made by an antineutrino exchange $\ell^-$ and $\ell^+$ (`FermionDileptonDecay(conjugate=True)`, set by the generator). By CP, the $\overline{N}$ of helicity $-h$ decays as the $N$ of helicity $h$ with the two leptons exchanged. The momenta were assigned without the exchange. | Antineutrino runs with axial lepton couplings or $W$ exchange, where the two leptons have different spectra. No effect for a vector-coupled $Z^\prime$, the dipole, or two-body decays. |

### New physics

- **Neutron magnetic moment.** A mediator couples to the nucleon through $F = g_N F^p + g_{N^\prime} F^n$. A dark photon and the dipole portal now scatter on neutrons: 20% of the proton-elastic rate for `mzprime` = 1.25 GeV, 0.5% for 30 MeV.
- **Dipole interference** with the $Z$, $Z^\prime$, and scalar, in upscattering (`TMM_NC_inter`, `TMM_KinMix_inter`, `Scalar_TMM_inter`) and in decays (`TMM_NC_inter`, `TMM_KinMix_inter`, `Scalar_TMM_inter`, `CC_TMM_inter`).
- **$Z^\prime$ axial couplings** to quarks and nucleons, in the elastic and DIS regimes. The `MassMix_*` diagrams are removed: the $Z^\prime$ diagram (`KinMix_*`) now contains all couplings of the $Z^\prime$, from kinetic and from mass mixing, as defined by `duV`, `ddV`, `duA`, `ddA`.
- **DIS** sums all mediators at the amplitude level on each quark, with the couplings of the model. `amplitudes.dis_diff_xsec_dxdy_terms` returns the terms by diagram.
- **Charged current in $N \to \nu \ell\ell$.** The rate is summed over the three light daughters (`FermionDileptonDecay.daughter_states`), with the $W$ diagrams in the flavors that allow them, including the lepton-number-violating one for Majorana HNLs.
- **$\nu e \to N e$.** `UpscatteringProcess(..., scattering_regime="electron")`, including $W$ exchange for $\nu_e$. It is available for cross-section calculations and is not yet wired into `GenLauncher`.
- **$N \to \nu\nu\nu$.** `decay_rates.gamma_Ni_to_nu_nu_nu` and `gamma_N_to_three_neutrinos`.
- **Complex couplings** in upscattering and in three-body decays, including a complex `mu_tr`. The phase of the dipole relative to the other portals sets their interference, and gives a T-odd term in polarized three-body decays, proportional to $\sin\phi_{34}$. The matrices `c_aj`, `d_aj`, `s_aj`, and `t_aj` multiply the operators $\overline{\nu}_a (\ldots) N_j$ that mediate the decay. Upscattering uses their complex conjugates.

### Numerics

Upscattering is evaluated from helicity amplitudes. The suppressed helicity of the vector portals is positive and stable at all energies, where it was round-off above about 500 GeV. The dipole amplitudes on a neutron are less stable: double precision keeps $2\times 10^{-6}$ of the helicity-summed $d\sigma/dQ^2$ at 500 GeV and $2\times 10^{-3}$ at $10^5$ GeV.

**Compiled kernels.** The kernels are also built as Cython extensions (`DarkNews.kernels._upscattering_c` and `_decay_c`), from sources that `kernels/cython_source.py` writes from the Python kernels at build time. The notebooks remain the single source of the expressions. The two implementations agree to round-off (`tests/test_compiled_kernels.py`).

- DarkNews uses the compiled kernels if they are available. It falls back to the Python kernels if the extensions were not built, if the arguments are not real arrays with scalar masses, or if the compiled evaluation raises (a warning is logged once).
- `DarkNews.kernels.use_compiled(False)`, or `DARKNEWS_KERNELS=python` in the environment, forces the Python kernels. `DarkNews.kernels.backend()` reports the choice.
- The extensions are optional at build time: a failed compilation does not fail the installation. The wheel smoke test requires them.
- Timing on an Apple M-series laptop, $2\times 10^4$ points per call: the upscattering kernel is 8 times faster and $d\sigma/dQ^2$ is 2.5 (coherent) to 4 (nucleon) times faster. The decay kernel is 4 times faster and the differential width of $N \to \nu \ell^+\ell^-$ is 1.5 to 2 times faster.

**Limits of $Q^2$.** `phase_space.upscattering_Q2min` and `upscattering_Q2max` are now array functions of exact, cancellation-free form ($Q^2_{\min}$ as a product, $Q^2_{\max} = Q^2_{\min} + 4 E_\nu \lvert \vec{p}_N \rvert$ in the CM frame). `upscattering_Q2min_of_s` and `upscattering_Q2max_of_s` take $s$ directly, and the amplitudes measure the scattering angle from the same $Q^2_{\min}$. The earlier $Q^2_{\min}$ was a Python function under `np.vectorize` and took half of the generation time. It was also inaccurate: by $10^{-8}$ at high energy, and by up to 74% within 0.01% of threshold for a 1 MeV HNL on a nucleus, where its small-mass expansion does not apply. $d\sigma/dQ^2$ at fixed $Q^2$ is unchanged. The stored cross sections of the tests were regenerated because their $Q^2$ points are fractions of the range.

**Output.** `pandas_df.pckl` is written with the standard pickler for the events and dill only for `df.attrs`. The file loads as before, with `pd.read_pickle` or `dill.load`, as the same DataFrame. Writing $1.1\times 10^6$ events takes 2 s instead of about 30 s.

**Full generation.** With the three changes, the heavy-$Z^\prime$ MiniBooNE benchmark takes 1.1 s for $1.1\times 10^4$ events (1.8 s before), 5.0 s for $1.1\times 10^5$ (11.1 s), and 46 s for $1.1\times 10^6$ (107 s), on an Apple M-series laptop with the compiled kernels. The remaining time is mostly inside vegas.

### Channels with no events

A requested channel whose event rate is identically zero is no longer sampled (issue #30). The checks are exact: the production threshold against the flux range, the flux of the projectile, the couplings of the upscattering, the couplings of the decay, and the kinematics of the decay.

- `GenLauncher` warns once per reason and skips these channels. If every requested channel vanishes, it raises a `ValueError` that lists the reasons, before any integration. These runs used to return events with zero or NaN weights.
- `UpscatteringProcess.vanishes()`, `FermionDileptonDecay.vanishes()`, and `FermionSinglePhotonDecay.vanishes()` report a rate that is identically zero. `MC_events.vanishing_reason()` gives the reason for a channel, and `get_MC_events()` raises with it. `MC_events` no longer raises an empty `ValueError` at construction for an HNL above the flux range.
- `GenLauncher.run()` raises a `RuntimeError` if the generated channels integrate to zero.
- `ModelContainer` warns about processes with a vanishing rate and keeps them, so that its keys do not depend on the couplings.
- Runs that requested a vanishing channel next to others now draw different random numbers, since the empty channel no longer consumes any.

### Interface, packaging, and documentation

- `scattering_regimes` and `dis_pdf` are now also options of `dn_gen` and of parameter files. A given `scattering_regimes` is used as is: `"n-el"` in the list no longer needs `include_nelastic`, and the events do not depend on the order of the list. `nocoh`, `nopelastic`, and `include_nelastic` are kept for backward compatibility and decide the regimes when the list is not given, as before.
- `UpscatteringProcess.total_xsec(..., diagrams=[...])` now selects the diagram in the DIS regime too. It returned the full cross section for any diagram before.
- `dn_gen` takes `--dmuS` and `--dmuP`, the scalar and pseudoscalar couplings of the muon in `GenericHNLModel`.
- Event generation in the DIS regime no longer emits a square-root warning. Sampled points outside the physical region, which carry zero weight, are now assigned an HNL at rest. Event rates are unchanged.
- Python 3.14 is supported: it is in the classifiers, the test matrix, and the wheel builds. The source distribution installs and passes the tests on Python 3.14.7 with numpy 2.5 and pandas 3.1.
- The wheels no longer contain the C files that Cython generates. They remain in the source distribution.
- README: new section "Physics Model" with the electroweak inputs, the Lagrangian and coupling conventions, and the three-portal model before and after diagonalization. The installation notes on `setup.py develop` and `pyhepmc-ng` are removed, and the `DarkNews[dis]` extra is documented.
- Examples: `Example_5_DIS.ipynb` is rewritten on the current DIS interface, and ends with event generation in all four regimes. For the dipole portal on Ar40 the coherent regime dominates at high energy for all masses considered (0.1 to 20 GeV). The other notebooks are rerun with this version.
- The derivations live in `mathematica/Upscattering.nb` and `mathematica/DecayRates.nb`, which export the kernels that DarkNews evaluates (`mathematica/README.md`). The notebooks are in the repository and not in the distributions.
- `DecayRates.nb` has a new Section 3.5 with the total rate of $N_i \to N_j \ell^+\ell^-$ through an off-shell vector, keeping $m_j$ and $m_\ell$: the spectrum in $m_{\ell\ell}^2$ is elementary, and its integral is a combination of complete elliptic integrals. The elliptic form loses accuracy in double precision for $m_V \gg m_i$ or $m_i - m_j \ll m_i$, where a quadrature of the spectrum is accurate. Both are written as plain text to `mathematica/output/TotalWidth_*.dat`, with the two-body widths, the polarized matrix element needed to generate events, and C templates.
- New independent checks in the tests: explicit spinor calculations of the decay amplitudes, including both $W$ diagrams of Majorana decays, a numerical diagonalization of the kinetic and mass mixing for the $Z$ and $Z^\prime$ couplings, the Llewellyn Smith formula for $Z$ exchange on nucleons, and the closed form of arXiv:2204.10347 for dipole DIS.

### For downstream users (SIREN)

- Tabulated cross sections and widths must be regenerated. SIREN keys its tables by the DarkNews version.
- Removed attributes: `Chad`, `Vhad`, `Shad`, `Cprimehad`, `Cji`, `Vji`, `Sji`, `Tji` of `UpscatteringProcess`, `CC_mixing1` and `CC_mixing2` of `FermionDileptonDecay`, and `is_mass_mixed` of the models. The couplings of the target are assembled in `amplitudes.target_currents`.
- Removed functions: `amplitudes.dis_diff_xsec_dxdy_NC`, `_KinMix`, and `_TMM` (use `dis_diff_xsec_dxdy_terms` with `diagrams=[...]`), `decay_rates.tau_GeV_to_s` and `L_GeV_to_cm` (unused), `phase_space.upscattering_Q2min_s` (`upscattering_Q2min` takes numbers and arrays), `nuclear_tools.nucleon_F1_NC`, `nucleon_F2_NC`, and `nucleon_F3_NC` with the target attributes `F1_NC`, `F2_NC`, `F3_NC` (and `F2_EM` on nuclei), which the cross section no longer reads, and all commented-out code in `decay_rates.py` and `model.py`. Also removed from the DIS regime: `amplitudes.dis_diff_xsec_dxdy`, the helicity-summed dipole formula of arXiv:2204.10347, and `pdf.em_structure_function` with `pdf.QUARK_CHARGE2` (both now in `tests/dis_reference.py` as an independent check), `phase_space.dis_Q2` (unused), and the `exact` argument of `phase_space.dis_xmin` and `dis_ylimits` (the limits are always exact).
- A `FermionDileptonDecay` restored from a pickle of an earlier version still evaluates, with a single daughter state and no $W$ exchange.
- The Dirac three-body rate with a pseudoscalar lepton coupling is now positive and can be supported.
- `diff_gamma_Ni_to_Nj_ell_ell` depends on the sign of `phi34` when couplings have a relative phase or `deP` $\neq 0$. Pass the signed angle, as `FermionDileptonDecay.differential_width` does, not `arccos(cos(phi34))`.
- `amplitudes.LONGITUDINAL_ZPRIME` and `decay_rates.LONGITUDINAL_ZPRIME` switch the $q_\mu q_\nu/M^2$ term off.
- `FermionDileptonDecay.conjugate` marks the HNL made by an antineutrino. `differential_width` and the generated events exchange the leptons for it. `diff_gamma_Ni_to_Nj_ell_ell` itself does not: it always takes the momenta in the roles of the N decay, as SIREN's `_leptons_exchanged` assumes.
