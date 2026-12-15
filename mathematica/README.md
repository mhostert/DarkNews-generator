# Mathematica derivations

This directory holds the Mathematica notebooks in which the DarkNews amplitudes, traces, and rates are derived, together with the expressions they export. It is not part of the Python package and is not shipped in the wheels or the source distribution.

## Requirements

- Mathematica.
- [FeynCalc](https://feyncalc.github.io), loaded with ``<< FeynCalc` ``.

## Notebooks

| Notebook | Content |
| --- | --- |
| `Upscattering.nb` | ν f → N f on nuclei (coherent), nucleons (elastic), quarks (DIS), and electrons, through the Z, Z′, h′, the dipole, and the W. |
| `DecayRates.nb` | Polarized N → N′ Z′, N′ h′, N′ γ, N → N′ ℓ⁻ℓ⁺, and N → N N N, for Dirac and Majorana HNLs. Total rate of N → N′ ℓ⁻ℓ⁺ through a vector with all masses kept, and in elementary closed form for a massless N′. |

Both notebooks follow the same method. The amplitude is written as a sum of basis amplitudes with effective couplings, one vector per mediator. FeynCalc computes the kernel matrix of spin-summed products of basis amplitudes once, and the squared matrix element of any model is a quadratic form in its effective couplings. Each notebook evaluates top to bottom, checks its results against known limits and against explicit spinors, and lists in its text where its results differ from DarkNews 1.0. Version 1.1 evaluates these kernels directly, so that the differences are resolved (see `CHANGELOG.md`).

## Conventions

- The Lagrangian is stated in Section 1 of each notebook, with the map to the DarkNews parameters (`c_aj`, `d_aj`, `s_aj`, `t_aj`, `ceV`, `deV`, ...).
- Amplitudes follow from iℒ. A vector exchange is +g₁g₂ J·J/(q² − M²) and a scalar exchange is −s₁s₂/(q² − M²). The dipole vertex for a photon leaving with momentum q is iΓ^ν = 2t σ^{νμ} q_μ, with t = `mu_tr`/2.
- The W diagrams carry a relative minus sign from fermion exchange and are Fierz-rearranged to the neutral-current form.
- A Majorana neutral vertex is the pair (g, −g*) for vectors, (s, s*) for scalars, and (t, −t*) for the dipole.
- Helicities: in upscattering, h is the helicity of the HNL in the center-of-mass frame. In decays, h is the helicity of the parent and angles refer to its rest frame, with z along its direction of flight.

## Exported expressions

The notebooks write to `output/`, as Mathematica expressions (`.m`) and as Python source (`.py`). DarkNews evaluates its matrix elements from `upscattering_helicity_amplitudes.py` and `decay_kernel.py`, copies of which live in `src/DarkNews/kernels/`. After changing a notebook, evaluate it and copy these two files there. `tests/test_kernels.py` checks that the copies are in sync. The compiled (Cython) kernels are generated from the two copies when the package is built, so they need no separate step.

| File | Content |
| --- | --- |
| `upscattering_kernel` | 8 × 8 kernel K(s, t, M, m_N, h). |
| `upscattering_helicity_amplitudes` | The eight basis amplitudes for each helicity configuration. |
| `upscattering_terms` | Squared and interference terms in the DarkNews naming (`NC_SQR`, `KinMix_NC_inter`, ...). |
| `decay_two_body` | dΓ/dcosθ for the vector, scalar, and photon channels, Dirac and Majorana. |
| `decay_kernel` | 10 × 10 kernel for N → N′ ℓ⁻ℓ⁺ and N → N N N. |
| `decay_terms` | Squared and interference terms of the three-body decay in the DarkNews naming, Dirac and Majorana. |

`DecayRates.nb` also writes four plain-text files for use outside DarkNews (e.g., in GENIE). Each states the Lagrangian, the assumptions, the result for Dirac and Majorana HNLs in a syntax that C, C++, Python, and Fortran accept, a numerical test point, and a C template (C99, no external library).

| File | Content |
| --- | --- |
| `TotalWidth_Ni_Njee.dat` | N_i → N_j e⁺e⁻ through an off-shell vector, with m_j and m_e kept: the spectrum in m_ee², its integral by quadrature (recommended), its closed form in complete elliptic integrals, with the accuracy of both in double precision, the polarized, fully differential matrix element needed to generate events, and, for m_j = 0, an elementary closed form and a moment series accurate to 1e-12 in double precision. |
| `TotalWidth_Ni_Njee_mj0.dat` | The same width for m_j = 0 alone: one elementary formula and one C function. |
| `TotalWidth_Ni_NjV.dat` | N_i → N_j V with the vector on shell: total width and angular distribution for a polarized parent. |
| `TotalWidth_V_ee.dat` | V → e⁺e⁻. |

## History

The notebooks replace the original derivations from the `nu2HNLscatt` repository, which were added in commit `012ec2e` and can be recovered from it.
