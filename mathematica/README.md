# Mathematica derivations

This directory holds the Mathematica notebooks in which the DarkNews amplitudes, traces, and rates were derived, together with the expressions they exported. It is not part of the Python package and is not shipped in the wheels or the source distribution.

## Status

The files are an unedited copy of the working directory `mathematica/` of the `nu2HNLscatt` repository (commit `5e7e363`, plus one uncommitted change to `upscattering_dirac.nb`), taken on 2026-12-12. Nothing has been reorganized, so that relative paths inside the notebooks keep working.

The plan is to edit them here and unify all calculations of amplitudes and Dirac traces, for the full squared forms of the cross sections and decay rates, and for reduced amplitudes suited to an amplitude-level evaluation.

## Requirements

- Mathematica.
- [FeynCalc](https://feyncalc.github.io), loaded with ``<< FeynCalc` `` in 14 of the 15 notebooks.

## Notebooks

The descriptions follow the titles and section headings of each notebook.

| Notebook | Content |
| --- | --- |
| `upscattering.nb` | Upscattering: hadronic and leptonic vertices and tensors, matrix elements, kinematics. |
| `upscattering_dirac.nb` | The same for a Dirac HNL. |
| `upscattering_majorana.nb` | The same for a Majorana HNL. |
| `upscattering_dipole.nb` | Dipole upscattering, 2 → 2 kinematics with polarized initial and final states. |
| `HNL_decay_dirac.nb` | N → ν ℓ⁺ℓ⁻ for a Dirac HNL: amplitudes, spin sums and traces, full expression, dΓ/dE₊dE₋. |
| `HNL_decay_majorana.nb` | The same for a Majorana HNL. |
| `nu_e_e_helicity.nb` | N → ν ℓ⁺ℓ⁻ with a polarized parent, including full propagators and a Breit–Wigner form. |
| `nu_e_e_helicity_dirac.nb` | The same for a Dirac HNL, with phase space and limiting cases. |
| `N_2_body_decays.nb` | Polarized two-body decays N_i → N_j Z′ and related channels. |
| `boson_decay_to_2_fermions.nb` | Z′ and φ′ decays to two fermions. |
| `Z_decay_demo_of_majorana_sum.nb` | ν_h → ν ν ν: three diagrams, Fierzed amplitude, and the Majorana sum. |
| `N_to_nu_pi_pi.nb` | N → ν π⁺π⁻. |
| `NIIPS.nb` | ν A → ν γ A: kinematics, phase space, amplitude. |
| `dark_bremsstrahlung.nb` | Radiation of an on-shell Z′. |
| `test_of_cross_section_flattening.nb` | A test of cross-section expressions. It does not load FeynCalc. |

## Exported expressions

The `.dat` files hold expressions written by the notebooks.

- Top level: upscattering matrix elements (`upscattering_*`, `COH_*`, `nucleon_*`, `full_upscattering_helicity.dat`), three-body decay rates (`NtoNuLL*`, `N_*_BSMonly.dat`), and phase-space limits (`umin.dat`, `umax.dat`).
- `UpsMatrixElements/`: upscattering matrix elements by diagram, with the prefixes `dir_` (Dirac) and `maj_` (Majorana).
- `DecayRates/`: N_i → N_j ℓ⁻ℓ⁺ rates, spin-averaged and by helicity.

## To clean up

- **Absolute paths.** The notebooks contain absolute paths from several machines (home directories and other project directories). They should be replaced by `NotebookDirectory[]` before this directory is published.
- **Duplicate files.** `NtoNuLL.dat` and `NtoNuLL_helicity.dat` exist both at the top level and in `DecayRates/`, with identical content. In `UpsMatrixElements/`, each of the six unprefixed `upscattering_*.dat` files is identical to its `maj_` counterpart.
- **A stray file.** `dark_bremsstrahlung` (no extension) is a second, different copy of `dark_bremsstrahlung.nb`.
- **Scope.** `NIIPS.nb`, `dark_bremsstrahlung.nb`, and `N_to_nu_pi_pi.nb` cover processes that DarkNews does not generate.
