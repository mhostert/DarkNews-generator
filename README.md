<h1 align="center"> DarkNews </h1> <br>

<img align="left" src="https://raw.githubusercontent.com/mhostert/DarkNews-generator/main/src/DarkNews/include/assets/logo.svg" width="180" title="DarkNews-logo">
DarkNews is an event generator for new physics processes at accelerator neutrino experiments that simulates neutrino upscattering to heavy neutral leptons and their subsequent decays to single photons and di-lepton pairs.

![Tests](https://github.com/mhostert/DarkNews-generator/actions/workflows/tests.yml/badge.svg) [![CodeCov](https://codecov.io/gh/mhostert/DarkNews-generator/graph/badge.svg?branch=main)](https://codecov.io/gh/mhostert/DarkNews-generator/?branch=main) [![InspireHEP](https://img.shields.io/badge/InspireHEP-Abdullahi:2207.04137-dodgerblue.svg)](https://arxiv.org/abs/2207.04137) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17674402.svg)](https://doi.org/10.5281/zenodo.17674402)
<!-- <br>[![License: MIT](https://img.shields.io/badge/License-MIT-deeppink.svg)](https://opensource.org/licenses/MIT) -->

<br>

## Table of Contents

- [Introduction](#introduction)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Physics Model](#physics-model)
- [Usage](#usage)
  - [Command line functionality](#command-line-functionality)
  - [Scripting functionality](#scripting-functionality)
  - [List of parameters](#list-of-parameters)
  - [Specify parameters via a file](#specify-parameters-via-a-file)
  - [The experiments](#the-experiments)
  - [Generated events dataframe](#generated-events-dataframe)
- [AI usage](#ai-usage)

---

## Introduction

A typical process: a muon neutrino upscatters on a nucleus $A$ to a heavy neutral lepton $N$ through a $Z^\prime$, and $N$ decays downstream to $\nu e^+e^-$.
<!-- https://raw.githubusercontent.com/mhostert/DarkNews-generator/main/ -->
<img align="center" src="src/DarkNews/include/assets/upscattering_diagram.svg" width="500" title="upscattering-and-decay-diagram">


DarkNews uses Vegas to generate weighted Monte Carlo samples of scattering and decay processes, integrating the total cross sections and decay rates on the fly. Differential cross sections and decay rates are calculated for arbitrary interaction vertices, which are then specified at run-time based on the available models and the user's parameter choices. Processes involving Majorana or Dirac heavy neutrinos N are calculated including contributions from the Standard Model $Z$ and $W$ bosons, as well as from a kinetically-mixed or mass-mixed dark photon/vector ($Z^\prime$), a dark scalar ($h^\prime$), and neutrino-N transition magnetic moments. The matrix elements are derived in the Mathematica notebooks of the [`mathematica`](mathematica) folder and are summed at the amplitude level, so all interference terms are included. DarkNews also computes the partial decay widths of heavy neutrinos for models with up to 3 heavy neutrinos.

Experiments as well as models are implemented on a case-by-case basis. The necessary ingredients to simulate upscattering or decay-in-flight rates are the active-neutrino flux, detector material, and geometry.

The full information of the event generation is saved to a pandas dataframes, but the user may also choose to print events to numpy ndarrays, as well as to HEPevt-formatted text files.

Changes between versions, including corrections that change numerical results, are listed in [CHANGELOG.md](CHANGELOG.md).

If you encounter any issues or bugs, either open a new issue or contact <matheus-hostert@uiowa.edu>.

## Dependencies

Required dependencies:

- [Python](http://www.python.org/) 3.11 or above
- [NumPy](http://www.numpy.org/)

The following dependencies (if missing) will be automatically installed during the main installation of the package:

- [scipy](https://scipy.org/)
- [pandas](https://pandas.pydata.org/) 1.0 or above
- [Cython](https://cython.org/)
- [vegas](https://pypi.org/project/vegas/) 5.1.1 or above
- [Particle](https://pypi.org/project/particle/)
- [pyparsing](https://github.com/pyparsing/pyparsing/)
- [dill](https://pypi.org/project/dill/)
- [matplotlib](https://matplotlib.org/)

Additional optional dependencies for extras:

DarkNews[parquet]
- [pyarrow](https://arrow.apache.org/docs/python/index.html)

DarkNews[pyhepmc]
- [pyhepmc](https://github.com/scikit-hep/pyhepmc)

DarkNews[dis]
- [parton](https://github.com/DavidMStraub/parton)

---

## Installation

DarkNews is available on PyPI so from your python3.11+ (virtual environment or otherwise), run

```sh
python3 -m pip install DarkNews
```

or if your pip version is already set to your preferred python version, simply ```pip install DarkNews```. This should install all dependencies for you. Installing DarkNews on a virtual environment (using `conda` for instance) can avoid several pitfalls, including issues with the `Cython` extension.

**troubleshooting**: If you have any problems, try creating a brand new (conda or pyenv) environment, install the latest version of ```pip```, then pip install numpy first, and only then try to install pip install DarkNews.

If your installation is successful, you should be able to

- import the module from your python scripts or notebook with `import DarkNews`
- run the command line tool `dn_gen` to generate events on the terminal.

##### Editable mode / Developing

To make changes to the package or contribute, you can clone the latest repository from GitHub, and from the main folder of the cloned directory, run:

```sh
python3 -m pip install -e .
```

The package will be installed locally in editable mode.  Any changes to your local files in the repo will be automatically propagated to your DarkNews installation (except setup configurations). You may want to use Jupyter notebooks with `auto reload`.

##### Compiled kernels

The matrix elements are evaluated by two Cython extensions that are built during installation, with a pure-Python (numpy) version of the same expressions as a fallback. The binary wheels on PyPI include the extensions. If they cannot be compiled on your system, the installation still succeeds and DarkNews uses the Python kernels, which make a full generation about 40% slower.

```python
from DarkNews import kernels
kernels.backend()            # "compiled" or "python"
kernels.use_compiled(False)  # force the Python kernels
```

Setting the environment variable `DARKNEWS_KERNELS=python` has the same effect.

##### Extras

If you would like to output events to `.parquet` files, you can install the following ```pip install DarkNews[parquet]``` or ```pip install "DarkNews[parquet]"```.

Similarly, to output events to any `hepmc2/3` or `hepevt` formats, you can install both extras via ```pip install DarkNews[parquet,pyhepmc]``` or ```pip install "DarkNews[parquet,pyhepmc]"```.

The deep-inelastic regime needs ```pip install "DarkNews[dis]"``` and a set of parton distribution functions, which DarkNews does not bundle. Download one once with `DarkNews.pdf.install_set("CT18NNLO")`. See [Example 5](examples/Example_5_DIS.ipynb).

---

## Physics Model

DarkNews evaluates all rates from a generic low-energy Lagrangian for neutral leptons and charged fermions coupled to vector and scalar bosons. By writing the most general form of the Lagrangian, we can cover a large range of models, each corresponding to a given choice of couplings to different mediators. We consider up to 3 heavy neutral leptons, one new spin-1 and one spin-0 mediator.

In this section, we present the Lagrangian and conventions used in the code. All information contained here **supersedes** the accompanying publication. 
We use the metric $(+,-,-,-)$, $\sigma^{\mu\nu} = \frac{i}{2}[\gamma^\mu, \gamma^\nu]$, $P_{L,R} = (1 \mp \gamma^5)/2$, and the covariant derivative $D_\mu = \partial_\mu - i g\, W^a_\mu T^a - i g^\prime\, Y B_\mu - i g_D\, Q_D X_\mu$, so that a fermion of charge $Q_f$ couples to the photon as $+e\, Q_f\, A_\mu \overline{f}\gamma^\mu f$ with $e > 0$.

#### Electroweak inputs

DarkNews is built for tree level calculations and momentum transfers typically smaller than the weak scale. Since v1.1.0, we use a single convention of the low-energy parameters. The three inputs are determined by the coupling strengths as measured at low $Q^2$:

| Input | Value | Used for |
|:------|:------|:---------|
| $\alpha(0)$ | $1/137.036$ | dipole portal diagrams and the charge $e = \sqrt{4\pi\alpha(0)}$ in the kinetic-mixing coupling $e\,\epsilon$ |
| $G_F$ | $1.16638 \times 10^{-5}$ GeV$^{-2}$ | $W$ and $Z$ diagrams and the Higgs expectation value $v = (\sqrt{2} G_F)^{-1/2}$ (note that $\rho \equiv M_W^2/M_Z^2 \cos^2\theta_W = 1$) |
| $\sin^2\theta_W$ | $0.23863$ ($\overline{\rm MS}$ scheme at $Q^2 \to 0$) | The neutral-current couplings $T_3^f - 2 Q_f s_W^2$ and the $Z$-$Z^\prime$ mixing |

The masses $m_W$ and $m_Z$ enter through the propagators and through the definitions $g^2 / 8 m_W^2 = G_F/\sqrt{2}$ and $g / c_W \equiv (4\sqrt{2}\, G_F)^{1/2}\, m_Z$. 

The assumptions behind this choice are:

- The tree-level relations among the inputs, $e = g\, s_W$ and $m_W = m_Z c_W$, which hold up to radiative corrections of several percent. 
- The couplings do not run. $\alpha$ and $\sin^2\theta_W$ are fixed at their $Q^2 \to 0$ values in all regimes, including DIS.
- The kinetic mixing $\epsilon$ is defined as the mixing with the photon at low energy, so that a light $Z^\prime$ couples to the electromagnetic current as $-\epsilon\, e\, Q_f$ with $e = \sqrt{4\pi\alpha(0)}$. The diagonalization of the three-portal model is carried out at tree level in terms of the hypercharge mixing $\chi$, with $\chi = (\epsilon / c_W)\,(e / e_{\rm tree})$ and $e_{\rm tree} = g\, s_W = 0.3157$. This keeps the tree-level cancellations exact, e.g., a light $Z^\prime$ does not couple to neutral SM fermions.

Before version 1.1.0, we used the on-shell $\sin^2\theta_W = 0.22343$, $g/c_W$ from $G_F$ and $m_W$, and $e_{\rm tree}$ in the kinetic-mixing coupling. In some cases, dark photon cross sections have changed by about $\simeq 3\%$. For more, see the reports in [CHANGELOG.md](CHANGELOG.md).

#### Neutral leptons

The neutral leptons couple to the $Z$, the dark vector $Z^\prime$, the dark scalar $h^\prime$, and the photon as

$$
\mathcal{L} \supset \sum_{a < j} \left[ c_{aj}\, Z_\mu\, \overline{\nu_a} \gamma^\mu P_L N_j + d_{aj}\, Z^\prime_\mu\, \overline{\nu_a} \gamma^\mu P_L N_j + s_{aj}\, h^\prime\, \overline{\nu_a} P_R N_j + \frac{\mu^{\rm tr}_{aj}}{2}\, \overline{\nu_a} \sigma^{\mu\nu} P_R N_j\, F_{\mu\nu} \right] + {\rm h.c.},
$$

where $N_j$ is a heavy neutral lepton ($j = 4, 5, 6$), $F_{\mu\nu}$ is the photon field strength, and $\nu_a$ is a light flavor state ($a = e, \mu, \tau$) or a heavy state lighter than $N_j$. The operators mediate the decays $N_j \to \nu_a X$ and the production $\nu_a + (\rm target) \to N_j + (\rm recoil)$. For Majorana neutral leptons we include both the operator and its conjugate in the amplitude.

A few common pitfalls include: 
- $c_{aj}$ and $d_{aj}$ multiply $\gamma^\mu P_L$, not $\gamma^\mu$ or $\gamma^\mu(1-\gamma^5)$. In our convention, the Standard Model coupling of a light neutrino to the Z boson is $c_{\alpha\alpha} = g / 2 c_W$.

- The dipole term gives $\Gamma(N_{\rm Dirac} \to \nu\gamma) = |\mu^{\rm tr}|^2 m_N^3 / 16\pi$ for a Dirac $N$ and $\Gamma(N_{\rm Majorana} \to \nu\gamma) = |\mu^{\rm tr}|^2 m_N^3 / 8\pi$ for a Majorana $N$. This agrees with [Magill et al.](https://arxiv.org/abs/1803.03262), [Brdar et al.](https://arxiv.org/abs/2007.15563), [Schwetz, Zhou, and Zhu](https://arxiv.org/abs/2105.09699), and [Kamp et al](https://arxiv.org/abs/2206.07100)

- The scalar term is $s\, \overline{N} P_L \nu\, h^\prime + {\rm h.c.}$, so that it is the scalar analog of the dipole operator.

#### Charged fermions

The mediators couple to the charged fermions $f = e, \mu, u, d$ as

$$
\mathcal{L} \supset \sum_f \left[ e\, Q_f\, A_\mu\, \overline{f} \gamma^\mu f + Z_\mu\, \overline{f} \gamma^\mu \left( c_V^f - c_A^f \gamma^5 \right) f + Z^\prime_\mu\, \overline{f} \gamma^\mu \left( d_V^f - d_A^f \gamma^5 \right) f + h^\prime\, \overline{f} \left( d_S^f + i\, d_P^f \gamma^5 \right) f \right],
$$

with all couplings real, so that the Lagrangian is Hermitian. In the Standard Model, $c_V^f = \frac{g}{2 c_W}\left(T_3^f - 2 Q_f s_W^2\right)$ and $c_A^f = \frac{g}{2 c_W} T_3^f$. We assume lepton flavor universality in vector and axial vector couplings. The lepton-scalar couplings are (`dmuS`, `dmuP`) and default to those of electrons in the generic model. The nucleon vector couplings are given by $c_V^p = 2 c_V^u + c_V^d$ and $c_V^n = c_V^u + 2 c_V^d$, and can also be set directly in the generic model. We do not include couplings to heavier quarks.

| Coupling | Input parameter (example) |
|:---------|:--------------------------|
| $c_{aj}$, $d_{aj}$, $s_{aj}$ | `c_mu4`, `d_mu4`, `s_mu4` |
| $\mu^{\rm tr}_{aj}$ | `mu_tr_mu4` |
| $c_V^f$, $c_A^f$ | `ceV`, `ceA`, `cuV`, `cuA`, `cdV`, `cdA` |
| $d_V^f$, $d_A^f$ | `deV`, `deA`, `duV`, `duA`, `ddV`, `ddA` |
| $d_S^f$, $d_P^f$ | `deS`, `deP`, `dmuS`, `dmuP`, `duS`, `duP`, `ddS`, `ddP` |
| nucleons | `cprotonV`, `dneutronA`, `dprotonS`, ... |

In the generic model (`GenericHNLModel`), all of these are inputs. The default $Z$ couplings of charged fermions are the Standard Model values. For all other couplings, the default is zero.

#### Three-portal model

The three-portal model (`ThreePortalModel`) extends the Standard Model by a dark gauge boson $X_\mu$ of a $U(1)_D$ symmetry, a dark scalar, and neutral leptons. A single one of the neutral lepton flavor states, $\nu_D$, carries dark charge. Before diagonalization,

$$
\mathcal{L} = \mathcal{L}_{\rm SM} - \frac{1}{4} X_{\mu\nu} X^{\mu\nu} - \frac{\sin\chi}{2}\, B_{\mu\nu} X^{\mu\nu} + \frac{m_X^2}{2}\, X_\mu X^\mu + \epsilon_Z\, m_Z^2\, Z^0_\mu X^\mu + g_D\, X_\mu\, \overline{\nu_D} \gamma^\mu P_L \nu_D - \lambda_{\Phi H}\, |\Phi|^2 |H|^2 + \mathcal{L}_{\Phi} + \mathcal{L}_{\nu\text{-mass}} ,
$$

where $B_{\mu\nu}$ is the hypercharge field strength and $Z^0_\mu = c_W W^3_\mu - s_W B_\mu$. The three portals are the kinetic mixing $\chi$, the Higgs portal $\lambda_{\Phi H}$, and the neutrino mixing contained in $\mathcal{L}_{\nu\text{-mass}}$. The term in $\epsilon_Z$ is an optional $Z$-$X$ mass mixing. The kinetic mixing is quoted as $\epsilon$, the mixing with the low-energy photon (see the electroweak inputs above). At tree level $\epsilon = c_W \chi$ and, to first order, $-\frac{\sin\chi}{2} B_{\mu\nu}X^{\mu\nu} = -\frac{\epsilon}{2} F_{\mu\nu}X^{\mu\nu} + \frac{\epsilon\, t_W}{2} Z^0_{\mu\nu}X^{\mu\nu}$. DarkNews does not assume a specific form for $\mathcal{L}_{\Phi}$ and $\mathcal{L}_{\nu\text{-mass}}$. So the couplings of neutral leptons and scalars enter through the mixing matrix $U$ and the scalar mixing angle $\theta$.

*Gauge sector.* The kinetic term is made canonical by $B_\mu \to B_\mu - t_\chi X_\mu$ and $X_\mu \to X_\mu / c_\chi$. The mass matrix of $(Z^0, X)$ is then diagonalized by $Z^0 = c_\beta Z - s_\beta Z^\prime$ and $X = s_\beta Z + c_\beta Z^\prime$, with

$$
\tan 2\beta = \frac{2 \left( s_W t_\chi + \epsilon_Z / c_\chi \right)}{1 - s_W^2 t_\chi^2 - \left( m_X / m_Z c_\chi \right)^2 - 2 \epsilon_Z s_W t_\chi / c_\chi} ,
$$

and $|\beta| \leq \pi/4$ (fixed in v1.1.0), so that $\beta \to 0$ when the mixing vanishes. The photon is unaffected. In terms of the currents $J_3^\mu = \sum_f T_3^f\, \overline{f}\gamma^\mu P_L f$ (including the active neutrinos), $J_{\rm EM}^\mu = \sum_f Q_f\, \overline{f}\gamma^\mu f$, and $J_D^\mu = \overline{\nu_D}\gamma^\mu P_L \nu_D$,

$$
\mathcal{L} \supset e\, A_\mu J_{\rm EM}^\mu + Z_\mu \left[ \frac{g}{c_W} \left( c_\beta + s_\beta s_W t_\chi \right) J_3^\mu - \frac{g}{c_W} \left( c_\beta s_W^2 + s_\beta s_W t_\chi \right) J_{\rm EM}^\mu + \frac{g_D\, s_\beta}{c_\chi}\, J_D^\mu \right] + Z^\prime_\mu \left[ \frac{g}{c_W} \left( c_\beta s_W t_\chi - s_\beta \right) J_3^\mu - \frac{g}{c_W} \left( c_\beta s_W t_\chi - s_\beta s_W^2 \right) J_{\rm EM}^\mu + \frac{g_D\, c_\beta}{c_\chi}\, J_D^\mu \right] .
$$

The couplings of the charged fermions to the $Z^\prime$ are therefore

$$
d_V^f = \frac{g}{2 c_W} \left[ \left( c_\beta s_W t_\chi - s_\beta \right) T_3^f - 2 Q_f \left( c_\beta s_W t_\chi - s_\beta s_W^2 \right) \right], \qquad d_A^f = \frac{g}{2 c_W} \left( c_\beta s_W t_\chi - s_\beta \right) T_3^f ,
$$

and $c_V^f$, $c_A^f$ follow in the same way from the $Z$ bracket. For a light $Z^\prime$ with kinetic mixing only, $\beta \simeq s_W \chi$ and

$$
d_V^f \simeq - e\, \epsilon\, Q_f, \qquad d_A^f \simeq 0, \qquad \text{i.e.,} \quad \mathcal{L} \supset - \epsilon\, e\, Z^\prime_\mu J_{\rm EM}^\mu ,
$$

which is $+e\epsilon$ for the electron, $-e\epsilon$ for the proton, and zero for the neutron. Here $e = \sqrt{4\pi\alpha(0)}$, by the definition of $\epsilon$.

*Neutral leptons.* The flavor states are $\nu_\alpha = \sum_i U_{\alpha i}\, \nu_i$ and $\nu_D = \sum_i U_{D i}\, \nu_i$, with $\nu_{i \geq 4} \equiv N_i$. In the mass basis the currents contain $C_{ij} = \sum_\alpha U^*_{\alpha i} U_{\alpha j}$ and $D_{ij} = U^*_{D i} U_{D j}$, and

$$
c_{ij} = \frac{g}{2 c_W} \left( c_\beta + s_\beta s_W t_\chi \right) C_{ij} + \frac{g_D\, s_\beta}{c_\chi}\, D_{ij}, \qquad d_{ij} = \frac{g}{2 c_W} \left( c_\beta s_W t_\chi - s_\beta \right) C_{ij} + \frac{g_D\, c_\beta}{c_\chi}\, D_{ij} .
$$

Unitarity, $C_{ij} + D_{ij} = \delta_{ij}$, fixes the couplings of a light flavor $\alpha$ to a heavy state $N$ to have opposite signs for the two currents. To leading order in the mixings,

$$
c_{\alpha N} \simeq \frac{g}{2 c_W}\, U_{\alpha N}, \qquad d_{\alpha N} \simeq - g_D\, U_{\alpha N}\, |U_{D N}|^2, \qquad d_{N N} \simeq g_D\, |U_{D N}|^2 .
$$

*Scalar sector.* After symmetry breaking, the Higgs portal mixes the Standard Model Higgs $h^0$ with the dark scalar $\varphi^0$: $h^0 = c_\theta\, h + s_\theta\, h^\prime$ and $\varphi^0 = - s_\theta\, h + c_\theta\, h^\prime$. The Higgs couples as $-\frac{m_f}{v}\, h^0\, \overline{f} f$ with $v \simeq 246$ GeV, so that

$$
\mathcal{L} \supset - s_\theta \sum_f \frac{m_f}{v}\, h^\prime\, \overline{f} f \quad \Rightarrow \quad d_S^f = - s_\theta\, \frac{m_f}{v}, \qquad d_P^f = 0, \qquad d_S^{p,n} = - s_\theta\, \frac{f_N\, m_N}{v} ,
$$

with $f_N \simeq 0.3$ the Higgs-nucleon coupling. The couplings of the neutral leptons to the scalar and to the photon, $s_{aj}$ and $\mu^{\rm tr}_{aj}$, are inputs of the model.

The rederivation of the matrix elements from the Lagrangians above can be found in the [`mathematica`](mathematica) folder.

---

## Usage

A lot of information on the usage of the generator is provided by the example Jupyter notebooks in the repository.

You can download example notebooks from the repository's folder `examples/`, or simply run

- ```dn_get_examples```
to download the examples folder in the current directory (requires git version >=2.19).

The main usage of DarkNews is covered in depth in the notebook **`Example_0_start_here.ipynb`**.
We encourage you to read through the cells of the notebook.

#### Command line functionality

It is possible to run the generator through the script `bin/dn_gen`, passing the parameters as options.

```sh
dn_gen --mzprime=1.25 --m4=0.140 --neval=1000 --HNLtype=dirac --loglevel=INFO
```

Run `dn_gen --help` to inspect the meaning of each parameter.

#### Scripting functionality

It is possible to run the generator by creating an instance of the `DarkNews.GenLauncher.GenLauncher` class and calling its `run` method.

```python
from DarkNews import GenLauncher
gen_object = GenLauncher(mzprime=1.25, m4=0.140, neval=1000, HNLtype="dirac")
gen_object.run(loglevel="INFO")
```

The parameters are passed directly while instantiating the `GenLauncher` object.
Some parameters (`loglevel`, `verbose`, `logfile`, `path`, `overwrite_path`) related to the run itself can be passed also within the call of the `run()` method.

---

## Output

### Generated events dataframe

If the argument `pandas = True` (as it is by default), a dataframe containing the generated events is saved in the directory tree.

The dataframe is multi-indexed, where the second column is empty, then there is only the first index.  
All dataframes contain the following process:

$\nu$ (`P_projectile`) + $\mathcal{H}$ (`P_target`) $\to$ $N_{\rm i}$ (`P_decay_N_parent`) + $\mathcal{H}$ (`P_recoil`)

which can be followed by a decay into di-leptons if `decay_product=e+e-` or `decay_product=mu+mu-`:

$N_i$ (`P_decay_N_parent`) $\to$ $N_j$(`P_decay_N_daughter`) + $\ell^+$ (`P_decay_ell_plus`) + $\ell^-$ (`P_decay_ell_minus`)

where $\ell = \{e, \mu\}$, or if `decay_product='photon'`:

$N_i$ (`P_decay_N_parent`) $\to$ $N_j$(`P_decay_N_daughter`) + $\gamma$ (`P_decay_photon`). Only one of the above decays is allowed per generation.

Here follows a complete description of the pandas dataframe:

| **Column**            | **Subcolumn** |**type**  | **description**|
|:--------------------------|:--------:|:--------:|:-----------------------------------|
| **P\_projectile**         | 0, 1, 2, 3  | `float`  | 4-momenta of beam neutrino |
| **P\_decay\_N\_parent**   | 0, 1, 2, 3  | `float`  | 4-momenta of HNL\_parent |
| **P\_target**             | 0, 1, 2, 3  | `float`  | 4-momenta of nucleus |
| **P\_recoil**             | 0, 1, 2, 3  | `float`  | 4-momenta of recoiled nucleus |
| **P\_decay\_photon**      | 0, 1, 2, 3  | `float`  | 4-momenta of photon (if it exists)|
| **P\_decay\_ell\_minus**  | 0, 1, 2, 3  | `float`  | 4-momenta of e- (if it exists)|
| **P\_decay\_ell\_plus**   | 0, 1, 2, 3  | `float`  | 4-momenta of e+ (if it exists)|
| **P\_decay\_N\_daughter** | 0, 1, 2, 3  | `float`  | 4-momenta of HNL\_daughter / nu\_daughter |
| **pos_scatt**             | 0, 1, 2, 3  | `float`  | upscattering position|
| **pos_decay**             | 0, 1, 2, 3  | `float`  | decay position of primary particle (N\_parent). No secondary decay position is saved. |
| **w\_decay\_rate\_0**     | <!-- --> | `float`  | Weight of the decay rate of primary unstable particle: $\sum_i w_i = \Gamma_N$ |
| **w\_decay\_rate\_1**     | <!-- --> | `float`  | Weight of the decay rate of secondary unstable particle: $\sum_i w_i = \Gamma_X$ |
| **w\_event\_rate**        | <!-- --> | `float`  | Weight for the event rate: $\sum_i w_i$ = event rate |
| **w\_flux\_avg\_xsec**    | <!-- --> | `float`  | Weight of the flux averaged cross section: $\sum_i w_i = \int \sigma \, \phi \, dE \times$ exposure |
| **target**                | <!-- --> | *string* | Name of the target object, it will typically be a nucleus |
| **target\_pdgid**         | <!-- --> | `int`    | PDG id of the target |
| **scattering\_regime**    | <!-- --> | *string* | Regime can be coherent, p-el, n-el, or DIS |
| **helicity**              | <!-- --> | *string* | Helicity process: can be flipping or conserving; flipping is suppressed |
| **underlying\_process**   | <!-- --> | *string* | String of the underlying process, e.g, "nu(mu) + proton_in_C12 -> N4 +  proton_in_C12 -> nu(mu) + e+ + e- + proton_in_C12" |

#### Additional Attributes

The pandas DataFrame also contains several useful information in `attrs`. They can be accessed via

```python
df.attrs['foo']
```

and are specific to the generation run. The attributes are detailed below:

| **Attrs**            | **type**  | **description**|
|:--------------------------|:--------:|:-----------------------------------|
| **experiment**         | `DarkNews.detector.Detector()`  | The experiment class of DarkNews containing all information on the experimental setup, including neutrino fluxes, targets, exposure, and geometry (if implemented). |
| **model**   | `DarkNews.model.HNLModel()`  | The model class of DarkNews with all the couplings and vertices calculated from the user input. |
| **data_path**   | *string*  | The path used to save the generation outputs. |
| **N{i}_ctau0**   | *float*  | The proper decay length of the i-th HNL in *centimeters* used in the generation of events, with `i`={4,5,6}. |

---

## Input

### List of parameters

This is an exhaustive list of the parameters that can be passed to the program.
They can be passed in the command line mode by prepending `--` to the name.
This summary can also be accessed by running

```sh
dn_gen --help
```

The first column is the name of the parameter, the second is the type or the list of allowed values, the third is a brief explanation and the fourth is the default.
Parameters marked as *internal* can not be specified as they are automatically computed on the basis of other parameters.

#### Physics parameters

##### Dark sector spectrum

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:------------|:-----------------------:|:----------------------------|-------------:|
| **mzprime** | `float`                 | Mass of $Z^\prime$                  | 1.25         |
| **m4**      | `float`                 | Mass of the fourth neutrino | 0.14         |
| **m5**      | `float`                 | Mass of the fifth neutrino  | `None`       |
| **m6**      | `float`                 | Mass of the sixth neutrino  | `None`       |
| **HNLtype**  | `["dirac", "majorana"]` | Dirac or majorana           | `"majorana"` |

##### Mixings

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:----------|:--------:|:----|----------:|
| **ue4**   | `float`  |     | 0.0       |
| **ue5**   | `float`  |     | 0.0       |
| **ue6**   | `float`  |     | 0.0       |
| **umu4**  | `float`  |     | 0.0016202 |
| **umu5**  | `float`  |     | 0.0033912 |
| **umu6**  | `float`  |     | 0.0       |
| **utau4** | `float`  |     | 0.0       |
| **utau5** | `float`  |     | 0.0       |
| **utau6** | `float`  |     | 0.0       |
| **ud4**   | `float`  |     | 1.0       |
| **ud5**   | `float`  |     | 1.0       |
| **ud6**   | `float`  |     | 1.0       |

##### Couplings

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:-------------------|:-------:|:-------------------------------------------------------------------------------|-----------:|
| **gD**             | `float` | $U(1)_d$ dark coupling $g_D$                                   | 1.0        |
| **alphaD**         | `float` | $U(1)_d$ $\alpha_{\rm dark} = g_D^2 / 4\pi$ | *internal* |
| **epsilon**        | `float` | $\epsilon$                                                                      | 0.01       |
| **epsilon2**       | `float` | $\epsilon^2$                                                          | *internal* |
| **alpha_epsilon2** | `float` | $\alpha_{\rm QED} \cdot \epsilon^2$                             | *internal* |
| **chi**            | `float` | Kinetic mixing parameter                                                       | `None`     |

##### Transition magnetic moment

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:---------------|:--------:|:---------------|----:|
| **mu_tr_e4**       | `float` | TMM mu_tr_e4   | 0.0 |
| **mu_tr_e5**       | `float` | TMM mu_tr_e5   | 0.0 |
| **mu_tr_e6**       | `float` | TMM mu_tr_e6   | 0.0 |
| **mu_tr_mu4**      | `float` | TMM mu_tr_mu4  | 0.0 |
| **mu_tr_mu5**      | `float` | TMM mu_tr_mu5  | 0.0 |
| **mu_tr_mu6**      | `float` | TMM mu_tr_mu6  | 0.0 |
| **mu_tr_tau4**     | `float` | TMM mu_tr_tau4 | 0.0 |
| **mu_tr_tau5**     | `float` | TMM mu_tr_tau5 | 0.0 |
| **mu_tr_tau6**     | `float` | TMM mu_tr_tau6 | 0.0 |
| **mu_tr_44**       | `float` | TMM mu_tr_44   | 0.0 |
| **mu_tr_45**       | `float` | TMM mu_tr_45   | 0.0 |
| **mu_tr_46**       | `float` | TMM mu_tr_46   | 0.0 |
| **mu_tr_55**       | `float` | TMM mu_tr_54   | 0.0 |
| **mu_tr_56**       | `float` | TMM mu_tr_55   | 0.0 |
| **mu_tr_56**       | `float` | TMM mu_tr_66   | 0.0 |

##### Experiment

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:--------|:--------:|:-----------------------------------------------------------------|------------------:|
| **experiment** | `string` | The experiment to consider: see [this section](#the-experiments) | `"miniboone_fhc"` |

##### Monte-Carlo scope

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:---------------|:------:|:------------------------------------------|--------:|
| **scattering_regimes** | `list` | Regimes to generate, among `"coherent"`, `"p-el"`, `"n-el"`, and `"DIS"`. This is the preferred way to choose them | `None` |
| **dis_pdf**    | `string` | Name of the parton distribution set, required by the `"DIS"` regime. The Python interface also takes a `DarkNews.pdf.PDFSet` | `None` |
| **nopelastic** | `bool` | Do not generate proton elastic events (kept for backward compatibility) | `False` |
| **nocoh**      | `bool` | Do not generate coherent events (kept for backward compatibility) | `False` |
| **include_nelastic** | `bool` | Generate neutron elastic events (kept for backward compatibility) | `False` |
| **noHC**       | `bool` | Do not include helicity conserving events | `False` |
| **noHF**       | `bool` | Do not include helicity flipping events   | `False` |
| **decay_products** | `["e+e-","mu+mu-","photon"]` | Decay process of interest | "e+e-" |
| **enforce_prompt** | `bool` | Force particles to decay promptly | `False` |
| **nu_flavors**     | `["nu_e","nu_mu","nu_tau","nu_e_bar","nu_mu_bar","nu_tau_bar"]` | Projectile neutrino | `["nu_mu"]` |
| **sample_geometry**     | `sample_geometry` | Whether to sample the detector geometry using DarkNews. If False or a geometry function is not found, the upscattering position is assumed to be (0,0,0,0). | `True` |

`scattering_regimes` is used as given. If it is not set, DarkNews generates coherent and proton-elastic events, and the three older switches apply: `nocoh` and `nopelastic` remove a regime, and `include_nelastic` adds neutron-elastic events. The DIS regime is only generated on request, since it needs a set of parton distribution functions (see [Installation](#installation)). For instance, to generate all four regimes at MINERvA for the dipole portal,

```sh
dn_gen --experiment minerva_me_fhc --m4 1.0 --mu_tr_mu4 1e-6 --Umu4 0 --epsilon 0 --decay_product photon --scattering_regimes coherent p-el n-el DIS --dis_pdf CT18NNLO
```

or, in Python,

```python
from DarkNews import GenLauncher

gen = GenLauncher(
    experiment="minerva_me_fhc", m4=1.0, mu_tr_mu4=1e-6, Umu4=0.0, epsilon=0.0, decay_product="photon",
    scattering_regimes=["coherent", "p-el", "n-el", "DIS"], dis_pdf="CT18NNLO",
)
df = gen.run()
```

#### Code behavior options

##### Verbose

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:------------|:---------------------------------------:|:---------------------------------------------|---------:|
| **loglevel**     | `["INFO", "WARNING", "ERROR", "DEBUG"]` | Logging level                                | `"INFO"` |
| **verbose** | `bool`                                  | Verbose for logging                          | `False`  |
| **logfile** | `string`                                | Path to log file; if not set, use std output | `None`   |

##### `vegas` integration arguments

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:-----------------|:-----:|:---------------------------------------------|------:|
| **neval**        | `int` | Number of evaluations of integrand           | 10000 |
| **nint**         | `int` | Number of adaptive iterations                | 20    |
| **neval_warmup** | `int` | Number of evaluations of integrand in warmup | 1000  |
| **nint_warmup**  | `int` | Number of adaptive iterations in warmup      | 10    |
| **seed**         | `int` | numpy random number generator seed used in vegas      | None    |

##### Output formats

|<!-- -->|<!-- -->|<!-- -->|<!-- -->|
|:------------------|:--------:|:-----------------------------------------------------------------------|--------:|
| **pandas**        | `bool`   | Save `pandas.DataFrame` as `.pckl` file                                | `True`  |
| **parquet**       | `bool`   | Save `pandas.DataFrame` as `.parquet` file (engine=pyarrow)            | `False`  |
| **numpy**         | `bool`   | Save events in `.npy` files                                            | `False` |
| **hepevt**        | `bool`   | If true, print events to HEPEVT-formatted text files (does not save event weights) | `False` |
| **hepevt_legacy**        | `bool`   | If true, print events to a legacy HEPEVT format (saving weights next to the number of particle in the event and without linebreaks in particle entries) | `False` |
| **hepmc2** | `bool`   | If true, prints events to HepMC2 format. | `False` |
| **hepmc3** | `bool`   | If true, prints events to HepMC3 format. | `False` |
| **hep_unweight** | `bool`   | Unweigh events when printing in HEPEVT format (needs large statistics) | `False` |
| **unweighted_hep_events** | `int`   | number of unweighted events to accept in any of the standard HEP formats. Has to be much smaller than neval for unweight procedure to work. | 100 |
| **sparse**        | `int`   | Specify the level of sparseness of the internal dataframe and output. Not supported for HEPevt. Allowed values are 0--3, where: </br> `0`: keep all information, including event-by-event descriptions; </br> `1`: keep all particle momenta, scattering and decay positions, and all weights; </br> `2`: keep only neutrino energy (or 4-momentum in HEPMC/EVT), visible decay products and unstable particle momenta, scattering and decay positions, and all weights; </br> `3`: keep only neutrino energy (or 4-momentum in HEPMC/EVT), visible decay products and unstable particle momenta, and all weights; </br> `4`: keep only neutrino energy (or 4-momentum in HEPMC/EVT), unstable particle momenta, visible decay products momenta, and w_event_rate. </br> Metadata is always kept if output is pickled. | `0`  |
| **path**          | `string` | Path where to save run's outputs                                       | `"./"`  |
| **make_summary_plots** | `bool` | if True, generates summary plots of kinematics in the `path` | `False`  |

### Specify parameters via a file

It is possible to specify the parameters through a file, instead of writing each one as an option for the command line functionality or as an argument of `GenLauncher` instance.
The parameter file should be provided as the argument `param_file` of `GenLauncher` or via the option `--param-file` of the command line interface.

A template file [`template_parameters_file.txt`](examples/template_parameters_file.txt) can be found in [in the `examples` directory](examples/).
In the following there are the main rules to specify the parameters:

- every line should be in the form of an assignment statement

```rst
<variable_name> = <variable_value>
```

- comments can be specified with with `"#"`

- the different parameters can be specified with:
  - string: by encapsulating each string with double or single quotes `"<string>"` or `'<string>'` are equivalent, the escape character is `\` (backslash).
  - booleans: by writing `True` or `False` (it is case insensitive)
  - mathematical expression (which will results in `float` or `int` numbers): see section below
  - lists: by encapsulating them into square brackets, separating each element with a comma; elements can be string, numbers, mathematical expressions or all of them together.
- When using mathematical expression, the following rules should be applied:
  - numbers can be specified as usual: `5` is integer, `5.0` is float (but `5.` will result in an error), `5e10` is the float number $5\times 10^{10}$
  - `+`, `-`, `*`, `/` are the usual mathematical operators;
  - `^` is used to make powers (do not use `**`);
  - it is possible to use round brackets `(` and `)`
  - `e` (case-insensitive, isolated: not inside float numbers) is understood as python `math.e = 2.718281828`
  - `pi` (case-insensitive) is understood as `math.pi = 3.1415926535`
  - `sin(<expr>)`, `cos(<expr>)`, `tan(<expr>)` are the usual trigonometric functions
  - `exp(<expr>)` is the usual exponentiation
  - `abs(<expr>)` is the absolute value
  - `sgn(<expr>) = -1` if `<expr> < -1e-100`, `+1` if `<expr> > 1e-100`, `0` otherwise
  - `trunc(<expr>)` returns the truncated float `<expr>` to integer
  - `round(<expr>)` is the integer part of the float number `<expr>`
  - `sum(<list>)` will sum each element of the list, returning a float number
  - any other string is intended as a variable which must have been previously defined (the file is scanned from top to bottom)
  - in general it is possible to define any kind of variable, independently on those that will be actually used by the program, following the usual conventions for the variable name (use only letters, digits and underscores). Moreover, it's not possible to name variables after program-defined names, as for example the name of the functions.

##### Example 1

The following lines

```rst
hbar = 6.582119569e-25 # GeV s
c = 299792458.0 # m s^-1
```

will define two variables, named `hbar` and `c` with their values.

##### Example 2

It is possible to write

```rst
a_certain_constant = hbar * c
```

to define a variable named `a_certain_constant` with the value of the product between the pre-defined `hbar` and `c` variables from the example above.

##### Example 3

It is possible to write any kind of possible expression, for example

```rst
a_variable = c^2 * 3.2e-4 / sin(PI/7) + 12 * exp( -2 * abs(hbar) )
```

obtaining a new variable `a_variable` with the value of 66285419633555.3

##### Example 4

The line

```rst
path = "my_directory/projects/this_project"
```

defines the `path` variable, stored as the string `"my_directory/projects/this_project"`.

##### Example 5

The following lines are defining booleans (they are case insensitive), used to set the various switches:

```rst
pandas = True
numpy = false
```

### The experiments

The experiment to use can be specified in two ways through the `experiment` argument (or `--experiment` option accordingly):

1. specifying a keyword for a pre-defined experiment among:
    - DUNE near detector FHC (`"dune_nd_fhc"`)
    - DUNE near detector RHC (`"dune_nd_rhc"`)
    - SBND detector (`"sbnd"`)
    - SBND dirt-cylinder (`"sbnd_dirt"`)
    - SBND dirt-cone (`"sbnd_dirt_cone"`)
    - MicroBooNE detector (`"microboone"`)
    - MicroBooNE detector TPC volume only (`"microboone_tpc"`)
    - MicroBooNE dirt-cone (`"microboone_dirt"`)
    - MINERvA detector low-energy NuMI FHC (`"minerva_le_fhc"`)
    - MINERvA detector medium-energy NuMI FHC (`"minerva_me_fhc"`)
    - MINERvA detector medium-energy NuMI RHC (`"minerva_me_rhc"`)
    - MiniBooNE detector FHC (`"miniboone_fhc"`)
    - MiniBooNE dirt-cone FHC (`"miniboone_fhc_dirt"`)
    - ICARUS detector (`"icarus"`)
    - ICARUS dirt-cone (`"icarus_dirt"`)
    - MiniBooNE detector RHC (`"miniboone_rhc"`)
    - MiniBooNE dirt-cone RHC (`"miniboone_rhc_dirt"`)
    - MINOS low-energy NuMI FHC (`"minos_le_fhc"`)
    - T2K ND280 detector FHC (`"nd280_fhc"`)
    - NOVA low-energy NuMI FHC (`"nova_le_fhc"`)
    - FASERnu detector (`"fasernu"`)
    - NuTeV FHC (`"nutev_fhc"`)


2. specifying the file path of an experiment file: every file should be specified using the same rules as for the parameters file, listed in [the previous section](#specify-parameters-via-a-file).
A template file [`template_custom_experiment.txt`](examples/template_custom_experiment.txt) can be found in [in the `examples` directory](examples/).
The following parameters must be present (in general it is possible to specify any number of parameters, but only the ones below would be relevant).

|<!-- -->|<!-- -->|<!-- -->|
|:-----------------------------|:-----------------:|:-----------------------------------------------------------------------------------------------------------|
| **name**                     | `string`          | Name of the experiment (your are free to use capital letters, when needed)                                 |
| **fluxfile**                 | `string`          | Path of the fluxes file with respect to the experiment file directory                                      |
| **flux_norm**                | `float`           | Flux normalization factor: **all fluxes should be normalized so that the units are nus/cm$^2$/GeV/POT**  |
| **erange**                   | list of `float`   | Neutrino energy range `[<min>, <max>]` in GeV                                                              |
| **nuclear_targets**          | list of `string`  | Detector materials in the form of `"<element_name><mass_number>"` (e.g. `"Ar40"`)                          |
| **fiducial_mass**            | `float`           | Fiducial mass in tons                                                                                      |
| **fiducial_mass_per_target** | list of `float`   | Fiducial mass for each target in the same order as the `nuclear_targets` parameter                         |
| **POTs**                     | `float`           | Protons on target                                                                                          |

#### Detector geometries

The only geometries currently implemented in DarkNews are:

- MiniBooNE: a sphere with origin (0,0,0,0) and radius 574.6 cm.
- SBND: a box with sides 4m x 4m x 5m.
- MicroBooNE: the geometry of the cryostat. This is just a junction of a tube with two spherical caps.

Times of interactions are always set to 0, and any additional delay due to the N lifetime is taken in to account. All other experiments spit out events with spatial coordinates (0,0,0).

### Additional information on the generator engine

DarkNews relies on vegas to integrate and sample differential cross sections and decay rates.
The main point of contact with vegas is through the ```vegas.Integrator``` class, which will receive the DarkNews integrands (e.g. ```DarkNews.integrands.UpscatteringHNLDecay()```), whose ```__call__()``` method will compute the differential rates.

It is possible to set a seed for numpy's random number with the ```--seed``` argument, which accepts integer values. This integer seed is then passed to ```numpy.random.default_rng()```, which will then be used by ```vegas``` as its random number generator. By default, vegas uses numpy's random number generator ``numpy.random.random()```, which is based on the Mersenne Twister pseudo-random number generator method.

The reproducibility of the generator output (i.e., same vegas samples) is only guaranteed for the same parameters and number of integrand evaluations, which effectively means that the user has to specify the same scope, model parameters, as well as the same number of neval, nint, neval_warmup and nint_warmup.

## AI usage

Parts of this repository were written with the help of an AI assistant (Claude).

The physics of versions up to 1.0 (amplitudes, phase space, and decay rates) was derived independently, as described in the accompanying paper.

In version 1.1, the matrix elements were re-derived and repackaged with Claude in the notebooks located in [`mathematica`](mathematica) folder. The results are checked against version 1.0, with explicit spinor calculations, and against some textbook formulas in the tests. The differences with respect to version 1.0 are discussed in [CHANGELOG.md](CHANGELOG.md) and include minor corrections, including a new minus sign in the $Z$-$Z^\prime$ interference term in scattering, the addition of dipole-vector and $W$-scalar intereference terms, and how couplings and electroweak inputs are assigned/handled.
Claude also found a bug in the mass-mixed $Z^\prime$ scenario related to the range of `beta`.
Most of these are irrelevant for applications of DarkNews. 
The largest shift was the consistent electroweak inputs which shifts dark photon benchmarks by about 3 to 4%.

Claude was used to modernize the package structure, versioning, deployment, and installation, as well as used for a fair amount of minor debugging.

## To-do

<!-- [NOTES.md](NOTES.md) discuss future improvements and preliminary tests of possible new features.  -->
Some known limitations and ideas include:

* Standard Model limit: `m4 = 0`, CEvNS, and neutrino-electron scattering (issue #26).

* s-channel $W$ diagram in nuebar-e scattering not implemented.

* Dipole amplitudes on neutrons lose precision at high energy. Likely this requires some cleverer expressions for the cross section or evaluation at the amplitude level.

* HEPevt and HepMC output: HNL and daughter neutrinos produced by antineutrinos not labeled as antiparticles.

* Helicity frame: propagate the HNL polarization vector not just $h=\pm$.

* On-shell mediator decays are generated isotropically.

* PR #39: guards for on-shell flags when the mediator coupling is zero

* running of $\alpha$ and of $\sin^2\theta_W$ with $Q^2$. This likely matters for DIS and for heavy $m_{Z^\prime}$ . We already have `const.runningAlphaQED` but not used.Same for neutral-current couplings and $\rho \neq 1$.

* scheme dependence of kinetic and mass mixing.

* Nucleon neutral-current form factors should include strange-quark contribution. Might want to experiment with different axial mass and couplings.