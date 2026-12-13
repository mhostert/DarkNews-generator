#!/usr/bin/env python3
"""Build script for the Cython extensions of DarkNews.

All project metadata lives in ``pyproject.toml`` (PEP 621). This file only
exists to declare the C extensions, which setuptools cannot express purely
declaratively. Cython and numpy are guaranteed to be present at build time by
``[build-system].requires`` in pyproject.toml.

  * DarkNews.Cfourvec is required.
  * DarkNews.kernels._upscattering_c and DarkNews.kernels._decay_c are the compiled
    matrix-element kernels. Their sources are written here from the Python kernels by
    DarkNews/kernels/cython_source.py. They are optional: if they cannot be generated or
    compiled, the installation proceeds and DarkNews uses the Python kernels.
"""

import runpy
import warnings
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

DIRECTIVES = {"language_level": "3", "embedsignature": True}

extensions = cythonize(
    [
        Extension(
            "DarkNews.Cfourvec",
            ["src/DarkNews/Cfourvec.pyx"],
            include_dirs=[np.get_include()],
        ),
    ],
    compiler_directives=DIRECTIVES,
)

try:
    kernels = Path("src/DarkNews/kernels")
    # run as a script file: the DarkNews package cannot be imported before its extensions exist
    sources = runpy.run_path(str(kernels / "cython_source.py"))["write_sources"](kernels)
    extensions += cythonize(
        [Extension(f"DarkNews.kernels.{path.stem}", [path.as_posix()], optional=True) for path in sources],
        compiler_directives=DIRECTIVES,
    )
except Exception as error:  # the Python kernels are a complete substitute
    warnings.warn(f"DarkNews: the compiled kernels will not be built ({type(error).__name__}: {error}). The Python kernels will be used.")

if __name__ == "__main__":
    setup(ext_modules=extensions, include_dirs=[np.get_include()])
