#!/usr/bin/env python3

import os
import sys

import pytest

from DarkNews import scripts


def test_dn_gen():
    """test_scripts check that dn scripts run and produce the output desired"""
    # dark photon
    os.system('dn_gen --path="./test_script_v1" --HNLtype="majorana" --make_summary_plots')

    filename = "test_script_v1/data/miniboone_fhc/3plus1/m4_0.15_mzprime_1.25_majorana/pandas_df.pckl"
    assert os.path.exists(filename), f"Could not find dn_gen output in {filename}"
    plots_path = "test_script_v1/data/miniboone_fhc/3plus1/m4_0.15_mzprime_1.25_majorana/summary_plots"
    assert os.path.exists(plots_path), f"Could not find summary plots in {plots_path}"

    # now for TMM
    os.system('dn_gen --path="./test_script_v2" --HNLtype="majorana" --decay_product="photon" --mu_tr_mu4=1e-6 --make_summary_plots')

    filename = "test_script_v2/data/miniboone_fhc/3plus1/m4_0.15_mzprime_1.25_mu_tr_mu4_1e-06_majorana/pandas_df.pckl"
    assert os.path.exists(filename), f"Could not find dn_gen output in {filename}"
    plots_path = "test_script_v2/data/miniboone_fhc/3plus1/m4_0.15_mzprime_1.25_mu_tr_mu4_1e-06_majorana/summary_plots"
    assert os.path.exists(plots_path), f"Could not find summary plots in {plots_path}"


def test_python_call_to_dngen():
    sys.argv = [sys.argv[0]]
    scripts.dn_gen()


@pytest.mark.skip(reason="Still need to find a way to set up git for venvs")
def test_examples_download():
    os.system("dn_get_examples")
    assert os.path.exists("DarkNews-examples"), "Could not find DarkNews-examples/ after running dn_get_examples"


def _scope_parser():
    import argparse

    import DarkNews.parsing_tools as pt
    from DarkNews.GenLauncher import GenLauncher

    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS)
    pt.add_scope_arguments(parser, GenLauncher(loglevel="ERROR"))
    return parser


def test_dn_gen_takes_the_scattering_regimes_and_the_pdf_set():
    """--scattering_regimes is a list of regimes in any letter case, and --dis_pdf is the name of a set."""
    args = vars(_scope_parser().parse_args(["--scattering_regimes", "coherent", "dis", "N-el", "--dis_pdf", "CT18NNLO"]))
    assert args == {"scattering_regimes": ["coherent", "DIS", "n-el"], "dis_pdf": "CT18NNLO"}

    # not given: the launcher keeps its defaults
    assert vars(_scope_parser().parse_args([])) == {}

    with pytest.raises(SystemExit):
        _scope_parser().parse_args(["--scattering_regimes", "resonant"])


def test_scattering_regimes_are_used_as_given(tmp_path):
    """An explicit list decides the regimes. Without it, the older switches do."""
    from DarkNews.GenLauncher import GenLauncher

    def generate(**kwargs):
        common = dict(m4=0.3, mu_tr_mu4=1e-6, Umu4=0.0, epsilon=0.0, gD=0.0, decay_product="photon")
        numerics = dict(neval=300, nint=3, neval_warmup=200, nint_warmup=2, seed=1, loglevel="ERROR", path=str(tmp_path))
        df = GenLauncher(**common, **numerics, **kwargs).run()
        return sorted(df.scattering_regime.unique()), df.w_event_rate.sum()

    legacy = generate(include_nelastic=True)
    assert generate()[0] == ["coherent", "p-el"]
    assert legacy[0] == ["coherent", "n-el", "p-el"]

    # "n-el" in the list needs no include_nelastic, and the order of the list does not matter
    assert generate(scattering_regimes=["n-el", "p-el", "coherent"]) == legacy
    assert generate(scattering_regimes="n-el")[0] == ["n-el"]
    # the older switches still remove their regime
    assert generate(scattering_regimes=["coherent", "p-el"], nocoh=True)[0] == ["p-el"]

    # from a parameter file
    param_file = tmp_path / "parameters.txt"
    param_file.write_text(
        'm4 = 0.3\nmu_tr_mu4 = 1e-6\nUmu4 = 0.0\nepsilon = 0.0\ngD = 0.0\ndecay_product = "photon"\nscattering_regimes = ["coherent", "n-el"]\n'
    )
    numerics = dict(neval=300, nint=3, neval_warmup=200, nint_warmup=2, seed=1, loglevel="ERROR", path=str(tmp_path))
    df = GenLauncher(param_file=str(param_file), **numerics).run()
    assert sorted(df.scattering_regime.unique()) == ["coherent", "n-el"]
