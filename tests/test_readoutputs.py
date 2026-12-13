#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd

from DarkNews import HAS_PYARROW, HAS_PYHEPMC3

if HAS_PYHEPMC3:
    import pyhepmc.io as io


def test_output(light_DP_gen_all_outputs, light_DP_gen_all_outputs_sparse):
    """Test all output formats of DarkNews"""

    for df in [light_DP_gen_all_outputs, light_DP_gen_all_outputs_sparse]:
        # check the attributes of the output pandas dataframe:
        assert "experiment" in df.attrs.keys(), "Could not find attribute 'experiment' in the DataFrame attrs"
        assert "model" in df.attrs.keys(), "Could not find attribute 'model' in the DataFrame attrs"
        assert "data_path" in df.attrs.keys(), "Could not find attribute 'data_path' in the DataFrame attrs"

        # check filename exists
        gen_path = df.attrs["data_path"]

        assert gen_path
        assert os.path.isdir(gen_path)
        # parquet and HEPevt are only written when their optional backends are
        # installed (see the conftest fixtures); pyarrow for parquet, pyhepmc for
        # HEPevt (which goes through pyhepmc's WriterHEPEVT).
        file_formats = ["pandas_df.pckl", "ndarray.npy"]
        if HAS_PYARROW:
            file_formats.append("pandas_df.parquet")
        if HAS_PYHEPMC3:
            file_formats.append("HEPevt.dat")
        for format in file_formats:
            assert os.path.isfile(Path(f"{gen_path}/{format}")), "Cannot find the generated datafile in the data_path attribute"
            assert os.access(Path(f"{gen_path}/{format}"), os.R_OK), "Cannot read the generated datafile in the data_path attribute"

        # loading information
        df_std = pd.read_pickle(Path(f"{gen_path}/pandas_df.pckl"))
        nda = np.load(Path(f"{gen_path}/ndarray.npy"))

        dfs_to_check = [df_std]
        if HAS_PYARROW:
            dfs_to_check.append(pd.read_parquet(Path(f"{gen_path}/pandas_df.parquet"), engine="pyarrow"))

        for df_pandas in dfs_to_check:
            # helicity only present in sparse format
            if "helicity" in df_pandas.columns.levels[0]:
                # test that numpy array and dataframe formats save the same information
                df_pandas = df_pandas.replace(to_replace="conserving", value="+1")
                df_pandas = df_pandas.replace(to_replace="flipping", value="-1")

            # remove non-numeric entries
            drop_list = ["underlying_process", "target", "scattering_regime"]
            if not set(drop_list).isdisjoint(df_pandas.columns.levels[0]):
                df_for_numpy = df_pandas.drop([col for col in drop_list if col in df_pandas.columns.levels[0]], axis=1, level=0).to_numpy(dtype=np.float64)
            else:
                df_for_numpy = df_pandas.to_numpy(dtype=np.float64)
            assert np.allclose(df_for_numpy, nda, rtol=1e-05, equal_nan=True), "pandas dataframe and numpy array seem to contain different data."

        oss_hepevt = Path(f"{gen_path}/HEPevt.dat").__str__()
        oss_hepmc2 = Path(f"{gen_path}/hep_ascii.hepmc2").__str__()
        oss_hepmc3 = Path(f"{gen_path}/hep_ascii.hepmc3").__str__()

        if HAS_PYHEPMC3:
            with io.ReaderHEPEVT(oss_hepevt) as r_hepevt, io.ReaderAsciiHepMC2(oss_hepmc2) as r_hepmc2, io.ReaderAscii(oss_hepmc3) as r_hepmc3:
                # test three cases
                for i in range(0, 3):
                    evtHEPEVT = r_hepevt.read()
                    evtHEPMC2 = r_hepmc2.read()
                    evtHEPMC3 = r_hepmc3.read()

                    # event number comparison
                    assert evtHEPEVT.event_number == evtHEPMC2.event_number, f"{evtHEPEVT} \n\n {evtHEPMC2}"
                    assert evtHEPEVT.event_number == evtHEPMC3.event_number, f"{evtHEPEVT} \n\n {evtHEPMC3}"

                    assert evtHEPMC2.momentum_unit == evtHEPMC3.momentum_unit
                    assert evtHEPMC2.length_unit == evtHEPMC3.length_unit
                    assert evtHEPMC2.particles == evtHEPMC3.particles
                    assert evtHEPMC2.vertices == evtHEPMC3.vertices
                    assert evtHEPMC2.weight_names == evtHEPMC3.weight_names
                    assert evtHEPMC2.weights == evtHEPMC3.weights

                    for j in range(len(evtHEPMC3.weight_names)):
                        wn = evtHEPMC3.weight_names[j]
                        assert df[wn, ""][i] == evtHEPMC3.weights[j], (
                            f'weight of type "{wn}" is {df[wn, ""][i]} for dataframe and {evtHEPMC3.weights[j]} for HepMC3. They should be the same.'
                        )


def test_pickled_dataframe_is_the_generated_dataframe(light_DP_gen_all_outputs):
    """pandas_df.pckl loads, with pandas or with dill, as the DataFrame that the generator returned.

    The events are written with the standard pickler and only df.attrs with dill. The split must
    not show: same values, same column types (including the string columns), and attrs with the
    model and the detector.
    """
    import dill

    df = light_DP_gen_all_outputs
    path = Path(df.attrs["data_path"]) / "pandas_df.pckl"
    with open(path, "rb") as f:
        from_dill = dill.load(f)

    for loaded in (pd.read_pickle(path), from_dill):
        assert isinstance(loaded, pd.DataFrame)
        pd.testing.assert_frame_equal(loaded, df, check_exact=True)
        assert [str(t) for t in loaded.dtypes] == [str(t) for t in df.dtypes]
        assert set(loaded.attrs) == set(df.attrs)
        assert type(loaded.attrs["model"]) is type(df.attrs["model"])
        assert loaded.attrs["model"].m4 == df.attrs["model"].m4
        assert loaded.attrs["experiment"].NUCLEAR_TARGETS[0].name == df.attrs["experiment"].NUCLEAR_TARGETS[0].name
        # the model still evaluates after the round trip (its lambda functions were restored)
        assert np.isfinite(loaded.attrs["N4_ctau0"])
