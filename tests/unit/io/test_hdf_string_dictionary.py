"""Tests for text columns stored as a dictionary (codes and distinct values) in an HDF file."""

import h5py
import numpy as np
import pandas as pd
import pytest

from alphabase.io.hdf import HDF_File
from alphabase.spectral_library.base import SpecLibBase


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "sequence": ["PEPTIDEK", "ELVISK", "PEPTIDEK", "", "ÄÖÜK"],
            "proteins": ["P1;P2", "P3", "P1;P2", "P3", "P4"],
            "charge": np.array([2, 2, 3, 2, 2], dtype=np.int8),
            "rt": np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
        }
    )


@pytest.mark.parametrize("string_storage", ["vlen", "dictionary"])
def test_a_dataframe_reads_back_the_same_from_either_storage(
    df, string_storage, tmp_path
):
    """Test that a dataframe with text columns is read back unchanged, whichever way the text was stored."""
    # given
    path = str(tmp_path / "test.hdf")
    hdf = HDF_File(path, read_only=False, truncate=True, string_storage=string_storage)

    # when
    hdf.test_df = df
    result = HDF_File(path).test_df.values

    # then
    pd.testing.assert_frame_equal(result[df.columns], df)
    assert all(isinstance(v, str) for v in result["sequence"])


def test_dictionary_storage_writes_codes_and_distinct_values(df, tmp_path):
    """Test that a text column becomes a group with one code per row and each value once, numbers stay datasets."""
    # given
    path = str(tmp_path / "test.hdf")

    # when
    HDF_File(path, read_only=False, truncate=True, string_storage="dictionary").test_df = df

    # then
    with h5py.File(path, "r") as f:
        column = f["test_df/sequence"]
        assert isinstance(column, h5py.Group)
        assert column["codes"].shape == (5,)
        assert sorted(column["values"].asstr()[...]) == sorted(set(df["sequence"]))
        assert isinstance(f["test_df/charge"], h5py.Dataset)


def test_a_dictionary_column_behaves_like_a_column(df, tmp_path):
    """Test that a dictionary column is listed, sized and sliced like any other column of the dataframe."""
    # given
    path = str(tmp_path / "test.hdf")
    HDF_File(path, read_only=False, truncate=True, string_storage="dictionary").test_df = df

    # when
    hdf_df = HDF_File(path).test_df

    # then
    assert hdf_df.columns == sorted(df.columns)
    assert len(hdf_df) == 5
    assert hdf_df.sequence.shape == (5,)
    assert hdf_df.sequence.is_string_dictionary
    assert not hdf_df.charge.is_string_dictionary
    np.testing.assert_array_equal(hdf_df.sequence[1:3], ["ELVISK", "PEPTIDEK"])
    pd.testing.assert_frame_equal(
        hdf_df[1:3][df.columns].reset_index(drop=True),
        df.iloc[1:3].reset_index(drop=True),
    )


def test_a_dictionary_column_is_replaced_by_writing_it_again(df, tmp_path):
    """Test that a dictionary column cannot be appended to, and that writing the column again replaces it."""
    # given
    path = str(tmp_path / "test.hdf")
    hdf = HDF_File(path, read_only=False, truncate=True, string_storage="dictionary")
    hdf.test_df = df

    # when / then
    with pytest.raises(NotImplementedError, match="stored as a dictionary"):
        hdf.test_df.sequence.append(np.array(["NEWK"], dtype=object))
    hdf.test_df.sequence = df["proteins"]
    np.testing.assert_array_equal(HDF_File(path).test_df.sequence.values, df["proteins"])


def test_a_column_that_is_not_all_text_keeps_the_old_storage(tmp_path):
    """Test that an object column with a missing value is not turned into a dictionary."""
    # given
    path = str(tmp_path / "test.hdf")
    hdf = HDF_File(path, read_only=False, truncate=True, string_storage="dictionary")

    # when
    hdf.test_df = pd.DataFrame({"numbers": np.array([1.5, 2.5]), "text": ["a", "b"]})

    # then
    with h5py.File(path, "r") as f:
        assert isinstance(f["test_df/numbers"], h5py.Dataset)
        assert isinstance(f["test_df/text"], h5py.Group)


def test_unknown_string_storage_is_refused(tmp_path):
    with pytest.raises(ValueError, match="string_storage"):
        HDF_File(str(tmp_path / "test.hdf"), read_only=False, string_storage="parquet")


@pytest.mark.parametrize("string_storage", ["vlen", "dictionary"])
def test_a_spectral_library_reads_back_the_same_from_either_storage(
    string_storage, tmp_path
):
    """Test that a library saved with either text storage loads with the same precursors and fragments."""
    # given
    lib = SpecLibBase()
    lib._precursor_df = pd.DataFrame(
        {
            "sequence": ["PEPTIDEK", "ELVISK", "PEPTIDEK"],
            "mods": ["", "Oxidation@M", ""],
            "mod_sites": ["", "3", ""],
            "charge": [2, 2, 3],
            "proteins": ["P1", "P2;P3", "P1"],
        }
    )
    lib._precursor_df["nAA"] = lib._precursor_df["sequence"].str.len()
    lib.calc_precursor_mz()
    lib.calc_fragment_mz_df()
    lib._fragment_intensity_df = lib._fragment_mz_df.copy()
    path = str(tmp_path / "library.hdf")

    # when
    lib.save_hdf(path, string_storage=string_storage)
    loaded = SpecLibBase()
    loaded.load_hdf(path, load_mod_seq=True)

    # then
    columns = sorted(lib.precursor_df.columns)
    pd.testing.assert_frame_equal(
        loaded.precursor_df[columns], lib.precursor_df[columns], check_dtype=False
    )
    pd.testing.assert_frame_equal(
        loaded.fragment_mz_df[lib.fragment_mz_df.columns], lib.fragment_mz_df
    )
