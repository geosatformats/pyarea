"""AreaFile.save: the full path of the file, or a folder and a name composed from the image."""
import gzip
from pathlib import Path

import pytest

from pyarea.file import AreaFile
from pyarea.utils import compose_area_name
from tests.fake_area_files import mode_aa_spec, write_area_file


@pytest.fixture
def area(tmp_path):
    return AreaFile(write_area_file(tmp_path / "in.area", mode_aa_spec()))


def test_save_in_a_folder_composes_the_name(area, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    saved = area.save(folder=str(out))
    assert Path(saved) == out / compose_area_name(area.directory)
    assert Path(saved).read_bytes() == Path(area.source).read_bytes()  # a plain copy


def test_save_in_a_folder_adds_the_coverage(area, tmp_path):
    saved = area.save(folder=str(tmp_path), coverage="SH")
    assert Path(saved).name == compose_area_name(area.directory, "SH")
    assert Path(saved).name.endswith("_SH.pyarea")


def test_save_in_a_folder_can_compress(area, tmp_path):
    saved = area.save(folder=str(tmp_path), compress_level=1)
    assert saved.endswith(".pyarea.z")
    assert gzip.open(saved).read() == Path(area.source).read_bytes()
    assert not Path(saved[:-2]).exists()


@pytest.mark.parametrize("kwargs", [{}, {"to_file_path": "x", "folder": "y"}])
def test_save_needs_exactly_one_of_path_and_folder(area, kwargs):
    with pytest.raises(ValueError, match="either to_file_path or folder"):
        area.save(**kwargs)


def test_coverage_needs_a_folder(area, tmp_path):
    with pytest.raises(ValueError, match="coverage"):
        area.save(str(tmp_path / "out.area"), coverage="SH")


def test_folder_must_be_an_existing_folder(area, tmp_path):
    with pytest.raises(NotADirectoryError):
        area.save(folder=str(tmp_path / "missing"))


def test_a_directory_without_bands_has_no_band_in_the_name(area):
    assert not area.directory.bands
    assert compose_area_name(area.directory) == "GOES-5_199208231301.pyarea"
