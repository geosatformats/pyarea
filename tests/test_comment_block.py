"""The comment cards (directory word 64, 80 ASCII characters each) that follow the data block."""
from pathlib import Path

from pyarea.file import AreaFile
from tests.fake_area_files import mode_aa_spec, patch_dir_word, write_area_file

W_COMMENTS = 64  # 1-based directory word with the number of comment cards


def file_with_cards(tmp_path, cards):
    path = write_area_file(tmp_path / "in.area", mode_aa_spec())
    with open(path, "ab") as f:
        f.write(b"".join(card.ljust(80).encode() for card in cards))
    patch_dir_word(path, W_COMMENTS - 1, len(cards))
    return path


def test_comment_cards_are_read_from_the_file(tmp_path):
    area = AreaFile(file_with_cards(tmp_path, ["created by pytest", "observer = pytest"]))
    assert [c.strip() for c in area.directory.comment_cards] == ["created by pytest", "observer = pytest"]
    assert area.directory.observer == "pytest"


def test_cards_that_are_not_in_the_file_are_ignored(tmp_path):
    path = write_area_file(tmp_path / "in.area", mode_aa_spec())
    patch_dir_word(path, W_COMMENTS - 1, 3)  # three cards claimed, none written
    area = AreaFile(path)
    assert area.directory.comment_cards == []
    assert area.comment_bytes == b""


def test_save_keeps_the_comment_cards(tmp_path):
    original = file_with_cards(tmp_path, ["one", "two"])
    saved = AreaFile(original).save(str(tmp_path / "out.area"))
    assert Path(saved).read_bytes() == Path(original).read_bytes()


def test_comment_cards_keep_their_text_and_only_names_become_attributes(tmp_path):
    cards = ["Observer = Pytest", "dir/file_linele = 2621", "PLACE=ULEFT BAND=4 SIZE=2704 5205"]
    area = AreaFile(file_with_cards(tmp_path, cards))
    assert area.directory.comment_cards == cards
    assert area.directory.observer == "Pytest"
    assert not hasattr(area.directory, "dir/file_linele")


def test_get_units_is_the_unit_the_cards_list_at_the_position_the_units_word_gives(tmp_path):
    """pyadde asks the directory for the unit to request; the units word 1 is the second listed unit."""
    cards = ['unit = RAW "Raw counts"', 'unit = TEMP "Temperature"', 'observer = pytest']
    path = file_with_cards(tmp_path, cards)
    patch_dir_word(path, 58 - 1, 1)  # word 58 is the units word in the directory
    assert AreaFile(path).directory.get_units() == "TEMP"


def test_get_units_is_none_without_unit_cards(tmp_path):
    assert AreaFile(file_with_cards(tmp_path, ["observer = pytest"])).directory.get_units() is None
    assert AreaFile(write_area_file(tmp_path / "plain.area", mode_aa_spec())).directory.get_units() is None
