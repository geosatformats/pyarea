"""Tests for AreaFile.line_times: the scan time of every line, read from the line prefixes."""
import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from pyarea.file import AreaFile, _seconds_to_datetime
from tests.fake_area_files import (
    GOES3_IR,
    GOES7_IR,
    IR_WINDOW,
    SHAPE,
    FakeArea,
    aaa_spec,
    mode_a_data,
    mode_aa_spec,
    write_area_file,
)

NOMINAL = np.datetime64("1992-08-23T13:01:00", "ms")  # the fake files' nominal time
NAT = np.datetime64("NaT", "ms")


def bcd(value):
    """Two decimal digits as a BCD byte."""
    return (value // 10) << 4 | value % 10


def mode_a_file(tmp_path, tweak=None):
    """A Mode A file whose lines are 0.6 s apart from 4.38 s after the nominal time."""
    prefixes = np.zeros((SHAPE[0], 132), dtype=np.uint8)
    prefixes[:, 0:4] = 0xFF  # validity code
    for line in range(SHAPE[0]):
        ms = 4380 + 600 * line
        hour, minute, second = 13, 1 + ms // 60000, ms // 1000 % 60
        for word, value in ((27, 0x19), (28, 0x92), (29, 2), (30, 0x36), (31, bcd(hour)), (32, bcd(minute)),
                            (33, bcd(second)), (34, bcd(ms % 1000 // 10))):
            prefixes[line, 3 + word] = value
    if tweak:
        tweak(prefixes)
    spec = FakeArea(GOES3_IR, mode_a_data([100]), prefixes=prefixes, valcode=4, doc_len=128, **IR_WINDOW)
    return write_area_file(tmp_path / "goes03.1992.236.1301.AREA_IR", spec)


def test_mode_a_line_times(tmp_path):
    """Decode the BCD time of the line documentation, with milliseconds."""
    times = AreaFile(mode_a_file(tmp_path)).line_times
    expected = NOMINAL + np.timedelta64(4380, "ms") + np.arange(SHAPE[0]) * np.timedelta64(600, "ms")
    assert times.dtype == np.dtype("datetime64[ms]")
    np.testing.assert_array_equal(times, expected)


def test_mode_a_lines_with_a_bad_time_are_nat(tmp_path):
    """A zero documentation, a garbage time and a non-decimal digit give NaT; the other lines are kept."""
    def tweak(prefixes):
        prefixes[3, 4:132] = 0  # 00:00:00.000, a day from the nominal time
        prefixes[5, 3 + 31] = bcd(3)  # 03:..., hours from the nominal time
        prefixes[7, 3 + 33] = 0x6A  # not a BCD digit
    times = AreaFile(mode_a_file(tmp_path, tweak)).line_times
    assert np.isnat(times).tolist() == [i in (3, 5, 7) for i in range(SHAPE[0])]
    assert times[4] == NOMINAL + np.timedelta64(4380 + 2400, "ms")


def test_mode_aa_and_aaa_line_times(tmp_path):
    """Decode the HHMMSS integer at byte 520, in the byte order of the file; zero is no time."""
    for spec in (aaa_spec(GOES7_IR), mode_aa_spec()):
        for endian, order in ((">", ">"), ("<", "<")):
            spec.endian = endian
            spec.prefixes[:, 520:524] = 0
            for line in range(1, SHAPE[0]):
                word = np.array([130100 + line], dtype=f"{order}i4")  # an array: a scalar has no byte order
                spec.prefixes[line, 520:524] = np.frombuffer(word.tobytes(), dtype=np.uint8)
            name = f"goes.{spec.source_type}.{'big' if endian == '>' else 'little'}.AREA_IR"  # no < or > on Windows
            times = AreaFile(write_area_file(tmp_path / name, spec)).line_times
            assert np.isnat(times[0])
            np.testing.assert_array_equal(times[1:], NOMINAL + np.arange(1, SHAPE[0]) * np.timedelta64(1, "s"))


def test_no_line_times_without_a_prefix(tmp_path):
    """Files without the prefix words give None."""
    spec = FakeArea(GOES3_IR, mode_a_data([100]), **IR_WINDOW)
    path = write_area_file(tmp_path / "goes03.1992.236.1301.AREA_IR", spec)
    assert AreaFile(path).line_times is None


def test_times_across_midnight_take_the_neighbouring_day():
    """A scan that starts before midnight has lines on the next day; implausible times are NaT."""
    nominal = dt.datetime(1992, 8, 23, 23, 59, 30)
    times = _seconds_to_datetime(np.array([86399.0, 5.0, 23 * 3600 + 3000, 12 * 3600.0, np.nan]), nominal)
    expected = ["1992-08-23T23:59:59", "1992-08-24T00:00:05", "1992-08-23T23:50:00", "NaT", "NaT"]
    np.testing.assert_array_equal(times, np.array(expected, dtype="datetime64[ms]"))
    before = _seconds_to_datetime(np.array([86399.0]), dt.datetime(1992, 8, 24, 0, 0, 10))
    assert before[0] == np.datetime64("1992-08-23T23:59:59", "ms")


def test_line_times_follow_the_nominal_time(tmp_path):
    """The lines of a real-looking file stay within the scan length of the nominal time."""
    times = AreaFile(mode_a_file(tmp_path)).line_times
    assert (times - NOMINAL).max() < np.timedelta64(20, "m")
    assert pytest.approx(np.diff(times).astype(float).mean(), abs=1) == 600


def gvar_file(tmp_path):
    """A GVAR imager file: 228 byte line documentation, the Block 0 time (BCD YYYYDDDHHMMSSmmm) shared by the 8
    lines of a swath, and a different block header time for every line."""
    lines = SHAPE[0]
    prefixes = np.zeros((lines, 232), dtype=np.uint8)
    prefixes[:, 0:4] = 0xFF  # validity code

    def put(row, start, digits):
        prefixes[row, start:start + 8] = [int(digits[i]) << 4 | int(digits[i + 1]) for i in range(0, 16, 2)]

    for line in range(lines):
        swath_ms = 3000 + 910 * (line // 8)  # 13:01:03.000 and 0.91 s per swath
        put(line, 4 + 6, f"1992236{13:02d}{1 + swath_ms // 60000:02d}{swath_ms // 1000 % 60:02d}{swath_ms % 1000:03d}")
        sent_ms = swath_ms + 230 + 70 * (line % 8)
        put(line, 4 + 2 + 4 + 8 + 16, f"1992236{13:02d}{1 + sent_ms // 60000:02d}{sent_ms // 1000 % 60:02d}"
                                      f"{sent_ms % 1000:03d}")
    spec = FakeArea(GOES3_IR, mode_a_data([100]), source_type="GVAR", cal_type="RAW", prefixes=prefixes, valcode=4,
                    doc_len=228, **IR_WINDOW)
    return write_area_file(tmp_path / "goes08.1992.236.1301.BAND_04", spec)


def test_gvar_line_times_are_the_block_zero_time_of_the_swath(tmp_path):
    """The lines of one swath share the Block 0 time, which moves on from swath to swath."""
    times = AreaFile(gvar_file(tmp_path)).line_times
    swath = np.arange(SHAPE[0]) // 8
    expected = NOMINAL + np.timedelta64(3000, "ms") + swath * np.timedelta64(910, "ms")
    np.testing.assert_array_equal(times, expected)


def test_gvar_lines_with_a_time_that_is_not_bcd_or_does_not_exist_are_nat(tmp_path):
    """A swath whose Block 0 time has a digit above 9, or hour 99, has no time; the other swaths keep theirs."""
    path = Path(gvar_file(tmp_path))
    data = bytearray(path.read_bytes())
    area = AreaFile(path)
    for swath, stamp in ((0, bytes([0x19, 0x92, 0x23, 0x6A, 0x13, 0x01, 0x03, 0x00])),  # digit 0xA
                         (1, bytes([0x19, 0x92, 0x23, 0x69, 0x99, 0x01, 0x03, 0x00]))):  # hour 99
        for line in range(swath * 8, swath * 8 + 8):
            start = area.data_offset + line * area.line_len + 10
            data[start:start + 8] = stamp
    path.write_bytes(bytes(data))
    times = AreaFile(path).line_times
    assert np.isnat(times[:16]).all()
    assert not np.isnat(times[16:]).any()
