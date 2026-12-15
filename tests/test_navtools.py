import datetime as dt

import erfa
import numpy as np
import pytest
from conftest import DATA, EPOCH
from navtools.conversions import datetime2gps
from navtools.geodesy import GEODETIC_DATUMS, GeodeticDatum, great_circle_distance
from navtools.io.parse import parse_sp3, parse_tle
from navtools.utils import find_axis, ragged_to_array, to_cartesian_series

SP3_DAY = DATA / "ESA0OPSRAP_20263350000_01D_05M_ORB.SP3"


# conversions.time
def test_datetime2gps_applies_leap_seconds():
    # 2026-12-01T00:00Z is GPS week 2447, second 172800 + 18 leap seconds
    seconds, week, tow = datetime2gps(EPOCH)
    assert (week[0], tow[0]) == (2447, 172818.0)
    assert seconds[0] == 2447 * 604800 + 172818

    # GPS time started with UTC on 1980-01-06
    assert datetime2gps(dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc))[0][0] == 0.0

    # the leap second at the end of 2016 makes one UTC second two GPS seconds
    seconds, _, _ = datetime2gps(
        [
            dt.datetime(2016, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc),
            dt.datetime(2017, 1, 1, tzinfo=dt.timezone.utc),
        ]
    )
    assert np.diff(seconds).tolist() == [2.0]


@pytest.mark.filterwarnings("ignore:.*dubious year")  # 2030 is past the table's horizon
def test_datetime2gps_follows_future_leap_seconds():
    """A leap second added to the IERS table later is applied without code changes."""
    table = erfa.leap_seconds.get()
    future = np.append(
        table, np.array([(2030, 1, table[-1]["tai_utc"] + 1)], dtype=table.dtype)
    )
    before = dt.datetime(2029, 12, 31, 23, 59, 59, tzinfo=dt.timezone.utc)
    after = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)

    assert np.diff(datetime2gps([before, after])[0]).tolist() == [1.0]
    erfa.leap_seconds.set(future)
    try:
        assert np.diff(datetime2gps([before, after])[0]).tolist() == [2.0]
    finally:
        erfa.leap_seconds.set()


def test_datetime2gps_timezones_and_arrays():
    naive = EPOCH.replace(tzinfo=None)
    eastern = EPOCH.astimezone(dt.timezone(dt.timedelta(hours=-5)))
    later = EPOCH + dt.timedelta(seconds=30)
    seconds, _, _ = datetime2gps([naive, eastern, later])
    assert np.diff(seconds).tolist() == [0.0, 30.0]


# geodesy
def test_datums():
    wgs84 = GeodeticDatum.from_datum("wgs84")
    assert wgs84.flattening == pytest.approx(1 / 298.257223563)
    assert wgs84.eccentricity == pytest.approx(0.0818191908426)
    assert set(GEODETIC_DATUMS) == {"grs80", "wgs84", "pz90.11"}
    with pytest.raises(AssertionError):
        GeodeticDatum(r0=1.0, rp=2.0)


def test_great_circle_distance():
    r0 = GeodeticDatum.from_datum("wgs84").r0
    assert great_circle_distance(0, 0, 0, 90, deg=True) == pytest.approx(r0 * np.pi / 2)
    assert great_circle_distance(0, 0, 0, np.pi / 2) == pytest.approx(r0 * np.pi / 2)
    assert great_circle_distance(10, 20, 10, 20, deg=True) == 0.0


# utils
def test_to_cartesian_series():
    assert to_cartesian_series(np.zeros((3, 5))).shape == (5, 3)
    assert to_cartesian_series(np.zeros((5, 3))).shape == (5, 3)
    assert to_cartesian_series(np.zeros(3)).shape == (1, 3)


def test_ragged_to_array_and_find_axis():
    array = ragged_to_array([[1, 2, 3], [4]])
    np.testing.assert_array_equal(array, [[1, 2, 3], [4, np.nan, np.nan]])
    assert find_axis(np.zeros((2, 7, 3)), 7) == 1
    assert find_axis(np.zeros((2, 3)), 9) is None


# io.parse
def test_parse_tle():
    entries = parse_tle(DATA / "iridium-NEXT.tle")
    assert all(name.startswith("IRIDIUM") for name in entries)
    line1, line2 = next(iter(entries.values()))
    assert line1.startswith("1 ") and line2.startswith("2 ")

    # Iridium NEXT is inclined 86.4 deg
    assert parse_tle(DATA / "iridium-NEXT.tle", min_inclination=87) == {}
    assert len(parse_tle(DATA / "iridium-NEXT.tle", min_inclination=-86)) == len(
        entries
    )


def test_parse_sp3():
    entries = parse_sp3(SP3_DAY, valid_constellations="G")
    assert len(entries) == 32 and all(prn.startswith("G") for prn in entries)

    time, states = entries["G22"]
    assert np.all(np.diff(time) == 300.0)  # 5-minute products
    # SP3 epochs are GPS time: the first, 2026-12-01 00:00, is week 2447 second 172800
    assert time[0] == 2447 * 604800 + 172800
    # first record: PG22 4458.604806 -20088.024478 17260.873307 138.428559 (km, microseconds)
    np.testing.assert_allclose(
        states[0], [4458604.806, -20088024.478, 17260873.307, 138.428559e-6]
    )
    assert parse_sp3(SP3_DAY, valid_constellations=["R"]) == {}


def test_enu_rotations_are_inverses():
    from navtools.conversions.coordinates import C_ecef2enu, C_enu2ecef

    C = C_ecef2enu(40.0, -75.0, deg=True)
    np.testing.assert_allclose(
        C @ C_enu2ecef(np.radians(40.0), np.radians(-75.0)), np.eye(3), atol=1e-15
    )
    np.testing.assert_allclose(
        C @ [0, 0, 1],
        [0, np.cos(np.radians(40.0)), np.sin(np.radians(40.0))],
        atol=1e-15,
    )
