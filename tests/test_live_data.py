"""Checks that the ephemeris sources navsim downloads from are still online and parseable.

Everything else runs offline from tests/data. These run on a schedule in CI, or locally with
NAVSUITE_LIVE_TESTS=1.
"""

import datetime as dt
import os

import pytest
from astropy.utils import iers
from conftest import REAL_DOWNLOAD
from navsim.emitters import SatelliteEmitters
from navtools.io import FileDownloader

pytestmark = pytest.mark.skipif(
    os.environ.get("NAVSUITE_LIVE_TESTS") != "1",
    reason="downloads live data; set NAVSUITE_LIVE_TESTS=1",
)


@pytest.fixture(autouse=True)
def online(monkeypatch, tmp_path):
    monkeypatch.setattr(FileDownloader, "download", REAL_DOWNLOAD)
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))  # no stale cache
    with iers.conf.set_temp("auto_download", True):
        yield


TODAY = dt.datetime.now(tz=dt.timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0
)
TLE_CONSTELLATIONS = [
    n
    for n, c in SatelliteEmitters.SUPPORTED_CONSTELLATIONS.items()
    if c.eph_format == "tle"
]


def test_gps_sp3_is_live():
    # 3 days back, ESA's rapid orbits for the day before, of and after are all published
    states = SatelliteEmitters(constellations=["gps"]).process(
        utc_timestamps=[TODAY - dt.timedelta(days=3)]
    )
    assert len(states) >= 24


# CelesTrak's Eutelsat group is the GEO fleet, but navsim treats "eutelsat" as LEO and removes
# every satellite above LEO altitude
EUTELSAT_IS_GEO = pytest.mark.xfail(
    strict=True, reason="Eutelsat TLEs are GEO; navsim expects LEO"
)


@pytest.mark.parametrize(
    "constellation",
    [
        pytest.param(c, marks=EUTELSAT_IS_GEO) if c == "eutelsat" else c
        for c in TLE_CONSTELLATIONS
    ],
)
def test_tles_are_live(constellation):
    """The newest daily TLE snapshot within a week downloads and propagates.

    Days can be missing when celestrak-orbital-data's update job fails; this checks that the
    source and its format still work, not that every day exists.
    """
    for days_back in range(1, 8):
        try:
            states = SatelliteEmitters(constellations=[constellation]).process(
                utc_timestamps=[TODAY - dt.timedelta(days=days_back)]
            )
        except RuntimeError:
            continue
        assert states
        return
    pytest.fail(
        f"no {constellation} TLEs in celestrak-orbital-data for the last 7 days"
    )
