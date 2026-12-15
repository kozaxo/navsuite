import datetime as dt
import pathlib as pl

import numpy as np
import pytest
from astropy.utils import iers
from conftest import DATA, EPOCH
from navsim.emitters import SatelliteEmitters
from navtools.io import FileDownloader

TIMES = [EPOCH + dt.timedelta(seconds=s) for s in (0, 60, 120)]


def test_gps_from_sp3():
    emitters = SatelliteEmitters(constellations=["GPS"])
    states = emitters.process(utc_timestamps=TIMES)

    assert len(states) == 32 and all(name.startswith("G") for name in states)
    pos, vel = states["G22"]
    assert pos.shape == vel.shape == (3, 3)
    assert np.linalg.norm(pos, axis=1) == pytest.approx(
        26.56e6, rel=0.03
    )  # MEO radius, eccentric
    # SP3 epochs are GPS time, 18 leap seconds ahead of UTC: the 00:00 GPS records (PG22 in km,
    # VG22 in dm/s) are the satellite's state at 23:59:42 UTC
    gps_midnight = EPOCH - dt.timedelta(seconds=18)
    (pos, vel) = emitters.process(utc_timestamps=[gps_midnight])["G22"]
    np.testing.assert_allclose(
        pos[0], [4458604.806, -20088024.478, 17260873.307], atol=1e-3
    )
    np.testing.assert_allclose(
        vel[0], [1698.6402671, -1284.3807357, -1935.7410309], atol=0.001
    )

    assert emitters.get_prn("G22") == 22 and emitters.get_constellation("G22") == "gps"
    assert (
        emitters.sp3_constellations.keys() == {"gps"}
        and not emitters.tle_constellations
    )


def test_leo_from_tle():
    emitters = SatelliteEmitters(constellations=["starlink", "iridium"])
    states = emitters.process(utc_timestamps=TIMES)

    assert {emitters.get_constellation(n) for n in states} == {"starlink", "iridium"}
    radii = np.array([np.linalg.norm(pos, axis=1) for pos, _ in states.values()])
    assert np.all((radii > 6.5e6) & (radii < 7.5e6))  # LEO

    # PRNs come from NORAD numbers, so a new instance at another time gives the same ones
    later = SatelliteEmitters(constellations=["starlink", "iridium"])
    later.process(utc_timestamps=[EPOCH + dt.timedelta(hours=1)])
    assert later.prns == emitters.prns
    assert all(1 <= prn < 2**31 for prn in emitters.prns.values())  # ASPN prn is int32


def test_leo_prn_is_the_catalog_number(tmp_path, monkeypatch):
    # 32767 apart: the old int16 fold gave both the same PRN and dropped the newer one
    lines = (DATA / "starlink.tle").read_text().splitlines()[:3]
    norad = int(lines[1][2:7])
    clone = [
        lines[0] + "-CLONE",
        lines[1][:2] + f"{norad + 32767:05d}" + lines[1][7:],
        lines[2][:2] + f"{norad + 32767:05d}" + lines[2][7:],
    ]
    tle = tmp_path / "starlink.tle"
    tle.write_text("\n".join(lines + clone) + "\n")
    monkeypatch.setattr("navtools.io.FileDownloader.download", lambda self, **_: tle)

    emitters = SatelliteEmitters(constellations=["starlink"])
    states = emitters.process(utc_timestamps=TIMES)
    assert emitters.prns == {lines[0].strip(): norad, clone[0].strip(): norad + 32767}
    assert len(states) == 2


def test_min_inclination_and_removal():
    emitters = SatelliteEmitters(constellations=["starlink", "iridium"])
    states = emitters.process(utc_timestamps=TIMES, min_inclination=80)
    assert {emitters.get_constellation(n) for n in states} == {"iridium"}

    name = next(iter(states))
    emitters.remove_emitters(name)
    assert name not in emitters.process(utc_timestamps=TIMES)


def test_find_in_view_masks_hidden_epochs():
    emitters = SatelliteEmitters(constellations=["gps"])
    emitters.process(utc_timestamps=TIMES)
    rx = np.array([-2.7e6, -4.29e6, 3.87e6])  # near San Francisco
    in_view = emitters.find_in_view(rx_pos=rx, mask_angle=10)
    assert 4 <= len(in_view) < 32
    for pos, vel in in_view.values():
        assert not np.isnan(pos).all()


def test_outliers_are_removed():
    emitters = SatelliteEmitters(constellations=["gps", "starlink"])
    emitters._constellations
    emitters._emitters = {
        "G01": (np.full((1, 3), 1.6e7), np.zeros((1, 3))),
        "G02": (np.full((1, 3), 1e9), np.zeros((1, 3))),  # beyond GEO
        "STARLINK-1": (np.full((1, 3), 4e6), np.zeros((1, 3))),
        "STARLINK-2": (np.full((1, 3), 1.6e7), np.zeros((1, 3))),  # not a LEO orbit
    }
    emitters._remove_outliers()
    assert set(emitters._emitters) == {"G01", "STARLINK-1"}


def test_time_limits():
    with pytest.raises(ValueError, match="after"):
        SatelliteEmitters(constellations=["gps"]).process(
            utc_timestamps=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
        )
    now = dt.datetime.now(tz=dt.timezone.utc)
    with pytest.raises(ValueError, match="one day before"):
        SatelliteEmitters(constellations=["gps"]).process(utc_timestamps=now)


def test_sp3_urls_and_product_selection():
    emitters = SatelliteEmitters(constellations=["gps"])
    emitters._initialze_time(new_time=__import__("astropy.time").time.Time(EPOCH))
    urls = emitters._build_sp3_urls()
    assert len(urls) == 9  # final, rapid, ultra-rapid for the day before, of, and after
    assert all("/2447/" in url for url in urls)  # GPS week of 2026-12-01

    names = [
        "ESA0OPSULT_20263350000_02D_05M_ORB.SP3",
        "ESA0OPSRAP_20263350000_01D_05M_ORB.SP3",
        "ESA0MGNFIN_20263340000_01D_05M_ORB.SP3",
        "ESA0OPSRAP_20263340000_01D_05M_ORB.SP3",
        "notes.txt",
    ]
    selected = emitters._select_best_sp3_files([pl.Path(n) for n in names])
    assert [p.name for p in selected] == [names[2], names[1]]

    galileo = SatelliteEmitters(constellations=["gps", "galileo"])
    with pytest.raises(ValueError, match="Galileo"):
        galileo._select_best_sp3_files([pl.Path(names[1])])


def test_missing_sp3_files_raise_clearly(monkeypatch):
    monkeypatch.setattr("navtools.io.FileDownloader.download", lambda self, **_: [])
    with pytest.raises(RuntimeError, match="SP3"):
        SatelliteEmitters(constellations=["gps"]).process(utc_timestamps=TIMES)


@pytest.mark.filterwarnings(
    "ignore:.*dubious year", "ignore:.*polar motions", "ignore:.*IERS"
)  # 2029 is past the IERS tables
def test_satellites_sgp4_cannot_propagate_are_dropped():
    emitters = SatelliteEmitters(constellations=["starlink"])
    states = emitters.process(utc_timestamps=TIMES)
    # years past their TLE epoch, the lowest satellites have decayed
    with iers.conf.set_temp(
        "iers_degraded_accuracy", "warn"
    ):  # beyond the IERS predictions
        decayed = emitters.process(utc_timestamps=[EPOCH + dt.timedelta(days=3 * 365)])
    assert 0 < len(decayed) < len(states)
    assert set(decayed) <= set(emitters._tle_ids)  # also no longer propagated


def test_missing_tle_files_raise_clearly(monkeypatch):
    emitters = SatelliteEmitters(
        constellations=["starlink", "qianfan"]
    )  # no Qianfan fixture in either format
    with pytest.raises(RuntimeError, match="qianfan.tle"):
        emitters.process(utc_timestamps=TIMES)


def test_omm_carries_6_digit_catalog_numbers():
    # since 2026-07-11 new satellites get catalog numbers >= 100000, which only OMM can carry
    emitters = SatelliteEmitters(constellations=["kuiper"])  # OMM fixture only, no TLE
    states = emitters.process(utc_timestamps=TIMES)

    assert set(states) == {"KUIPER-00008", "KUIPER-00009", "KUIPER-00535"}
    assert emitters.get_prn("KUIPER-00535") == 101459
    radius = np.linalg.norm(states["KUIPER-00535"][0], axis=1)
    assert np.all(
        (radius > 6.6e6) & (radius < 7.4e6)
    )  # LEO; new satellites still raise orbit


def test_omm_matches_tle_and_invalid_omm_falls_back(monkeypatch, tmp_path):
    from_omm = SatelliteEmitters(constellations=["oneweb"]).process(
        utc_timestamps=TIMES
    )

    # an empty or truncated OMM file (as CelesTrak 403s once left in the mirror) is skipped
    (tmp_path / "oneweb.xml").write_bytes(b"")
    serve = FileDownloader.download

    def download(self, url, **kwargs):
        if url[0].endswith(".xml"):
            return [tmp_path / "oneweb.xml"]
        return serve(self, url, **kwargs)

    monkeypatch.setattr(FileDownloader, "download", download)
    from_tle = SatelliteEmitters(constellations=["oneweb"]).process(
        utc_timestamps=TIMES
    )

    assert set(from_omm) == set(from_tle) and len(from_omm) == 5
    for name in from_omm:
        # the same element set; TLE rounds its fields, worth meters at most
        np.testing.assert_allclose(from_omm[name][0], from_tle[name][0], atol=20)
