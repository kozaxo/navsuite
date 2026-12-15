"""Rebuild the ephemeris fixtures in this directory from full downloads.

The fixtures are small, real slices of the files navsim downloads for 2026-12-01:
- oneweb.xml: OMM for the oneweb.tle satellites, to compare OMM with TLE
- kuiper.xml: OMM only, including a 6-digit catalog number, which TLEs cannot carry
- ESA rapid SP3 orbits, GPS only, trimmed to the hours around 2026-12-01T00:00Z
- TLEs for satellites visible from the start of the flight_usa_sdx_01s_onego trajectory,
  plus a few that are not, so out-of-view filtering is exercised

Usage: python tests/data/build_fixtures.py <download dir>, where <download dir> is navtools'
cache (tempfile.gettempdir()/navtools) after a navsim run on 2026-12-01 with gps, starlink,
iridium and oneweb, plus OMM XML for oneweb and kuiper on day 335.
"""

import datetime as dt
import pathlib as pl
import sys
import xml.etree.ElementTree as ET

import numpy as np
from navgnss.los import compute_visibility
from navsim.emitters import SatelliteEmitters
from navsim.trajectories import load_sample_trajectory
from navtools.conversions import geodetic2ecef

HERE = pl.Path(__file__).parent
EPOCH = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)
SP3_WINDOWS = {  # file day -> kept epoch window
    "20263340000": (EPOCH - dt.timedelta(hours=2), EPOCH),
    "20263350000": (EPOCH, EPOCH + dt.timedelta(hours=2)),
    "20263360000": (
        EPOCH + dt.timedelta(days=1),
        EPOCH + dt.timedelta(days=1, minutes=15),
    ),
}
TLES = {
    "starlink": (12, 30),
    "iridium-NEXT": (3, 10),
    "oneweb": (3, 10),
}  # (visible, mask)
NOT_VISIBLE = 2  # per constellation


def trim_sp3(src: pl.Path, dst: pl.Path, start: dt.datetime, stop: dt.datetime):
    out, keep = [], True
    for line in src.read_text().splitlines():
        if line.startswith("*"):
            p = line.split()
            t = dt.datetime(*map(int, p[1:6]), tzinfo=dt.timezone.utc)
            keep = start <= t < stop
        elif line.startswith(("P", "V")) and line[1] != "G":
            continue
        if keep or not line.startswith(("*", "P", "V")):
            out.append(line.rstrip())
    dst.write_text("\n".join(out) + "\n")


def select_tles(src: pl.Path, dst: pl.Path, nvisible: int, mask: float):
    lines = src.read_text().splitlines()
    entries = [lines[i : i + 3] for i in range(0, len(lines) - 2, 3)]

    _, lat, lon, alt = load_sample_trajectory("flight_usa_sdx_01s_onego")
    rx = np.array(geodetic2ecef(lat=lat[0], lon=lon[0], alt=alt[0], deg=True))

    tmp = HERE / "_all.tle"
    tmp.write_text(src.read_text())
    emitters = SatelliteEmitters(constellations=[src.stem.split("-")[0]])
    emitters._downloader.download = lambda **_: tmp
    states = emitters.process(utc_timestamps=[EPOCH, EPOCH + dt.timedelta(minutes=5)])
    tmp.unlink()

    visible, hidden = [], []
    for name, (pos, _) in states.items():
        status, _, _ = compute_visibility(rx_pos=rx, emitter_pos=pos, mask_angle=mask)
        (visible if status.any() else hidden).append(name)

    keep = set(visible[:nvisible] + hidden[:NOT_VISIBLE])
    kept = [e for e in entries if e[0].strip() in keep]
    dst.write_text("".join(f"{e[0].rstrip()}\n{e[1]}\n{e[2]}\n" for e in kept))


def select_omm(src: pl.Path, dst: pl.Path, names: set, n6: int = 0, n5: int = 0):
    """Keep the named entries, plus the first n6 with 6-digit and n5 with 5-digit catalog numbers."""
    root = ET.parse(src).getroot()
    for omm in list(root):
        name = omm.find(".//OBJECT_NAME").text.strip()
        is_6_digit = len(omm.find(".//NORAD_CAT_ID").text) == 6
        if name in names:
            continue
        if is_6_digit and n6 > 0:
            n6 -= 1
            continue
        if not is_6_digit and n5 > 0:
            n5 -= 1
            continue
        root.remove(omm)
    ET.ElementTree(root).write(dst, encoding="UTF-8", xml_declaration=True)


def main(download_dir: pl.Path):
    for day, (start, stop) in SP3_WINDOWS.items():
        name = f"ESA0OPSRAP_{day}_01D_05M_ORB.SP3"
        trim_sp3(download_dir / name, HERE / name, start, stop)

    for name, (nvisible, mask) in TLES.items():
        src = download_dir / "2026" / "335" / f"{name}.tle"
        select_tles(src, HERE / f"{name}.tle", nvisible, mask)

    day = download_dir / "2026" / "335"
    oneweb = {
        line.strip() for line in (HERE / "oneweb.tle").read_text().splitlines()[::3]
    }
    select_omm(day / "oneweb.xml", HERE / "oneweb.xml", names=oneweb)
    select_omm(day / "kuiper.xml", HERE / "kuiper.xml", names=set(), n6=1, n5=2)


if __name__ == "__main__":
    main(pl.Path(sys.argv[1]))
