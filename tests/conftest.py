import datetime as dt
import pathlib as pl

import numpy as np
import pytest
from astropy.utils import iers
from navtools.io import FileDownloader
from navtools.io.downloader import path_from_url

DATA = pl.Path(__file__).parent / "data"

# 2026-12-01T00:00Z: the date the files in tests/data were cut from
EPOCH = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)

REAL_DOWNLOAD = FileDownloader.download  # for the downloader's own tests

# use the IERS-A table bundled with astropy (measurements plus a year of predictions) instead of
# downloading one; without this, astropy 6 (the last for Python 3.10) offline only has IERS-B,
# which ends before the fixture date
iers.conf.auto_download = False
iers.earth_orientation_table.set(iers.IERS_A.open(iers.IERS_A_FILE))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Serve every FileDownloader request from tests/data; URLs with no fixture fail like 404s."""

    def download(self, url, **_):
        urls = [url] if isinstance(url, str) else url
        # the real downloader returns .gz files decompressed
        names = [
            path_from_url(u, parent_path=pl.Path()).name.removesuffix(".gz")
            for u in urls
        ]
        found = [DATA / name for name in names if (DATA / name).exists()]
        return found[0] if len(found) == 1 else found

    monkeypatch.setattr(FileDownloader, "download", download)


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)
