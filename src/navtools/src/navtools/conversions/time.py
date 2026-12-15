__all__ = ["datetime2gps"]

import datetime as dt

import numpy as np
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from navtools.constants import SECONDS_PER_WEEK


def datetime2gps(
    datetime: ArrayLike,
) -> (
    tuple[float, float, float]
    | tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
):
    """
    Convert a UTC datetime or array of UTC datetimes to GPS time.

    Returns the GPS seconds, GPS week, and GPS time of week (TOW). GPS time
    counts from January 6, 1980 and does not apply leap seconds, so it runs
    ahead of UTC by the leap seconds added since then (18 s since 2017).
    Leap seconds come from astropy's IERS leap-second table, which astropy
    refreshes when it expires, so leap seconds announced later are applied.

    Parameters
    ----------
    datetime : array_like of datetime.datetime
        A single or array of datetime objects to be converted to GPS time.
        If the input is a scalar, the output will be scalar as well.

    Returns
    -------
    tuple of (float or ndarray of float)
        A tuple containing:
        - GPS seconds: The number of seconds since the GPS epoch.
        - GPS week: The GPS week number.
        - GPS time of week: The time of week in seconds.

    Notes
    -----
    The input datetime(s) are assumed to be in UTC. If a naive datetime
    (without timezone information) is provided, it is assumed to be in UTC.
    Outputs are always arrays, also for a single datetime.

    Examples
    --------
    >>> from datetime import datetime
    >>> gps_seconds, gps_week, gps_tow = datetime2gps(datetime(2025, 7, 21, 17, 0, 0))
    >>> gps_seconds, gps_week, gps_tow
    (array([1.43715242e+09]), array([2376]), array([147618.]))
    """
    datetime_array: np.ndarray = np.atleast_1d(datetime)

    # ensure all datetimes are timezone-aware (assume UTC if naive)
    datetime_array = np.array(
        [
            time if time.tzinfo is not None else time.replace(tzinfo=dt.timezone.utc)
            for time in datetime_array
        ]
    )

    # astropy applies leap seconds from its IERS table, which it keeps current on its own
    gps_seconds = np.atleast_1d(Time(list(datetime_array), scale="utc").gps)
    gps_week = np.floor(gps_seconds / SECONDS_PER_WEEK).astype(int)
    gps_tow = gps_seconds % SECONDS_PER_WEEK

    if np.isscalar(datetime_array):
        return gps_seconds[0], gps_week[0], gps_tow[0]
    else:
        return gps_seconds, gps_week, gps_tow
