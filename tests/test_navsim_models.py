import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import (
    ITRS,
    TEME,
    CartesianDifferential,
    CartesianRepresentation,
)
from astropy.time import Time
from conftest import EPOCH
from navsim.channel import (
    compute_carrier_to_noise,
    compute_klobuchar_delay,
    compute_saastamoinen_delay,
)
from navsim.clock import NAVIGATION_CLOCKS, compute_clock_states
from navsim.conversions import C_teme2itrf, teme2itrf
from navsim.receiver import compute_dll_sigma, compute_fll_sigma, compute_pll_sigma
from navsim.trajectories import (
    interpolate_trajectory,
    load_sample_trajectory,
    translate_trajectory,
)
from navtools.conversions import geodetic2ecef

RX = np.array(geodetic2ecef(lat=37.6, lon=-122.4, alt=10.0, deg=True))
L1, L5 = 1575.42e6, 1176.45e6


# channel
def test_klobuchar():
    el = np.radians([90.0, 30.0, 10.0])
    delay = compute_klobuchar_delay(
        receiver_ecef=RX,
        azimuth_rad=np.zeros(3),
        elevation_rad=el,
        time_of_week_s=50400.0,
        fcarrier=L1,
    )
    assert np.all((delay > 1) & (delay < 50))  # meters, plausible daytime L1 delays
    assert np.all(np.diff(delay) > 0)  # lower elevation, longer slant path

    l5 = compute_klobuchar_delay(RX, 0.0, el[0], 50400.0, fcarrier=L5)
    assert isinstance(l5, float)
    assert l5 == pytest.approx(delay[0] * (L1 / L5) ** 2)


def test_saastamoinen():
    zenith = compute_saastamoinen_delay(rx_ecef=RX, elevation_rad=np.pi / 2)
    assert zenith[0] == pytest.approx(2.4, abs=0.1)  # sea-level zenith delay

    low = compute_saastamoinen_delay(rx_ecef=RX, elevation_rad=np.radians(10))
    assert low[0] > 5 * zenith[0]

    high = np.array(geodetic2ecef(lat=37.6, lon=-122.4, alt=20e3, deg=True))
    out = compute_saastamoinen_delay(
        rx_ecef=np.array([RX, high, RX]), elevation_rad=np.array([1.0, 1.0, -0.1])
    )
    assert out[0] > 0 and out[1] == 0 and out[2] == 0  # too high, below horizon
    assert compute_saastamoinen_delay(rx_ecef=high, elevation_rad=1.0)[0] == 0


def test_carrier_to_noise():
    cn0 = compute_carrier_to_noise(range=2.02e7, transmit_eirp=26.8, fcarrier=L1)
    assert 40 < cn0 < 50  # typical GPS L1 C/N0 [dB-Hz]
    farther = compute_carrier_to_noise(range=4.04e7, transmit_eirp=26.8, fcarrier=L1)
    assert cn0 - farther == pytest.approx(20 * np.log10(2))
    assert compute_carrier_to_noise(
        2.02e7, 26.8, L1, cn0_attenuation=3
    ) == pytest.approx(cn0 - 3)


# clock
def test_clock_states():
    bias, drift = compute_clock_states(h0=2e-25, h2=6e-25, T=1.0, nperiods=100)
    assert bias.shape == drift.shape == (100,)
    assert set(NAVIGATION_CLOCKS) == {
        "low_quality_tcxo",
        "high_quality_tcxo",
        "ocxo",
        "rubidium",
        "cesium",
    }

    for kwargs in [dict(nperiods=0), dict(T=0.0), dict(h0=-1.0)]:
        with pytest.raises(ValueError):
            compute_clock_states(**{"h0": 1e-25, "h2": 1e-25, "T": 1.0, **kwargs})


def test_worse_clock_wanders_further():
    np.random.seed(0)
    tcxo, _ = compute_clock_states(
        **_h(NAVIGATION_CLOCKS["low_quality_tcxo"]), T=1.0, nperiods=600
    )
    np.random.seed(0)
    rb, _ = compute_clock_states(
        **_h(NAVIGATION_CLOCKS["rubidium"]), T=1.0, nperiods=600
    )
    assert np.abs(tcxo).max() > 100 * np.abs(rb).max()


def _h(clock):
    return dict(h0=clock.h0, h2=clock.h2)


# receiver
def test_tracking_loop_sigmas_shrink_with_cn0():
    cn0 = np.array([25.0, 35.0, 45.0])
    for sigma in [
        compute_pll_sigma(cn0),
        compute_pll_sigma(cn0, data_channel=False),
        compute_fll_sigma(cn0, fcarrier=L1),
        compute_dll_sigma(cn0),
    ]:
        assert np.all(sigma > 0) and np.all(np.diff(sigma) < 0)


@pytest.mark.parametrize(
    "spacing", [0.5, 0.1, 0.01]
)  # wide, narrow and very narrow correlator
@pytest.mark.parametrize("noncoherent", [True, False])
def test_dll_sigma_branches(spacing, noncoherent):
    sigma = compute_dll_sigma(
        np.array([30.0, 45.0]), correlator_spacing=spacing, noncoherent=noncoherent
    )
    assert np.all(np.isfinite(sigma)) and sigma[0] > sigma[1]


# conversions
def test_teme2itrf_matches_astropy():
    time = Time([EPOCH, EPOCH.replace(minute=10)])
    teme_pos = np.array([[[6878.0, 0.0, 0.0], [0.0, 6878.0, 100.0]]])  # [km], (N, T, 3)
    teme_vel = np.array([[[0.0, 7.6, 0.0], [-7.6, 0.0, 0.1]]])  # [km/s]

    itrf_pos, itrf_vel = teme2itrf(time, teme_pos, teme_vel)

    teme = TEME(
        CartesianRepresentation(
            teme_pos[0].T * u.km,
            differentials=CartesianDifferential(teme_vel[0].T * u.km / u.s),
        ),
        obstime=time,
    )
    itrs = teme.transform_to(ITRS(obstime=time))
    np.testing.assert_allclose(
        itrf_pos[0], itrs.cartesian.xyz.to_value(u.km).T, atol=1e-6
    )
    np.testing.assert_allclose(
        itrf_vel[0], itrs.velocity.d_xyz.to_value(u.km / u.s).T, atol=1e-6
    )

    C = C_teme2itrf(time)
    np.testing.assert_allclose(
        C @ C.transpose(0, 2, 1), np.broadcast_to(np.eye(3), C.shape), atol=1e-12
    )


# trajectories
def test_trajectories():
    time, lat, lon, alt = load_sample_trajectory("flight_usa_sdx_01s_onego")
    assert (
        time[0] == 0
        and np.all(np.diff(time) > 0)
        and lat.shape == lon.shape == alt.shape
    )

    moved = translate_trajectory(
        lat, lon, alt, lat0=10.0, lon0=20.0, alt0=0.0, deg=True
    )
    assert np.degrees(moved.lat[0]) == pytest.approx(10.0) and np.degrees(
        moved.lon[0]
    ) == pytest.approx(20.0)

    pos, vel = interpolate_trajectory(time, lat, lon, alt, new_time=time[:10], deg=True)
    expected = np.array(
        geodetic2ecef(lat=lat[:10], lon=lon[:10], alt=alt[:10], deg=True)
    )
    np.testing.assert_allclose(np.array(pos), expected, atol=1e-6)

    pos, vel, accel = interpolate_trajectory(
        time, lat, lon, alt, new_time=[time[-1] + 1], deg=True, include_accel=True
    )
    assert np.isnan(pos.x[0])  # no extrapolation
