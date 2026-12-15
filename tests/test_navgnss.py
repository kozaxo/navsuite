import numpy as np
import pytest
from navgnss.los import (
    compute_az_and_el,
    compute_range,
    compute_range_and_uv,
    compute_range_rate,
    compute_visibility,
)
from navgnss.navigators import WNLS, WNLSConfiguration
from navgnss.observables import ObservablePreprocessor, Observables
from navtools.conversions import geodetic2ecef

RX = np.array(geodetic2ecef(lat=37.6, lon=-122.4, alt=10.0, deg=True))


def enu_to_ecef_direction(east, north, up, lat=37.6, lon=-122.4):
    lat, lon = np.radians(lat), np.radians(lon)
    e = np.array([-np.sin(lon), np.cos(lon), 0])
    n = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    u = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return east * e + north * n + up * u


# los
def test_az_el_and_visibility():
    overhead = RX + 2e7 * enu_to_ecef_direction(0, 0, 1)
    north_low = RX + 2e7 * enu_to_ecef_direction(0, np.cos(0.1), np.sin(0.1))
    east_below = RX + 2e7 * enu_to_ecef_direction(1, 0, -0.1)

    az, el = compute_az_and_el(rx_pos=RX, emitter_pos=north_low)
    assert np.degrees(az[0]) == pytest.approx(0, abs=1e-6)
    assert el[0] == pytest.approx(0.1, abs=1e-6)

    rx = np.tile(RX, (3, 1))
    emitters = np.array([overhead, north_low, east_below])
    visible, az, el = compute_visibility(rx_pos=rx, emitter_pos=emitters, mask_angle=10)
    assert visible.tolist() == [True, False, False]
    assert np.degrees(el[0]) == pytest.approx(90, abs=1e-6)
    assert np.degrees(az[2]) == pytest.approx(90, abs=1e-3)


def test_range_and_range_rate():
    emitter = RX + np.array([3.0, 4.0, 0.0])
    assert compute_range(RX, emitter)[0] == pytest.approx(5.0)

    rng, uv = compute_range_and_uv(rx_pos=RX, emitter_pos=emitter)
    np.testing.assert_allclose(uv, [[-0.6, -0.8, 0.0]])

    # emitter moving toward the receiver: range decreasing
    rate = compute_range_rate(rx_vel=np.zeros(3), emitter_vel=uv * 10, unit_vector=uv)
    assert rate[0] == pytest.approx(-10.0)


@pytest.mark.parametrize("nepochs", [2, 3, 4])  # 3 epochs once mixed up axes and epochs
def test_range_rate_matches_finite_difference(nepochs):
    t = np.arange(nepochs, dtype=float)
    emitter_vel = np.array([1200.0, -3400.0, 560.0])
    emitter_pos = (
        RX + 2e7 * enu_to_ecef_direction(0.3, 0.2, 1) + t[:, None] * emitter_vel
    )
    rx = np.tile(RX, (nepochs, 1))

    rng, uv = compute_range_and_uv(rx_pos=rx, emitter_pos=emitter_pos)
    rate = compute_range_rate(
        rx_vel=np.zeros((nepochs, 3)),
        emitter_vel=np.tile(emitter_vel, (nepochs, 1)),
        unit_vector=uv,
    )
    assert uv.shape == (nepochs, 3)
    np.testing.assert_allclose((rate[:-1] + rate[1:]) / 2, np.diff(rng), atol=0.01)


# observables
def make_observables(systems, signals):
    n = len(systems)
    return Observables(
        system=np.array(systems),
        prn=np.arange(n),
        signal=np.array(signals),
        pranges=np.ones(n),
        prange_sigmas=np.ones(n),
        prange_rates=np.ones(n),
        prange_rate_sigmas=np.ones(n),
        cn0=np.ones(n),
        sv_pos=np.ones((n, 3)),
        sv_vel=np.ones((n, 3)),
    )


def test_preprocessor_filters():
    raw = make_observables(["gps", "gps", "starlink"], ["L1C", "L5I", "LEO_KU"])

    pre = ObservablePreprocessor(raw_observables=raw)
    pre.filter_by_system(systems=["GPS"])
    assert pre.filtered_observables.prn.tolist() == [0, 1]

    pre.filter_by_signal(signals=["l1c"])
    assert pre.filtered_observables.prn.tolist() == [0]

    with pytest.raises(RuntimeError):
        pre.filter_by_signal(signals=["LEO_KU"])
    with pytest.raises(RuntimeError):
        ObservablePreprocessor(raw_observables=raw).filter_by_system(
            systems=["galileo"]
        )


# navigators
def synthetic_fix(rx_vel, biases, drifts):
    """Satellites spread over the sky, with pseudoranges built the way WNLS models them."""
    directions = [(0, 0, 1), (1, 0, 0.3), (-1, 0, 0.3), (0, 1, 0.3), (0, -1, 0.3),
                  (1, 1, 0.8), (-1, 1, 0.5), (1, -1, 0.6), (-1, -1, 0.4)]  # fmt: skip
    systems = np.array(["gps"] * 5 + ["galileo"] * 4)
    sv_pos = np.array(
        [RX + 2.2e7 * enu_to_ecef_direction(*d) / np.linalg.norm(d) for d in directions]
    )
    sv_vel = np.random.default_rng(1).normal(0, 3000, sv_pos.shape)

    wnls = WNLS(
        WNLSConfiguration(
            reference_system="gps", is_weighted=True, include_velocity=True
        )
    )
    wnls._rx_pos = RX
    sv_pos_tx, sv_vel_tx = wnls._apply_sagnac_rotation(sv_pos, sv_vel)
    rng = compute_range(RX, sv_pos_tx)
    uv = (RX - sv_pos_tx) / rng[:, None]
    bias = np.where(systems == "gps", *biases)
    drift = np.where(systems == "gps", *drifts)

    n = systems.size
    return Observables(
        system=systems,
        prn=np.arange(n),
        signal=np.array(["L1C"] * n),
        pranges=rng + bias,
        prange_sigmas=np.full(n, 3.0),
        prange_rates=np.einsum("ij,ij->i", uv, rx_vel - sv_vel_tx) + drift,
        prange_rate_sigmas=np.full(n, 0.1),
        cn0=np.linspace(35, 50, n),
        sv_pos=sv_pos,
        sv_vel=sv_vel,
    )


@pytest.mark.parametrize("is_weighted", [True, False])
def test_wnls_recovers_position_velocity_and_clocks(is_weighted):
    rx_vel = np.array([100.0, -50.0, 5.0])
    observables = synthetic_fix(rx_vel, biases=(150.0, -40.0), drifts=(2.0, -1.0))
    config = WNLSConfiguration(
        reference_system="gps", is_weighted=is_weighted, include_velocity=True
    )
    wnls = WNLS(config)
    wnls.update(observables=observables)
    first_fix = wnls.position.copy()
    wnls._initialize_estimate = (
        None  # later epochs start from the last fix, not a re-guess
    )
    wnls.update(observables=observables)  # and must give the same answer

    np.testing.assert_allclose(wnls.position, first_fix, atol=1e-3)

    np.testing.assert_allclose(wnls.position, RX, atol=1e-3)
    np.testing.assert_allclose(wnls.clock_bias, [150.0, -40.0], atol=1e-3)
    # velocity is solved with the converged geometry, so it is exact up to the last iteration
    np.testing.assert_allclose(wnls.velocity, rx_vel, atol=1e-3)
    np.testing.assert_allclose(wnls.clock_drift, [2.0, -1.0], atol=1e-3)


def test_wnls_needs_reference_system(capsys):
    observables = synthetic_fix(np.zeros(3), biases=(0.0, 0.0), drifts=(0.0, 0.0))
    observables = observables.apply_indices(observables.system == "galileo")
    wnls = WNLS(
        WNLSConfiguration(
            reference_system="gps", is_weighted=False, include_velocity=False
        )
    )
    wnls.update(observables=observables)
    assert "reference system is unavailable" in capsys.readouterr().out
    assert wnls.position.size == 0
