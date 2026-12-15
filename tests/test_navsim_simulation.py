import datetime as dt
import sys

import aspn23
import lcm
import numpy as np
import pytest
from conftest import DATA, EPOCH
from navgnss.navigators import WNLS, WNLSConfiguration
from navgnss.observables import ObservablePreprocessor, aspn2observables
from navsim.io import CONFIG_PATH
from navsim.simulations import (
    Constellation,
    MeasurementConfiguration,
    MeasurementSimulation,
    load_configuration,
)
from navsim.simulations import configuration as configuration_module
from navsim.simulations import simulation as simulation_module
from navsim.simulations.measurement import _find_local_minima, _partition_timeseries
from navsim.simulations.simulation import (
    create_lcm_log_path,
    create_trajectory,
    generate_timeseries,
    simulate,
)
from navtools.aspn import AspnDecoderLcm
from navtools.constants import EARTH_RATE, SPEED_OF_LIGHT
from navtools.io.parse import parse_sp3

SYS = aspn23.TypeSatnavSatelliteSystemSatelliteSystem
GPS_0005 = (
    EPOCH + dt.timedelta(minutes=5) - dt.timedelta(seconds=18)
)  # 00:05:00 GPS in UTC


def config(**overrides):
    gnss = Constellation(
        "gps", signals=["gps_l1c", "gps_l5i"], mask_angle=10, transmit_eirp=26.8
    )
    leo = [
        Constellation(
            "starlink", signals=["starlink_ku"], mask_angle=25, cn0_attenuation=20
        ),
        Constellation("iridium", signals=["iridium_l"], mask_angle=10),
    ]
    kwargs = dict(
        constellation=[gnss, *leo],
        rx_clock_type="ocxo",
        rx_noise=False,
        ionosphere=False,
        troposphere=False,
    )
    return MeasurementConfiguration(**{**kwargs, **overrides})


def static_receiver(n):
    times, _ = generate_timeseries(GPS_0005, duration=n - 1, fsim=1)
    rx_pos, rx_vel = create_trajectory(
        "flight_usa_sdx_01s_onego", times, is_static=True
    )
    datetimes = [GPS_0005 + dt.timedelta(seconds=t) for t in times]
    return datetimes, rx_pos, rx_vel


def run(n=5, **overrides):
    datetimes, rx_pos, rx_vel = static_receiver(n)
    sim = MeasurementSimulation(config(**overrides))
    blocks = list(sim.simulate(utc_timestamps=datetimes, rx_pos=rx_pos, rx_vel=rx_vel))
    satnav = [msg for block in blocks for msg in block[0]]
    return satnav, rx_pos, sim


def test_messages_carry_gps_time_and_sp3_states():
    satnav, _, _ = run()
    first = satnav[0]

    # 00:04:42 UTC is 00:05:00 GPS: week 2447, second 172800 + 300
    assert first.receiver_clock_time.week_number == 2447
    assert first.receiver_clock_time.seconds_of_week == 173100.0

    # the satellite states reported at that time are the SP3 records for 00:05:00 GPS
    sp3 = parse_sp3(DATA / "ESA0OPSRAP_20263350000_01D_05M_ORB.SP3", "G")
    gps = {
        sv.prn: sv
        for sv in first.sv_data
        if sv.satellite_system.satellite_system == SYS.SYS_GPS
    }
    assert len(gps) >= 6
    for prn, sv in gps.items():
        record = sp3[f"G{prn:02d}"][1][1, :3]  # second epoch in the file: 00:05:00
        np.testing.assert_allclose(sv.sv_pos, record, atol=1e-3)


def test_message_contents():
    satnav, _, sim = run()
    first = satnav[0]
    systems = {o.satellite_system.satellite_system for o in first.obs}
    assert systems == {SYS.SYS_GPS, SYS.SYS_STARLINK, SYS.SYS_IRIDIUM}
    assert len(first.obs) == len(first.sv_data)
    assert first.num_signal_types == 4  # L1C, L5I, LEO_KU, LEO_L

    starlink_prns = {
        o.prn
        for o in first.obs
        if o.satellite_system.satellite_system == SYS.SYS_STARLINK
    }
    assert starlink_prns <= set(sim._emitters.prns.values())
    assert all(1 <= o.prn < 2**31 for o in first.obs)  # ASPN prn is int32


def test_pseudoranges_and_doppler_match_geometry():
    satnav, rx_pos, _ = run()

    def gps_l1(msg):
        return {
            o.prn: (o, sv)
            for o, sv in zip(msg.obs, msg.sv_data)
            if o.satellite_system.satellite_system == SYS.SYS_GPS
            and o.signal_descriptor.signal_descriptor.name == "L1C"
        }

    epochs = [gps_l1(msg) for msg in satnav]
    prns = sorted(set.intersection(*[set(e) for e in epochs]))
    ref, others = prns[0], prns[1:]

    def geometric_range(sv_pos, rx):
        tau = (
            np.linalg.norm(sv_pos - rx) / SPEED_OF_LIGHT
        )  # Sagnac: Earth turns during transit
        w = EARTH_RATE * tau
        rotated = np.array([[1, w, 0], [-w, 1, 0], [0, 0, 1]]) @ sv_pos
        return np.linalg.norm(rotated - rx)

    # differencing satellites cancels the receiver clock
    for k, epoch in enumerate(epochs):
        for prn in others:
            measured = epoch[prn][0].pseudorange - epoch[ref][0].pseudorange
            expected = geometric_range(
                epoch[prn][1].sv_pos, rx_pos[k]
            ) - geometric_range(epoch[ref][1].sv_pos, rx_pos[k])
            assert measured == pytest.approx(expected, abs=1e-3)

    # Doppler agrees with how the pseudorange differences change over 2 s
    wavelength = SPEED_OF_LIGHT / epochs[0][ref][0].frequency
    for prn in others:
        diff = [e[prn][0].pseudorange - e[ref][0].pseudorange for e in epochs]
        rate = [
            -(e[prn][0].pseudorange_rate - e[ref][0].pseudorange_rate) * wavelength
            for e in epochs
        ]
        assert (diff[3] - diff[1]) / 2 == pytest.approx(rate[2], abs=1e-3)


def test_lcm_log_round_trip_solves_the_receiver(tmp_path):
    datetimes, rx_pos, rx_vel = static_receiver(3)
    log_path = tmp_path / "sim.log"
    MeasurementSimulation(config()).simulate_to_lcm(
        datetimes, rx_pos, rx_vel, log_path=log_path
    )

    decoder = AspnDecoderLcm()
    wnls = WNLS(
        WNLSConfiguration(
            reference_system="gps", is_weighted=False, include_velocity=True
        )
    )
    channels = []
    for event in lcm.EventLog(str(log_path)):
        channels.append(event.channel)
        if event.channel == MeasurementSimulation.SATNAV_CHANNEL:
            pre = ObservablePreprocessor(
                raw_observables=aspn2observables(decoder.decode(event)[1])
            )
            pre.filter_by_system(systems=["gps"])
            pre.filter_by_signal(signals=["L1C"])
            wnls.update(observables=pre.filtered_observables)
            np.testing.assert_allclose(wnls.position, rx_pos[0], atol=1e-3)
            np.testing.assert_allclose(wnls.velocity, 0.0, atol=1e-3)

    assert channels.count(MeasurementSimulation.SATNAV_CHANNEL) == 3
    assert channels.count(MeasurementSimulation.TRUE_POS_CHANNEL) == 3


def test_errors_are_applied():
    clean, _, _ = run(n=2)
    noisy, _, _ = run(
        n=2,
        rx_noise=True,
        ionosphere=True,
        troposphere=True,
        pseudorange_awgn_sigma=1.0,
        doppler_awgn_sigma=0.1,
    )
    clean_obs, noisy_obs = clean[0].obs, noisy[0].obs
    assert [o.prn for o in clean_obs] == [o.prn for o in noisy_obs]
    assert all(n.pseudorange_variance > 0 for n in noisy_obs)
    assert all(c.pseudorange_variance == 0 for c in clean_obs)
    # ionosphere and troposphere only add delay; noise is small next to them for GPS
    gps = [
        (c, n)
        for c, n in zip(clean_obs, noisy_obs)
        if c.satellite_system.satellite_system == SYS.SYS_GPS
    ]
    assert all(n.pseudorange - c.pseudorange > 0 for c, n in gps)
    assert not noisy[0].obs[0].iono_correction_applied


def test_lookahead_drops_satellites_never_in_view():
    datetimes, rx_pos, rx_vel = static_receiver(61)
    sim = MeasurementSimulation(
        config(
            constellation=[
                Constellation("starlink", signals=["starlink_ku"], mask_angle=25)
            ]
        )
    )
    blocks = list(sim.simulate(utc_timestamps=datetimes, rx_pos=rx_pos, rx_vel=rx_vel))
    assert (
        0 < len(sim._emitters._tle_ids) < 14
    )  # the fixture's out-of-view satellites are gone
    assert sum(msg is not None for msg in blocks[0][0]) > 0


# simulation and configuration
def test_simulate_from_config(tmp_path, monkeypatch):
    cfg = tmp_path / "run.toml"
    cfg.write_text(
        """
initial_datetime = 2026-11-30T19:04:42-05:00
duration = 2
fsim = 1
trajectory_name = "flight_usa_sdx_01s_onego"
rx_clock_type = "ocxo"
rx_noise = true
ionosphere = true
troposphere = true
unused_option = 1

[[constellation]]
reference_constellation = "gps"
signals = ["gps_l1c"]
mask_angle = 10
"""
    )
    monkeypatch.setattr(configuration_module, "select_file", lambda **_: cfg)

    path, loaded = load_configuration(dir=tmp_path)
    assert loaded.general.initial_datetime == GPS_0005  # converted to UTC
    assert loaded.measurement.constellation[0].transmit_eirp == 29.5  # default

    monkeypatch.setattr(
        sys,
        "argv",
        ["navsim", "--config-dir", str(tmp_path), "--log-dir", str(tmp_path / "logs")],
    )
    simulation_module.main()
    log = tmp_path / "logs" / "2026-12-01_00-04-42Z_run.log"
    assert len(list(lcm.EventLog(str(log)))) == 9  # 3 epochs x 3 channels


def test_shipped_configs_load(monkeypatch):
    for path in sorted(CONFIG_PATH.glob("*.toml")):
        monkeypatch.setattr(configuration_module, "select_file", lambda **_: path)
        _, loaded = load_configuration(dir=CONFIG_PATH)
        assert loaded.general.initial_datetime.tzinfo == dt.timezone.utc
        MeasurementSimulation(
            loaded.measurement
        )  # names every clock, signal and constellation


def test_missing_config_fields(tmp_path, monkeypatch):
    cfg = tmp_path / "bad.toml"
    cfg.write_text("duration = 1\n")
    monkeypatch.setattr(configuration_module, "select_file", lambda **_: cfg)
    with pytest.raises(ValueError, match="Missing required fields"):
        load_configuration(dir=tmp_path)


def test_log_path_is_portable(tmp_path):
    path = create_lcm_log_path(EPOCH, tmp_path / "cfg.toml", tmp_path)
    assert path.name == "2026-12-01_00-00-00Z_cfg.log" and ":" not in path.name


def test_trajectory_helpers():
    times, datetimes = generate_timeseries(EPOCH, duration=2.0, fsim=2.0)
    assert times == [0.0, 0.5, 1.0, 1.5, 2.0] and datetimes[-1] == EPOCH + dt.timedelta(
        seconds=2
    )

    # past the end of the recorded trajectory the receiver holds its last position
    rx_pos, rx_vel = create_trajectory(
        "flight_usa_sdx_01s_onego", [0.0, 1e7], is_static=False
    )
    assert not np.isnan(rx_pos).any() and np.all(rx_vel[1] == 0)


def test_measurement_helpers():
    assert [len(p) for p in _partition_timeseries(list(range(1100)))] == [512, 512, 76]
    np.testing.assert_array_equal(
        _find_local_minima(np.array([0, 5, 1, 7, 3, 2])), [0, 2, 5]
    )


def test_simulate_needs_a_config(tmp_path, monkeypatch):
    monkeypatch.setattr(configuration_module, "select_file", lambda **_: None)
    with pytest.raises(TypeError):
        simulate(config_dir=tmp_path, log_dir=tmp_path)
