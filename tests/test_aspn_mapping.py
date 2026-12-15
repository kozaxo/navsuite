import aspn23_lcm
import numpy as np
from aspn23 import (
    MeasurementSatnavWithSvData,
    TypeHeader,
    TypeSatnavTime,
    TypeSatnavTimeTimeReference,
    TypeTimestamp,
)
from aspn23_lcm_conversions import measurement_satnav_with_sv_data_to_lcm
from navgnss.observables import aspn2observables
from navgnss.signals import SATELLITE_SIGNALS, LeoSatelliteSignal
from navsim.emitters import SatelliteEmitters
from navsim.simulations.measurement import (
    _create_aspn_satnav_obs,
    _create_aspn_satnav_sv_data,
    _to_aspn_signal,
    _to_aspn_system,
)


def test_every_constellation_has_an_aspn_system():
    for constellation in SatelliteEmitters.SUPPORTED_CONSTELLATIONS:
        _to_aspn_system(constellation=constellation)


def test_every_signal_has_an_aspn_descriptor():
    for name, signal in SATELLITE_SIGNALS.items():
        constellation = "starlink" if isinstance(signal, LeoSatelliteSignal) else "gps"
        _to_aspn_signal(constellation=constellation, signal_name=name)


def test_lcm_round_trip_to_observables():
    one = np.ones(1)
    time = [TypeSatnavTime(1, 0.0, TypeSatnavTimeTimeReference(0))]
    obs, sv_data = [], []

    for constellation, signal, prn in [
        ("gps", "GPS_L1C", 5),
        ("starlink", "STARLINK_KU", 32000),
    ]:
        system = _to_aspn_system(constellation=constellation)
        obs += list(
            _create_aspn_satnav_obs(
                one,
                system,
                _to_aspn_signal(constellation, signal),
                prn,
                1.0,
                one,
                one,
                one,
                one,
                one,
                one,
                one,
                [0],
                False,
                False,
            )
        )
        sv_data += list(
            _create_aspn_satnav_sv_data(
                one, prn, system, time, np.ones((1, 3)), np.ones((1, 3)), one, one
            )
        )

    msg = MeasurementSatnavWithSvData(
        header=TypeHeader(0, 0, 0, 0),
        time_of_validity=TypeTimestamp(0),
        receiver_clock_time=time[0],
        num_signal_types=2,
        obs=obs,
        sv_data=sv_data,
        integrity=[],
    )
    encoded = measurement_satnav_with_sv_data_to_lcm(msg).encode()
    decoded = aspn23_lcm.measurement_satnav_with_sv_data.decode(encoded)

    observables = aspn2observables(satnav_msg=decoded)

    assert observables.system.tolist() == ["gps", "starlink"]
    assert observables.signal.tolist() == ["L1C", "LEO_KU"]
    assert observables.prn.tolist() == [5, 32000]
