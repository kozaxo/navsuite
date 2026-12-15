import numpy as np
import plotly.graph_objects as go
import pytest
import pyvista as pv
from navplot.geo import GeoplotData, igeoplot
from navplot.plotter import NavPlotter
from navplot.satellites import (
    NavplotConstellation,
    _find_first_valid_positions,
    _pyvista_lines_from_array,
    plot_satellites,
)
from navtools.conversions import geodetic2ecef
from navtools.plot import GeoplotData as LegacyGeoplotData
from navtools.plot import igeoplot as legacy_igeoplot

FOCAL = np.array(geodetic2ecef(lat=39.7, lon=-105.0, alt=0.0, deg=True))


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    """Build plots without a display, a browser or the globe texture download."""
    pv.OFF_SCREEN = True
    texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(pv.examples, "load_globe_texture", lambda: texture)
    monkeypatch.setattr(pv.Plotter, "show", lambda self, *a, **k: None)
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: None)


def constellation(name, nsats=3, nepochs=4):
    rng = np.random.default_rng(len(name))
    positions = {f"{name}-{i}": rng.normal(0, 2e7, (nepochs, 3)) for i in range(nsats)}
    positions[f"{name}-0"][0] = np.nan  # rises after the first epoch
    velocities = {k: np.zeros_like(v) for k, v in positions.items()}
    return NavplotConstellation(name=name, positions=positions, velocities=velocities)


def test_helpers():
    positions = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    positions[0, 0] = np.nan
    np.testing.assert_array_equal(
        _find_first_valid_positions(positions), [positions[0, 1], positions[1, 0]]
    )

    lines = _pyvista_lines_from_array(positions)
    assert lines.n_points == 6 and lines.n_lines == 2

    single = NavplotConstellation(
        "gps", positions={"G01": np.ones(3)}, velocities={"G01": np.ones(3)}
    )
    assert single.positions["G01"].shape == (1, 3)


def test_navplotter_keeps_the_focal_camera():
    plotter = NavPlotter()
    plotter.plot_earth(focal_position=FOCAL, focal_position_name="Denver")
    camera = plotter.camera.position

    plotter.plot_satellites(
        [constellation("gps"), constellation("starlink")], include_labels=True
    )
    plotter.plot_ecef()
    plotter.add_triad()
    assert plotter.camera.position == camera  # adding data must not re-plot the Earth
    assert {"earth", "gps", "starlink"} <= set(plotter.actors)
    plotter.close()


def test_plot_satellites_function():
    plot_satellites(
        [constellation("gps", nepochs=1)], focal_position=FOCAL, include_labels=True
    )
    plot_satellites([constellation("starlink")])


@pytest.mark.parametrize(
    "plot, data_class", [(igeoplot, GeoplotData), (legacy_igeoplot, LegacyGeoplotData)]
)
def test_igeoplot_writes_html(tmp_path, plot, data_class):
    lat, lon = np.array([37.6, 37.7, 37.8]), np.array([-122.4, -122.3, -122.2])
    flight = data_class(
        label="flight", lat=lat, lon=lon, alt=np.zeros(3), time=np.arange(3.0)
    )
    tall = data_class(label="tall", lat=lat * 1.01, lon=lon, color="red")
    plot([flight, tall], output_path=tmp_path)
    assert "flight" in (tmp_path / "interactive_geoplot.html").read_text(
        encoding="utf-8"
    )


def test_geoplot_data_in_radians():
    data = GeoplotData(label="r", lat=[np.pi / 4], lon=[0.0], deg=False)
    assert data.lat[0] == pytest.approx(45.0)
