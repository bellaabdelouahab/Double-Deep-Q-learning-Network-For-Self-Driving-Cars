import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from sdc import geometry as geo
from sdc.settings import SettingsError
from sdc.sim.car import MASS_PER_AREA, Car, CarProfile, footprint_from_image


def test_builtin_car_outline_follows_the_image():
    car = Car.builtin()
    fp = car.footprint
    assert 8 <= len(fp) <= 24
    assert geo.polygon_area(fp) > 0  # counter-clockwise
    assert fp[:, 0].min() == pytest.approx(-0.45, abs=0.01)
    assert fp[:, 0].max() == pytest.approx(0.45, abs=0.01)
    assert fp[:, 1].max() == pytest.approx(0.25, abs=0.01)
    # the mirrors stick out, so the outline is clearly not a box or a convex hull
    assert geo.polygon_area(fp) < 0.9 * 0.9 * 0.5
    assert geo.polygon_area(fp) < 0.97 * ConvexHull(fp).volume


def test_derived_params():
    p = CarProfile(id="c", length=0.5, width=0.2).params()
    assert p.wheelbase == pytest.approx(0.3)
    assert p.lf + p.lr == pytest.approx(p.wheelbase)
    assert p.mass == pytest.approx(MASS_PER_AREA * 0.1)
    assert p.yaw_inertia == pytest.approx(p.mass * (0.25 + 0.04) / 12)
    assert p.max_steer == pytest.approx(math.radians(24))


def test_explicit_params_win():
    p = CarProfile(id="c", wheelbase=0.4, cg_to_front=0.1, mass=5.0, yaw_inertia=0.2).params()
    assert (p.wheelbase, p.lf, p.lr, p.mass, p.yaw_inertia) == pytest.approx(
        (0.4, 0.1, 0.3, 5.0, 0.2)
    )


def test_resizing_scales_the_car():
    small = CarProfile(id="c", length=0.55, width=0.3).params()
    big = CarProfile(id="c", length=1.1, width=0.6).params()
    assert big.wheelbase == pytest.approx(2 * small.wheelbase)
    assert big.mass == pytest.approx(4 * small.mass)


@pytest.mark.parametrize(
    "bad",
    [
        {"length": 0},
        {"wheelbase": 1.5},
        {"max_steer_deg": 70},
        {"footprint_alpha": 1.0},
        {"footprint": [(0, 0), (1, 0)]},
    ],
)
def test_profile_rejects_bad_values(bad):
    with pytest.raises(SettingsError):
        CarProfile(id="c", **bad)


def test_explicit_footprint_overrides_image(tmp_path):
    clockwise = [(0.2, 0.1), (0.2, -0.1), (-0.2, -0.1), (-0.2, 0.1)]
    (tmp_path / "car.json").write_text(
        json.dumps({"schema": 1, "id": "box", "footprint": clockwise})
    )
    car = Car.load(tmp_path)
    assert geo.polygon_area(car.footprint) == pytest.approx(0.08)  # flipped to ccw


def draw_shape(path, size, polygon):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(img).polygon(polygon, fill=(255, 0, 0, 255))
    img.save(path)


def test_concave_shape_is_kept(tmp_path):
    # a "T": wide bar at the top (front), narrow stem below
    path = tmp_path / "t.png"
    draw_shape(
        path,
        (100, 200),
        [(0, 0), (99, 0), (99, 49), (64, 49), (64, 199), (35, 199), (35, 49), (0, 49)],
    )
    fp = footprint_from_image(path, length=2.0, width=1.0)
    hull = ConvexHull(fp).volume
    # bar: 0.5 m long x 1 m wide, stem: 1.5 m long x 0.3 m wide
    assert geo.polygon_area(fp) == pytest.approx(0.95, rel=0.05)
    assert geo.polygon_area(fp) < 0.8 * hull
    # the wide bar is at the front (+x)
    front = fp[fp[:, 0] > 0.6]
    assert np.abs(front[:, 1]).max() == pytest.approx(0.5, abs=0.02)


def test_image_facing_right(tmp_path):
    path = tmp_path / "side.png"
    draw_shape(path, (200, 80), [(10, 10), (189, 10), (189, 69), (10, 69)])
    fp = footprint_from_image(path, length=0.6, width=0.2, forward="right")
    assert np.ptp(fp[:, 0]) == pytest.approx(0.6, abs=0.01)
    assert np.ptp(fp[:, 1]) == pytest.approx(0.2, abs=0.01)


def test_transparent_image_fails(tmp_path):
    path = tmp_path / "empty.png"
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(path)
    with pytest.raises(ValueError, match="no opaque pixels"):
        footprint_from_image(path, 1.0, 1.0)
