import numpy as np
import pytest

from sdc.ui.camera import MAX_ZOOM, MIN_ZOOM, Camera


def fitted():
    cam = Camera(800, 600)
    cam.fit(np.array([-10.0, -5.0]), np.array([10.0, 5.0]), margin=0.0)
    return cam


def test_fit_shows_the_whole_box():
    cam = fitted()
    assert cam.scale == pytest.approx(40.0)  # 20 m across 800 px
    assert cam.to_screen([-10.0, 0.0]) == pytest.approx([0, 300])
    assert cam.to_screen([10.0, 0.0]) == pytest.approx([800, 300])
    assert cam.zoom == pytest.approx(1.0)


def test_round_trip():
    cam = fitted()
    cam.zoom_at(2.7, 123, 456)
    cam.pan(-40, 15)
    p = np.array([[3.2, -1.1], [0, 0]])
    assert cam.to_world(cam.to_screen(p)) == pytest.approx(p)


def test_zoom_keeps_the_point_under_the_cursor():
    cam = fitted()
    under = cam.to_world([600, 100])
    cam.zoom_at(3.0, 600, 100)
    assert cam.to_world([600, 100]) == pytest.approx(under)
    assert cam.zoom == pytest.approx(3.0)


def test_zoom_is_limited():
    cam = fitted()
    for _ in range(50):
        cam.zoom_at(2.0, 400, 300)
    assert cam.zoom == pytest.approx(MAX_ZOOM)
    for _ in range(100):
        cam.zoom_at(0.5, 400, 300)
    assert cam.zoom == pytest.approx(MIN_ZOOM)


def test_drag_moves_the_world_with_the_mouse():
    cam = fitted()
    grabbed = cam.to_world([400, 300])
    cam.pan(100, -50)
    assert cam.to_screen(grabbed) == pytest.approx([500, 250])


def test_resize_keeps_the_middle_and_the_scale():
    cam = fitted()
    cam.resize(1600, 1200)
    assert cam.to_screen([0.0, 0.0]) == pytest.approx([800, 600])
    assert cam.scale == pytest.approx(40.0)


def test_follow_glides_to_the_target_and_panning_stops_it():
    cam = fitted()
    cam.following = True
    for _ in range(30):
        cam.follow(np.array([5.0, 2.0]), dt=1 / 60)
    assert cam.center == pytest.approx([5.0, 2.0], abs=0.05)
    cam.pan(10, 0)
    assert not cam.following
    before = cam.center.copy()
    cam.follow(np.array([0.0, 0.0]), dt=1 / 60)
    assert cam.center == pytest.approx(before)


def test_zoom_while_following_keeps_the_car_centred():
    cam = fitted()
    cam.following = True
    cam.center = np.array([5.0, 2.0])
    cam.zoom_at(4.0, 10, 10)
    assert cam.center == pytest.approx([5.0, 2.0])
