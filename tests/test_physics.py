import math

import numpy as np
import pytest

from sdc.sim.car import Car, CarProfile
from sdc.sim.collision import crashed, outline_samples, outline_world
from sdc.sim.physics import CarState, Controls, rear_slip_angle, step_grip
from sdc.sim.track import Track, TrackSpec

DT = 0.005
P = CarProfile(id="test").params()


def drive(seconds, steer=0.0, throttle=0.0, handbrake=0.0, state=None, n=1):
    state = state or CarState.zeros(n)
    controls = Controls(np.full(n, steer), np.full(n, throttle), np.full(n, handbrake))
    trace = []
    for _ in range(round(seconds / DT)):
        step_grip(state, controls, P, DT)
        trace.append(state.copy())
    return state, trace


def moving(speed, n=1):
    state = CarState.zeros(n)
    state.vx[:] = speed
    return state


def test_accelerates_forward_and_stays_under_top_speed():
    state, trace = drive(10, throttle=1.0)
    speeds = np.array([s.vx[0] for s in trace])
    assert (np.diff(speeds) >= -1e-12).all()
    assert speeds[round(1 / DT)] > 3.0
    assert speeds.max() <= P.max_speed
    assert state.x[0] > 30 and state.y[0] == pytest.approx(0)


def test_coasting_slows_down_but_never_reverses():
    _, trace = drive(20, state=moving(4.0))
    speeds = np.array([s.vx[0] for s in trace])
    assert speeds.min() >= 0
    assert speeds[-1] < 0.1


def test_brake_stops_then_holding_it_reverses():
    _, trace = drive(5, throttle=-1.0, state=moving(5.0))
    speeds = np.array([s.vx[0] for s in trace])
    stop = int(np.argmax(speeds <= 0))
    assert stop * DT == pytest.approx(5.0 / (P.max_brake + 0.4 * 2.5), rel=0.15)
    assert speeds[-1] < 0
    assert speeds.min() >= -P.max_reverse_speed


def test_handbrake_slows_the_car():
    free, _ = drive(1, state=moving(5.0))
    braked, _ = drive(1, handbrake=1.0, state=moving(5.0))
    assert braked.vx[0] < free.vx[0] - 1.0
    assert braked.vx[0] >= 0


def test_steering_is_rate_limited():
    state, _ = drive(DT, steer=1.0)
    assert state.steer[0] == pytest.approx(P.max_steer_rate * DT)
    state, _ = drive(1, steer=1.0)
    assert state.steer[0] == pytest.approx(P.max_steer)


def test_full_lock_turn_radius_matches_the_bicycle_model():
    _, trace = drive(20, steer=1.0, throttle=0.3)
    pts = np.array([[s.x[0], s.y[0]] for s in trace[round(5 / DT) :]])
    # least-squares circle fit: x² + y² = 2ax + 2by + c
    a, b, c = np.linalg.lstsq(
        np.column_stack([2 * pts, np.ones(len(pts))]), (pts**2).sum(axis=1), rcond=None
    )[0]
    radius = math.sqrt(c + a * a + b * b)
    beta = math.atan(P.lr / P.wheelbase * math.tan(P.max_steer))
    assert radius == pytest.approx(P.lr / math.sin(beta), rel=0.01)
    assert b > 0  # positive steer turns left


def test_rear_tyres_never_slide_in_grip_mode():
    _, trace = drive(5, steer=1.0, throttle=1.0)
    for s in trace[:: round(0.5 / DT)]:
        assert rear_slip_angle(s, P)[0] == pytest.approx(0.0, abs=1e-9)


def test_yaw_stays_wrapped():
    state, _ = drive(30, steer=1.0, throttle=0.5)
    assert -math.pi <= state.yaw[0] < math.pi


def test_batched_cars_match_single_runs():
    n = 4
    steer = np.array([0.0, 1.0, -0.5, 0.2])
    throttle = np.array([1.0, 0.5, -1.0, 0.0])
    state = moving(2.0, n)
    controls = Controls(steer, throttle, np.zeros(n))
    for _ in range(400):
        step_grip(state, controls, P, DT)
    for i in range(n):
        single, _ = drive(400 * DT, steer=steer[i], throttle=throttle[i], state=moving(2.0))
        assert (state.x[i], state.y[i], state.yaw[i]) == pytest.approx(
            (single.x[0], single.y[0], single.yaw[0])
        )


def test_reset_puts_cars_back_at_rest():
    state, _ = drive(1, throttle=1.0, n=3)
    mask = np.array([True, False, True])
    state.reset(mask, np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([0.5, -0.5]))
    assert state.x[[0, 2]] == pytest.approx([1.0, 2.0])
    assert state.vx[0] == 0 and state.vx[1] > 0


# --- collision ---


@pytest.fixture(scope="module")
def ring():
    a = np.linspace(0, 2 * math.pi, 252, endpoint=False)
    pts = [(10 * math.cos(t), 10 * math.sin(t)) for t in a]
    return Track(TrackSpec(id="ring", centerline=pts, width=[2.0] * len(pts)))


@pytest.fixture(scope="module")
def samples():
    return outline_samples(Car.builtin().footprint, spacing=0.025)


def test_outline_samples_are_dense(samples):
    gaps = np.linalg.norm(np.diff(np.vstack([samples, samples[:1]]), axis=0), axis=1)
    assert gaps.max() <= 0.025 + 1e-9


def test_outline_world_rotates_with_the_car():
    state = CarState.zeros(1)
    state.x[:], state.y[:], state.yaw[:] = 1.0, 2.0, math.pi / 2
    world = outline_world(np.array([[0.25, 0.0], [0.0, 0.1]]), state)
    assert world[0] == pytest.approx(np.array([[1.0, 2.25], [0.9, 2.0]]))


def place(xs, yaw=math.pi / 2):
    state = CarState.zeros(len(xs))
    state.x[:] = xs
    state.yaw[:] = yaw
    return state


def test_crash_detection_against_the_outer_wall(ring, samples):
    # the car sits across the track (it faces +y at x≈10), half its width is 0.15 m
    state = place([10.0, 10.7, 10.95, 9.05, 9.3])
    assert crashed(ring, samples, state).tolist() == [False, False, True, True, False]


def test_crash_uses_the_real_outline(ring, samples):
    # facing the wall: the nose (0.275 m ahead) hits first, not the 0.15 m half width
    state = place([10.8, 10.65], yaw=0.0)
    assert crashed(ring, samples, state).tolist() == [True, False]
