import dataclasses
import math

import numpy as np
import pytest

from sdc.sim.car import Car, CarProfile
from sdc.sim.collision import crashed, outline_samples, outline_world
from sdc.sim.physics import (
    CarState,
    Controls,
    drift_params,
    rear_slip_angle,
    step_drift,
    step_grip,
)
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
    assert speeds.min() >= 0 and (np.diff(speeds) <= 1e-12).all()
    assert speeds[-1] < 0.3


def test_brake_stops_then_holding_it_reverses():
    _, trace = drive(5, throttle=-1.0, state=moving(5.0))
    speeds = np.array([s.vx[0] for s in trace])
    stop = int(np.argmax(speeds <= 0))
    assert stop * DT == pytest.approx(5.0 / (P.max_brake + 0.5), rel=0.15)  # brakes + drag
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
    # the car sits across the track (it faces +y at x≈10), half its width is 0.25 m
    state = place([10.0, 10.6, 10.8, 9.2, 9.4])
    assert crashed(ring, samples, state).tolist() == [False, False, True, True, False]


def test_crash_uses_the_real_outline(ring, samples):
    # facing the wall: the nose (0.45 m ahead) hits first, not the 0.25 m half width
    state = place([10.6, 10.45], yaw=0.0)
    assert crashed(ring, samples, state).tolist() == [True, False]


# --- drift model ---

PD = drift_params(P, blend_speed=1.5)


def drift(seconds, steer=0.0, throttle=0.0, handbrake=0.0, state=None, dt=DT):
    state = state or CarState.zeros(1)
    controls = Controls(np.full(1, steer), np.full(1, throttle), np.full(1, handbrake))
    for _ in range(round(seconds / dt)):
        step_drift(state, controls, PD, dt)
    return state


def test_drift_model_drives_straight_like_the_grip_model():
    grip, _ = drive(2.0, throttle=1.0)
    slide = drift(2.0, throttle=1.0)
    assert slide.vx[0] == pytest.approx(grip.vx[0], rel=0.02)
    assert slide.x[0] == pytest.approx(grip.x[0], rel=0.02)
    assert abs(slide.vy[0]) < 1e-9 and abs(slide.yaw[0]) < 1e-9


def test_drift_model_is_the_grip_model_at_low_speed():
    grip, _ = drive(0.3, steer=1.0, throttle=0.3)
    slow = drift(0.3, steer=1.0, throttle=0.3)
    assert grip.vx[0] < 0.6 * 1.5  # stayed below the blend
    for name in ("x", "y", "yaw", "vx", "vy", "yaw_rate"):
        assert getattr(slow, name)[0] == pytest.approx(getattr(grip, name)[0], abs=1e-9)


def test_tyres_slide_in_a_fast_turn_and_the_car_understeers():
    grip, _ = drive(1.0, steer=1.0, throttle=0.3, state=moving(4.0))
    slide = drift(1.0, steer=1.0, throttle=0.3, state=moving(4.0))
    assert math.degrees(abs(rear_slip_angle(slide, P)[0])) > 2
    assert abs(slide.yaw_rate[0]) < abs(grip.yaw_rate[0])  # the front tyres saturate


def test_handbrake_swings_the_rear_out():
    plain = drift(0.3, steer=1.0, state=moving(5.0))
    locked = drift(0.3, steer=1.0, handbrake=1.0, state=moving(5.0))
    slip_plain = math.degrees(abs(rear_slip_angle(plain, P)[0]))
    slip_locked = math.degrees(abs(rear_slip_angle(locked, P)[0]))
    assert slip_locked > 15 and slip_locked > 2 * slip_plain


def test_drift_model_never_blows_up():
    for speed in (1.0, 2.0, 4.0, 6.0, 8.0):
        for steer in (-1.0, -0.5, 0.5, 1.0):
            for handbrake in (0.0, 1.0):
                state = drift(5.0, steer, 1.0, handbrake, state=moving(speed))
                values = [state.vx[0], state.vy[0], state.yaw_rate[0]]
                assert np.all(np.isfinite(values))
                assert math.hypot(state.vx[0], state.vy[0]) <= P.max_speed + 0.5
                assert abs(state.yaw_rate[0]) < 20


def test_drift_model_converges_with_smaller_steps():
    # a slide, then recovery: the 200 Hz answer is close to one with steps 4x smaller
    def manoeuvre(dt):
        state = drift(1.0, throttle=1.0, dt=dt)
        state = drift(0.4, steer=1.0, handbrake=1.0, state=state, dt=dt)
        return drift(0.6, steer=-0.3, throttle=0.5, state=state, dt=dt)

    coarse, fine = manoeuvre(DT), manoeuvre(DT / 4)
    assert math.hypot(coarse.x[0] - fine.x[0], coarse.y[0] - fine.y[0]) < 0.1
    assert abs(coarse.yaw[0] - fine.yaw[0]) < 0.1


# --- realism: load transfer, proportional handbrake, drag, motor lag, tyre relaxation ---


def corner(p, steer, throttle, handbrake, steps, v0=6.0, settle=None):
    """Drive the drift model from v0; `settle` first holds that throttle for a second."""
    st = CarState.zeros(1)
    st.vx[:] = v0
    packed = drift_params(p, 1.5)
    hold = Controls(np.array([steer]), np.array([settle or 0.0]), np.zeros(1))
    for _ in range(200 if settle is not None else 0):
        step_drift(st, hold, packed, 0.005)
    go = Controls(np.array([steer]), np.array([throttle]), np.array([handbrake]))
    rows = []
    for _ in range(steps):
        step_drift(st, go, packed, 0.005)
        rows.append((st.vx[0], st.yaw_rate[0], math.degrees(rear_slip_angle(st, p)[0])))
    return np.array(rows)


def test_handbrake_is_proportional():
    p = Car.builtin().params()
    speed = [corner(p, 0.0, 0.0, pull, 20)[-1, 0] for pull in (0.0, 0.3, 1.0)]
    assert speed[0] > speed[1] > speed[2]  # a light pull brakes, a hard one more
    slip = [np.abs(corner(p, 0.5, 0.0, pull, 100)[:, 2]).max() for pull in (0.0, 0.3, 1.0)]
    assert slip[0] < slip[1] < slip[2] and slip[2] > 30  # and in a turn the rear lets go


def test_braking_shifts_weight_forward():
    """Braking into a corner turns the car in more with a high centre of gravity."""
    p = Car.builtin().params()
    rows = {}
    for h in (0.01, 0.15):
        rows[h] = corner(dataclasses.replace(p, cg_height=h), 0.5, -1.0, 0.0, 30, settle=0.4)
    assert rows[0.15][:, 2].max() > rows[0.01][:, 2].max() + 2  # degrees of rear slip
    assert rows[0.15][-1, 1] > 1.08 * rows[0.01][-1, 1]  # yaw rate


def test_air_drag_slows_a_fast_car():
    p = Car.builtin().params()
    still = corner(dataclasses.replace(p, drag=0.0), 0.0, 0.0, 0.0, 400, v0=8.0)[-1, 0]
    assert corner(p, 0.0, 0.0, 0.0, 400, v0=8.0)[-1, 0] < still - 0.3


def test_motor_follows_the_throttle_with_a_lag():
    for lag, low, high in ((0.06, 0.4, 0.8), (0.0, 1.0, 1.0)):
        p = dataclasses.replace(Car.builtin().params(), motor_lag=lag)
        st = CarState.zeros(1)
        for _ in range(10):  # 50 ms
            step_grip(st, Controls(np.zeros(1), np.ones(1), np.zeros(1)), p, 0.005)
        assert low <= st.drive[0] <= high


def test_tyres_build_slip_over_distance():
    p = Car.builtin().params()
    slip = {}
    for relax in (0.0, 0.05):
        st = CarState.zeros(1)
        st.vx[:] = 5.0
        st.steer[:] = p.max_steer
        step_drift(
            st,
            Controls(np.ones(1), np.zeros(1), np.zeros(1)),
            drift_params(dataclasses.replace(p, relaxation=relax), 1.5),
            0.005,
        )
        slip[relax] = st.slip_f[0]
    assert slip[0.05] < 0.6 * slip[0.0]  # 2.5 cm rolled of a 5 cm relaxation length


def test_low_grip_patches():
    from sdc.sim.surface import SurfaceSettings, grip_at, patches
    from sdc.sim.track_gen import TrackPool

    track = TrackPool(1, seed=3).tracks[0]
    s = SurfaceSettings(patches_per_10m=2.0)
    found = patches(track, s)
    assert len(found) == round(2.0 * track.length / 10)
    assert (patches(track, s) == found).all()  # the same track, the same patches
    x, y, r, g = found[0]
    at = grip_at(found[:1], np.array([x, x + r / 2, x + 2 * r]), np.array([y, y, y]))
    assert at == pytest.approx([g, 1 - (1 - g) / 2, 1.0])
    assert len(patches(track, SurfaceSettings())) == 0


def test_shifting_load_sideways_costs_grip():
    """A tall car corners with less grip: its outer tyres can't make up what the inner lose."""
    p = Car.builtin().params()
    lateral = {}
    for h in (0.1, 0.3):
        rows = corner(dataclasses.replace(p, cg_height=h), 1.0, 1.0, 0.0, 400, settle=1.0)
        lateral[h] = (rows[-100:, 0] * rows[-100:, 1]).mean()  # m/s², speed x yaw rate
    assert lateral[0.3] < 0.92 * lateral[0.1]


def test_full_throttle_reaches_the_rated_top_speed():
    p = Car.builtin().params()
    speed = corner(p, 0.0, 1.0, 0.0, 1600, v0=0.0)[:, 0]
    assert speed[-1] == pytest.approx(p.max_speed, abs=0.1)


def test_rear_drive_oversteers_and_front_drive_understeers_on_power():
    p = dataclasses.replace(Car.builtin().params(), mu=0.6)
    rear = corner(dataclasses.replace(p, drive_front=0.0), 0.6, 1.0, 0.0, 200, v0=3.0)
    front = corner(dataclasses.replace(p, drive_front=1.0), 0.6, 1.0, 0.0, 200, v0=3.0)
    assert rear[:, 2].max() > 30 > front[:, 2].max()  # the driven rear axle lets go
    assert front[-1, 1] < 0.6 * rear[-1, 1]  # the driven front axle pushes wide


def test_the_rear_encoder_sees_wheelspin_on_low_grip():
    p = Car.builtin().params()
    for mu, spins in ((1.0, False), (0.5, True)):
        st = CarState.zeros(1)
        st.vx[:] = 3.0
        packed = drift_params(dataclasses.replace(p, mu=mu), 1.5)
        for _ in range(60):
            step_drift(st, Controls(np.zeros(1), np.ones(1), np.zeros(1)), packed, 0.005)
        assert (st.wheel[0] > 1.2 * st.vx[0]) == spins


def test_rear_brake_bias_swings_the_car_round():
    p = Car.builtin().params()
    yaw = {}
    for bias in (0.8, 0.2):
        rows = corner(dataclasses.replace(p, brake_front=bias), 0.3, -1.0, 0.0, 40, settle=0.4)
        yaw[bias] = rows[-1, 1]
    assert yaw[0.2] > 3 * yaw[0.8]  # front-biased brakes push wide, rear-biased ones rotate


def test_the_drift_car_holds_a_slide_where_the_grip_car_grips():
    slip = {}
    for name in ("red", "drifter"):
        rows = corner(Car.builtin(name).params(), 0.3, 0.6, 0.0, 300, v0=5.0)
        slip[name] = rows[-1, 2]
    assert slip["red"] < 6 < 10 < slip["drifter"] < 25  # a steady drift angle, not a spin
