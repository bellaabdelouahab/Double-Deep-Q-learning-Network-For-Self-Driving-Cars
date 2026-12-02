"""The viewer's menu panels. Each one reads and changes the viewer it's given."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.rewards import RewardWeights
from sdc.ui.menu import Tab
from sdc.ui.widgets import DIM, Button, Column, Cycle, Label, Row, Slider, Toggle

if TYPE_CHECKING:
    from sdc.ui.viewer import Viewer

SPEEDS = (1, 4, 0)  # 0 = as fast as it goes
UI_SCALES = (0.75, 1.0, 1.25, 1.5, 2.0)
# slider ranges per weight: (max, display format)
WEIGHT_RANGES = {
    "progress": (2.0, "{:.2f}"),
    "speed": (1.0, "{:.2f}"),
    "time": (0.2, "{:.3f}"),
    "crash": (20.0, "{:.1f}"),
    "drift": (2.0, "{:.2f}"),
}


def track_tab(v: Viewer) -> Tab:
    body = Column(
        Button("Next track  (N)", v.next_track),
        Button("Fit the view  (F)", v.fit),
        Label(f"{len(v.tracks)} evaluation tracks, never seen in training", DIM),
    )
    return Tab("Track", body)


def car_tab(v: Viewer) -> Tab:
    p, car = v.env.params, v.env.car
    info = Label(
        f"{car.profile.id}\n"
        f"{p.length:.2f} x {p.width:.2f} m, {p.mass:.1f} kg\n"
        f"top speed {p.max_speed:.1f} m/s",
    )
    focus = Label("", DIM)

    def update() -> None:
        focus.text = f"watching car {v.focus + 1} of {v.env.n}"

    return Tab("Car", Column(info, Button("Next car  (Tab)", v.next_car), focus), update)


def train_tab(v: Viewer) -> Tab:
    def set_speed(i: int) -> None:
        v.speed = SPEEDS[i]

    def set_scale(i: int) -> None:
        v.set_ui_scale(UI_SCALES[i])

    follow = Toggle("Follow camera  (C)", v.camera.following, v.follow)
    paused = Toggle("Paused  (P)", v.paused, v.set_paused)

    def update() -> None:
        # these can also change from the keyboard
        for toggle, value in ((follow, v.camera.following), (paused, v.paused)):
            if toggle.value != value:
                toggle.value = value
                toggle.refresh()

    body = Column(
        paused,
        Cycle("Speed", ["1x", "4x", "max"], SPEEDS.index(v.speed), set_speed),
        Toggle("Show sensors", v.show_sensors, v.set_sensors),
        follow,
        Cycle(
            "UI scale", [f"{s:.0%}" for s in UI_SCALES], UI_SCALES.index(v.ui_setting), set_scale
        ),
    )
    return Tab("Train", body, update)


def rewards_tab(v: Viewer) -> Tab:
    weights = {name: float(w) for name, w in zip(rewards.TERMS, v.env.weights, strict=True)}
    error = Label("", (240, 140, 110, 255))
    names = Label("\n".join(rewards.TERMS), DIM)
    values = Label("\n".join(" " * 8 for _ in rewards.TERMS), DIM)

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            weights[name] = value
            try:
                v.env.set_rewards(RewardWeights(**weights))
                error.text = ""
            except SettingsError as e:
                error.text = str(e)[:60]

        return set_weight

    sliders = [
        Slider(name, 0.0, hi, weights[name], setter(name), fmt)
        for name, (hi, fmt) in WEIGHT_RANGES.items()
    ]

    def update() -> None:
        w = v.env.weights
        part = v.last_terms * w * rewards.SIGNS / np.abs(w).sum()
        values.text = "\n".join(f"{value:+.4f}" for value in part)

    note = Label("the policy sees these weights", DIM)
    return Tab("Rewards", Column(*sliders, note, error, Row(names, values)), update)


def drive_tab(v: Viewer) -> Tab:
    body = Column(
        Toggle("You drive car 1", v.human, v.set_human),
        Label("arrows steer and drive\nSpace handbrake", DIM),
    )
    return Tab("Drive", body)


def tabs(v: Viewer) -> list[Tab]:
    return [track_tab(v), car_tab(v), train_tab(v), rewards_tab(v), drive_tab(v)]
