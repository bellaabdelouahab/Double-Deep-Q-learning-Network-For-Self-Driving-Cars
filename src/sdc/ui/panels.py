"""The viewer's menu panels. Each one reads and changes the viewer it's given."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.rewards import RewardWeights
from sdc.ui.editor import WIDTH_RANGE
from sdc.ui.menu import Tab
from sdc.ui.widgets import (
    DIM,
    WARN,
    Button,
    Column,
    Cycle,
    Heading,
    Label,
    Row,
    Slider,
    Toggle,
)

if TYPE_CHECKING:
    from sdc.ui.viewer import Viewer

CAR_COUNTS = (1, 2, 4, 8, 16)
TRACK_CHOICES = ["generated tracks", "generated + my tracks", "only my tracks"]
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


def sync(toggle: Toggle, value: bool) -> None:
    """Show a value that can also change from the keyboard."""
    if toggle.value != value:
        toggle.value = value
        toggle.refresh()


def track_tab(v: Viewer) -> Tab:
    evaluation = len(v.tracks)
    shown = Label(" " * 44, DIM)
    status = Label(" " * 44, DIM)
    tool = v.draw_tool

    def stroke_do(action: str) -> Callable[[], None]:
        def run() -> None:
            if tool.stroke is not None:
                getattr(tool.stroke, action)()

        return run

    width = Slider("Width  Shift+wheel", *WIDTH_RANGE, tool.width, tool.set_width, "{:.1f} m", 0.1)

    def update() -> None:
        track = v.scene.track
        kind = "loop" if track.closed else "open"
        where = f"{v.track_index + 1} of {len(v.tracks)}"
        shown.text = f"{track.spec.id}: {kind}, {track.length:.0f} m   ({where})"
        if width.value != tool.width:  # Shift+wheel changes it too
            width.value = tool.width
            width.refresh()
        status.text = tool.status() or v.draw_status or "hold the left button and draw"

    body = Column(
        Heading("Tracks"),
        Row(Button("Next track  N", v.next_track), Button("Fit view  F", v.fit)),
        Button("Generate a random track", v.generate_track),
        shown,
        Label(f"the first {min(evaluation, 4)} are evaluation tracks, never trained on", DIM),
        Heading("Draw"),
        Row(
            Button("Draw new  D", v.start_drawing), Button("Continue this one", v.continue_drawing)
        ),
        Row(
            Button("Undo", stroke_do("undo")),
            Button("Redo", stroke_do("redo")),
            Button("Close loop  L", stroke_do("close")),
            Button("Finish  Enter", v.finish_drawing),
        ),
        width,
        status,
    )
    return Tab("Track", body, update)


def car_tab(v: Viewer) -> Tab:
    p, car = v.env.params, v.env.car
    info = Label(
        f"{car.profile.id}\n"
        f"{p.length:.2f} x {p.width:.2f} m, {p.mass:.1f} kg\n"
        f"top speed {p.max_speed:.1f} m/s",
    )
    focus = Label(" " * 24, DIM)

    def update() -> None:
        focus.text = f"watching car {v.focus + 1} of {v.scene.n}"

    def set_cars(i: int) -> None:
        v.set_cars(CAR_COUNTS[i])

    shown = v.env.n if v.env.n in CAR_COUNTS else CAR_COUNTS[-1]
    body = Column(
        Heading("Profile"),
        info,
        Heading("On the track"),
        Cycle("Cars", [str(n) for n in CAR_COUNTS], CAR_COUNTS.index(shown), set_cars),
        Label("each car starts somewhere else on the track", DIM),
        Heading("Camera"),
        Row(Button("Next car  Tab", v.next_car), focus),
    )
    return Tab("Car", body, update)


def train_tab(v: Viewer) -> Tab:
    def set_speed(i: int) -> None:
        v.set_speed(SPEEDS[i])

    def set_scale(i: int) -> None:
        v.set_ui_scale(UI_SCALES[i])

    start = Button("Start training", v.toggle_training)
    start.active = True
    where = Label("runs locally, in its own process" + " " * 12, DIM)
    follow = Toggle("Follow camera  C", v.camera.following, v.follow)
    paused = Toggle("Paused  P", v.paused, v.set_paused)

    def update() -> None:
        sync(follow, v.camera.following)
        sync(paused, v.paused)
        if v.training is None:
            caption = "Start training"
        elif v.training.stop_asked:
            caption = "Saving...  click to stop now"
        else:
            caption = "Stop training"
        if start.text != caption:
            start.text = caption
            start.refresh()
        where.text = v.train_status or "runs locally, in its own process"

    body = Column(
        Heading("Training"),
        start,
        where,
        Row(paused, Cycle("Speed", ["1x", "4x", "max"], SPEEDS.index(v.speed), set_speed)),
        Cycle("Train on", TRACK_CHOICES, v.train_tracks_mode, v.set_train_tracks),
        Heading("View"),
        Row(Toggle("Sensors", v.show_sensors, v.set_sensors), follow),
        Cycle(
            "UI scale", [f"{s:.0%}" for s in UI_SCALES], UI_SCALES.index(v.ui_setting), set_scale
        ),
    )
    return Tab("Train", body, update)


def rewards_tab(v: Viewer) -> Tab:
    weights = {name: float(w) for name, w in zip(rewards.TERMS, v.env.weights, strict=True)}
    note_text = "the policy sees these weights, so it drives differently"
    note = Label(note_text, DIM)
    names = Label("\n".join(rewards.TERMS), DIM)
    values = Label("\n".join(" " * 8 for _ in rewards.TERMS), DIM)
    step = Heading("Last step, focused car")

    def setter(name: str) -> Callable[[float], None]:
        def set_weight(value: float) -> None:
            weights[name] = value
            try:
                v.env.set_rewards(RewardWeights(**weights))
                note.text, note.color = note_text, DIM
            except SettingsError as e:
                note.text, note.color = str(e)[:70], WARN  # shown in place of the note

        return set_weight

    sliders = [
        Slider(name, 0.0, hi, weights[name], setter(name), fmt)
        for name, (hi, fmt) in WEIGHT_RANGES.items()
    ]

    def update() -> None:
        w = v.env.weights
        part = v.last_terms * w * rewards.SIGNS / np.abs(w).sum()
        values.text = "\n".join(f"{value:+.4f}" for value in part)

    body = Column(Heading("Weights"), *sliders, note, step, Row(names, values))
    return Tab("Rewards", body, update)


def drive_tab(v: Viewer) -> Tab:
    status = Label(" " * 40, DIM)
    driving = Toggle("You drive car 1", v.human, v.set_human)
    recording = Toggle("Record as demonstration", False, v.set_recording)
    chase = Toggle("Chase camera  V", v.camera.chasing, v.chase)
    st = v.steering

    def set_sensitivity(value: float) -> None:
        st.sensitivity = value

    def set_steer_speed(value: float) -> None:
        st.speed = value

    def update() -> None:
        sync(driving, v.human)
        sync(chase, v.camera.chasing)
        sync(recording, v.recorder is not None)
        steps = len(v.recorder) if v.recorder is not None else 0
        status.text = f"recording: {steps} steps" if v.recorder is not None else v.demo_status

    body = Column(
        Row(driving, chase),
        Heading("Steering"),
        Slider("Sensitivity", 0.2, 1.0, st.sensitivity, set_sensitivity, "{:.0%}", 0.05),
        Slider("Turn speed", 0.5, 6.0, st.speed, set_steer_speed, "{:.1f}/s", 0.5),
        Heading("Demonstration"),
        recording,
        status,
        Heading("Keys"),
        Label("arrows  steer and drive\nSpace  handbrake", DIM),
    )
    return Tab("Drive", body, update)


def tabs(v: Viewer) -> list[Tab]:
    return [track_tab(v), car_tab(v), train_tab(v), rewards_tab(v), drive_tab(v)]
