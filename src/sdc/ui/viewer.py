"""Viewer: watch a policy drive, drive yourself, or watch a training run learn.

Mouse: wheel zooms at the cursor, drag pans. Keys: F fit the track, C follow the focused car,
V chase view, Tab next car, N next track, D draw a track, P pause, 1-5 menu panels,
Esc close the panel or quit. In drive mode you drive car 1 with the arrows and Space
(handbrake); a policy, if given, drives the others. Train > Start training runs a trainer in its
own process and shows its cars instead. Drawn tracks are saved to the tracks folder and join the
ones you can cycle through.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyglet
from PIL import Image
from pyglet import shapes
from pyglet.math import Mat4, Vec3

from sdc.paths import ensure_dir, runs_dir, tracks_dir
from sdc.settings import SettingsError
from sdc.sim import rewards
from sdc.sim.car import Car
from sdc.sim.env import BatchedEnv, End, EnvSettings
from sdc.sim.rewards import RewardWeights
from sdc.sim.track import Track, TrackSpec
from sdc.sim.track_gen import TrackPool
from sdc.training.demos import DemoRecorder
from sdc.training.library import RunInfo
from sdc.ui.camera import Camera
from sdc.ui.draw_tool import DrawTool
from sdc.ui.drive import Keys, Steering
from sdc.ui.editor import Stroke
from sdc.ui.input import InputRouter
from sdc.ui.menu import BottomMenu
from sdc.ui.panels import tabs
from sdc.ui.playback import Playback
from sdc.ui.scene import Scene
from sdc.ui.training import LocalTraining
from sdc.ui.widgets import PAD, Box, Label

if TYPE_CHECKING:  # TensorFlow takes seconds to load; driving and drawing don't need it
    from sdc.agents.base import Agent
    from sdc.training.trainer import TrainSettings

BACKGROUND = (32, 34, 38, 255)
ROAD = (70, 72, 78)
PATCH = (150, 132, 100)  # dust
WALL = (230, 230, 230, 255)
BEAM = (80, 220, 255)
WALL_PX = 2.0  # wall thickness on screen, whatever the zoom
FOLLOW_ZOOM = 4.0  # zoom used when following starts from further out
CHASE_VIEW = 15.0  # metres of track the window's height shows when the chase view starts
NO_LIMIT = 1e6  # seconds: someone driving by hand isn't reset for standing still
MAX_STEP_TIME = 0.012  # seconds of stepping per tick at "max" speed, so the window stays smooth
STOP_WAIT = 60.0  # seconds a stopping run gets to save before it's killed


def car_texture(car: Car) -> tuple[pyglet.image.AbstractImage, tuple[float, float, float, float]]:
    """The car image, plus the opaque area's box (x, y, w, h) in image pixels, y up."""
    img = Image.open(car.image_path).convert("RGBA")
    if car.profile.image_forward == "right":
        img = img.rotate(90, expand=True)
    alpha = np.asarray(img)[:, :, 3] > car.profile.footprint_alpha * 255
    rows, cols = np.nonzero(alpha)
    h = img.height
    r0, r1, c0, c1 = int(np.min(rows)), int(np.max(rows)), int(np.min(cols)), int(np.max(cols))
    box = (c0, h - 1 - r1, c1 - c0 + 1, r1 - r0 + 1)
    raw = pyglet.image.ImageData(img.width, img.height, "RGBA", img.tobytes(), -img.width * 4)
    return raw, tuple(float(v) for v in box)  # type: ignore[return-value]


class Viewer(pyglet.window.Window):
    def __init__(
        self,
        env: BatchedEnv,
        agent: Agent | None,
        tracks: list[Track],
        human: bool = False,
        train_settings: TrainSettings | None = None,
    ) -> None:
        super().__init__(1280, 860, "sdc drive" if human else "sdc viewer", resizable=True)
        self.env, self.agent, self.tracks, self.human = env, agent, tracks, human
        self.train_settings = train_settings
        self.keys = pyglet.window.key.KeyStateHandler()
        self.steering = Steering()
        self.push_handlers(self.keys)
        self.last_end = ""
        self.track_index = 0
        self.focus = 0
        self.paused = False
        self.speed = 1  # local: steps per tick; training: times real time. 0 = flat out
        self.show_sensors = True
        self.ui_setting = 1.0
        self.last_terms = np.zeros(5)
        self.training: LocalTraining | None = None
        self.playback: Playback | None = None
        self.library_status = ""
        self.recorder: DemoRecorder | None = None
        self.train_status = ""  # how the last training run ended
        self.hand_cursor = False
        self.demo_status = ""
        self.draw_status = ""  # how the last drawing ended
        self.train_tracks_mode = 0  # see set_train_tracks
        self.stats: dict[str, Any] = {}
        self.obs = env.reset(track=tracks[0])
        self.scene = Scene.from_env(env, np.zeros(env.n))
        self.texture, self.box = car_texture(env.car)
        bx, by, bw, bh = self.box
        self.texture.anchor_x, self.texture.anchor_y = int(bx + bw / 2), int(by + bh / 2)
        self.static = pyglet.graphics.Batch()
        self.dynamic = pyglet.graphics.Batch()
        self.beams: list[shapes.Line] = []
        self.hits: list[shapes.Circle] = []
        self.cars: list[pyglet.sprite.Sprite] = []
        pyglet.gl.glClearColor(*(c / 255 for c in BACKGROUND))
        self.label = pyglet.text.Label("", x=12, y=12, color=(220, 220, 220, 255), dpi=96)
        self.camera = Camera(self.width, self.height)
        self._build_track()
        self.fit()
        self.draw_tool = DrawTool(self)
        self.menu = BottomMenu(tabs(self))
        self.hud_label = Label("\n".join(" " * 30 for _ in range(6)))
        self.hud = Box(self.hud_label)
        self.ui_batch = pyglet.graphics.Batch()
        self.router = InputRouter(self.menu, self.draw_tool, CameraControls(self), Shortcuts(self))
        self._layout_ui(rebuild=True)
        pyglet.clock.schedule_interval(self.tick, env.agent_dt)
        pyglet.clock.schedule_interval(self.animate, 1 / 60)

    # --- actions (keys and menu) ---

    def next_track(self) -> None:
        if self.playback is not None:
            self.playback.next_track()
            self.scene = self.playback.scene()
            self._build_track()
            self.fit()
            return
        self.show_track((self.track_index + 1) % len(self.tracks))

    def show_track(self, index: int) -> None:
        if self.training is not None or self.playback is not None or self.draw_tool.active:
            return  # the trainer picks its tracks
        self.track_index = index
        self.obs = self.env.reset(track=self.tracks[index])
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self._build_track()
        self.fit()

    def generate_track(self) -> None:
        seed = int(time.time() * 1000) % 1_000_000
        self.tracks.append(TrackPool(1, seed=seed).tracks[0])
        self.show_track(len(self.tracks) - 1)

    # --- library ---

    def watch_recording(self, run: RunInfo, transitions: int) -> None:
        """Replay what `run` drove in its evaluation at `transitions`."""
        if self.training is not None:
            self.library_status = "stop training to watch a replay"
            return
        try:
            self.playback = Playback(run, transitions)
        except (OSError, ValueError, KeyError) as e:
            self.library_status = f"can't read that replay: {e}"[:70]
            return
        self.human = False
        self.set_recording(False)
        self.library_status = ""
        self.focus = 0
        self.scene = self.playback.scene()
        self._build_track()
        self.fit()

    def stop_playback(self) -> None:
        if self.playback is None:
            return
        self.playback = None
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self.focus = min(self.focus, self.scene.n - 1)
        self._build_track()
        self.fit()

    # --- drawing ---

    def start_drawing(self, stroke: Stroke | None = None) -> None:
        if self.training is not None:
            self.draw_status = "stop training to draw"
            return
        self.stop_playback()
        self.menu.close()
        self.camera.following = False
        self.draw_tool.start(stroke)
        self.draw_status = ""

    def continue_drawing(self) -> None:
        """Carry on from the end of the track on show, if it's open."""
        try:
            stroke = Stroke.continue_from(self.scene.track.spec)
        except ValueError as e:
            self.draw_status = str(e)
            return
        self.start_drawing(stroke)

    def cancel_drawing(self) -> None:
        self.draw_tool.stop()
        self.draw_status = "drawing dropped"

    def finish_drawing(self) -> None:
        """Save the drawing as a track and put the cars on it."""
        stroke = self.draw_tool.stroke
        if stroke is None:
            return
        name = time.strftime("drawn-%Y%m%d-%H%M%S")
        try:
            spec = stroke.to_spec(name)
            track = Track(spec)
        except (ValueError, SettingsError) as e:
            self.draw_status = f"can't use it yet: {e}"[:70]
            return
        spec.save(ensure_dir(tracks_dir()) / f"{name}.track.json")
        self.draw_tool.stop()
        self.tracks.append(track)
        self.show_track(len(self.tracks) - 1)
        kind = "loop" if spec.closed else "open track"
        self.draw_status = f"saved {kind} {name}, {track.length:.0f} m"

    def set_drift(self, on: bool) -> None:
        """Drift physics for the cars here: tyres slide and the handbrake locks the rear."""
        env = self.env
        env.settings = env.settings.replace(drift=on)
        env.car_drift[:] = on

    def set_cars(self, n: int) -> None:
        """How many cars share the track here. Training uses its own number."""
        if self.training is not None or n == self.env.n:
            return
        old = self.env
        self.env = BatchedEnv(old.car, old.track, old.settings.replace(cars=n))
        self.env.set_rewards(
            RewardWeights(**dict(zip(rewards.TERMS, map(float, old.weights), strict=True)))
        )
        self.obs = self.env.reset(track=self.tracks[self.track_index])
        self.scene = Scene.from_env(self.env, np.zeros(n))
        self.focus = min(self.focus, n - 1)

    def next_car(self) -> None:
        self.focus = (self.focus + 1) % self.scene.n

    def set_paused(self, on: bool) -> None:
        self.paused = on
        if self.training is not None:
            self.training.pause(on)

    def set_speed(self, speed: int) -> None:
        self.speed = speed
        if self.training is not None:
            self.training.set_speed(speed)

    def set_sensors(self, on: bool) -> None:
        self.show_sensors = on
        for shape in (*self.beams, *self.hits):
            shape.visible = on

    def set_human(self, on: bool) -> None:
        if on and self.training is not None:
            # the window shows the trainer's cars then and doesn't step its own, so the keys
            # would have nothing to drive
            self.demo_status = "stop training to drive"
            return
        self.human = on
        if on:
            self.stop_playback()
            self.focus = 0
            self.chase(True)
            # no reset for standing still or taking your time (the env reads these every step)
            env = self.env
            env.settings = env.settings.replace(stall_seconds=NO_LIMIT, episode_seconds=NO_LIMIT)

    def set_recording(self, on: bool) -> None:
        """Record your drive; turning it off saves it to the demos folder."""
        if on:
            self.set_human(True)
            self.recorder = DemoRecorder()
            self.demo_status = "recording"
        elif self.recorder is not None:
            if len(self.recorder):
                path = self.recorder.save()
                self.demo_status = f"saved {len(self.recorder)} steps as {path.stem}"
            else:
                self.demo_status = "nothing recorded"
            self.recorder = None

    def set_train_tracks(self, mode: int) -> None:
        """0: generated tracks, 1: those plus your saved ones, 2: only your saved ones."""
        self.train_tracks_mode = mode

    def toggle_training(self) -> None:
        if self.training is None:
            overrides: dict[str, Any] = {}
            if self.train_tracks_mode:
                names = [p.name.removesuffix(".track.json") for p in saved_track_files()]
                if not names:
                    self.train_status = "no saved tracks yet: draw one in the Track panel"
                    return
                overrides["track_files"] = tuple(names)
                if self.train_tracks_mode == 2:
                    overrides["train_tracks"] = 0
            self.set_recording(False)
            self.stop_playback()
            self.human = False
            folder = runs_dir() / time.strftime("ui-%Y%m%d-%H%M%S")
            self.training = LocalTraining(folder, self.train_settings, self.speed, overrides)
            self.training.pause(self.paused)
            self.stats = {"run": folder.name, "status": "starting"}
            self.train_status = ""
            self.hud.build(self.ui_batch, None)
        elif not self.training.stop_asked:
            self.training.stop()
            self.stats["status"] = "saving"
        else:  # pressed again while saving: don't wait
            self.training.kill()
            self.train_status = f"{self.stats['run']}: stopped without saving the last minutes"

    def _end_training(self) -> None:
        self.training = None
        self.hud.delete()
        self.scene = Scene.from_env(self.env, np.zeros(self.env.n))
        self.focus = min(self.focus, self.scene.n - 1)
        self._build_track()

    # --- UI scale ---

    @property
    def ui_scale(self) -> float:
        """Logical points to window pixels. Where pyglet already scales the window (macOS),
        window and framebuffer sizes differ and we only add the user's setting."""
        fb_width = self.get_framebuffer_size()[0] or self.width
        return self.scale * self.width / fb_width * self.ui_setting

    def set_ui_scale(self, setting: float) -> None:
        self.ui_setting = setting
        self._layout_ui(rebuild=True)

    def _layout_ui(self, rebuild: bool = False) -> None:
        ui = self.ui_scale
        self.menu.layout(self.width, self.height, ui)
        w, h = self.hud.measure(ui)
        self.hud.place(self.width - w - PAD * ui, self.height - h - PAD * ui, w, h, ui)
        if rebuild:
            self.menu.bar.delete()
            self.menu.hint.delete()
            if self.menu.panel is not None:
                self.menu.panel.delete()
            self.menu.build(self.ui_batch, None)
            if self.training is not None:
                self.hud.build(self.ui_batch, None)
        self.label.font_size = 10 * ui
        # top left: the bottom belongs to the menu and its panels
        self.label.position = (12 * ui, self.height - 16 * ui, 0)

    # --- camera ---

    def fit(self) -> None:
        track = self.scene.track
        walls = np.vstack([track.left_wall, track.right_wall])
        self.camera.fit(walls.min(axis=0), walls.max(axis=0))

    def chase(self, on: bool) -> None:
        """The view behind the focused car, turning with it, as if driving."""
        cam = self.camera
        cam.chasing, cam.following = on, False
        if on:
            cam.scale = max(cam.scale, self.height / CHASE_VIEW)
        else:
            cam.angle = 0.0

    def follow(self, on: bool) -> None:
        if on and self.camera.chasing:
            self.chase(False)
        self.camera.following = on
        if on and self.camera.zoom < FOLLOW_ZOOM:
            self.camera.zoom_at(FOLLOW_ZOOM / self.camera.zoom, self.width / 2, self.height / 2)

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        return self.camera.to_screen(points)

    def animate(self, dt: float) -> None:
        sc, i = self.scene, min(self.focus, self.scene.n - 1)
        self.camera.follow(np.array([sc.x[i], sc.y[i]]), dt)
        self.camera.chase(np.array([sc.x[i], sc.y[i]]), float(sc.yaw[i]), dt)

    def _build_track(self) -> None:
        """The track in world coordinates (metres); the view matrix places it on screen."""
        track = self.scene.track
        self.static = pyglet.graphics.Batch()
        # road: the walkable grid as an image, so it matches what the physics sees exactly
        free = track.free
        rgba = np.zeros((*free.shape, 4), np.uint8)
        rgba[free] = (*ROAD, 255)
        road = pyglet.image.ImageData(free.shape[1], free.shape[0], "RGBA", rgba.tobytes())
        self.road = pyglet.sprite.Sprite(road, batch=self.static)
        self.road.position = (float(track.origin[0]), float(track.origin[1]), 0)
        self.road.scale = track.resolution
        # low-grip patches, a shade lighter, only where this window's own cars drive
        found = self.env.patches if track is self.env.track else np.zeros((0, 4))
        self.patches = [
            shapes.Circle(x, y, r, color=(*PATCH, round(110 * (1 - g) / 0.5)), batch=self.static)
            for x, y, r, g in found
        ]
        self.walls: list[shapes.MultiLine] = []
        self.walls_scale = 0.0

    def _build_walls(self) -> None:
        # rebuilt when the zoom changes enough, so lines keep the same thickness on screen
        track, scale = self.scene.track, self.camera.scale
        for line in self.walls:
            line.delete()
        self.walls = []
        for wall in (track.left_wall, track.right_wall):
            pts = np.vstack([wall, wall[:1]]) if track.closed else wall
            self.walls.append(
                shapes.MultiLine(
                    *pts.tolist(), thickness=WALL_PX / scale, color=WALL, batch=self.static
                )
            )
        self.walls_scale = scale

    def _match_shapes(self) -> None:
        """As many sprites as cars and lines as beams; a training run can differ from ours."""
        sc = self.scene
        while len(self.cars) < sc.n:
            self.cars.append(pyglet.sprite.Sprite(self.texture, batch=self.dynamic))
        while len(self.cars) > sc.n:
            self.cars.pop().delete()
        if len(self.beams) != len(sc.angles):
            for shape in (*self.beams, *self.hits):
                shape.delete()
            color = (*BEAM, 110)
            self.beams = [
                shapes.Line(0, 0, 0, 0, thickness=1, color=color, batch=self.dynamic)
                for _ in sc.angles
            ]
            self.hits = [
                shapes.Circle(0, 0, 2.5, color=BEAM, batch=self.dynamic) for _ in sc.angles
            ]
            self.set_sensors(self.show_sensors)

    # --- loop ---

    def tick(self, dt: float) -> None:
        if self.training is not None:
            self._poll_training()
            return
        if self.playback is not None:
            if not self.paused:
                self.playback.advance(self.speed or 4)
                self.scene = self.playback.scene()
            return
        if self.paused or self.draw_tool.active:
            return
        if self.speed:
            for _ in range(self.speed):
                self.step()
            return
        start = time.perf_counter()
        while time.perf_counter() - start < MAX_STEP_TIME:
            self.step()

    def step(self) -> None:
        env = self.env
        if self.agent is None:
            actions = np.zeros((env.n, 3))
        else:
            actions = self.agent.env_actions(
                self.agent.act(self.obs, env.context, deterministic=True)
            )
        if self.human:
            k, key = self.keys, pyglet.window.key
            pressed = Keys(k[key.LEFT], k[key.RIGHT], k[key.UP], k[key.DOWN], k[key.SPACE])
            actions[0] = self.steering.controls(pressed, env.agent_dt)
        context = env.context
        out = env.step(actions)
        if self.recorder is not None and self.human:
            self.recorder.record(self.obs, context, actions[0], out)
        self.obs = out.obs
        self.last_terms = out.terms[self.focus]
        done = out.terminated | out.truncated
        if done[self.focus]:
            self.last_end = f"last: {End(int(out.end[self.focus])).name.lower()} "
            self.last_end += f"after {out.episode_progress[self.focus] / env.track.length:.2f} laps"
        self.scene = Scene.from_env(env, np.where(done, 0.0, env.travelled / env.track.length))

    def _poll_training(self) -> None:
        assert self.training is not None
        for kind, data in self.training.poll():
            if kind == "start":
                self.stats.update(status="training", goal=data["goal"])
                self.scene.angles, self.scene.mount = data["angles"], data["mount"]
            elif kind == "track":
                self.scene.track = Track(data["spec"])
                self._build_track()
                self.fit()
            elif kind == "frame":
                self.scene.update(data)
                self.stats.update(
                    transitions=data["transitions"],
                    episodes=data["episodes"],
                    epsilon=data["epsilon"],
                )
            elif kind == "log":
                self.stats.update(laps=data["laps"], score=data["return"])
            elif kind == "eval":
                self.stats.update(eval=data["laps"], best=data["best"])
            elif kind == "done":
                self.train_status = f"{self.stats['run']}: saved at {data['transitions']:,} steps"
            elif kind == "error":
                self.train_status = f"{self.stats['run']} failed: {data['message'][:60]}"
                print(data["trace"])
        asked = self.training.stop_asked
        if asked and self.training.alive and time.monotonic() - asked > STOP_WAIT:
            self.training.kill()
            self.train_status = f"{self.stats['run']}: saving took too long, stopped without it"
        if not self.training.alive:
            if not self.train_status:  # died without a word: killed, or crashed on start
                code = self.training.process.exitcode
                self.train_status = f"{self.stats['run']}: training process quit (exit {code})"
            self._end_training()

    def hud_text(self) -> str:
        s = self.stats

        def num(key: str, fmt: str = "{:.2f}") -> str:
            value = s.get(key)
            return "-" if value in (None, "") else fmt.format(value)

        return "\n".join(
            [
                f"{s.get('run', '')}  {s.get('status', '')}",
                f"Steps   {num('transitions', '{:,}')} / {num('goal', '{:,}')}",
                f"Ep      {num('episodes', '{:,}')}   explore {num('epsilon')}",
                f"Score   {num('score')}",
                f"Laps    {num('laps')}",
                f"Eval    {num('eval')}   best {num('best')}",
            ]
        )

    def on_draw(self) -> None:
        self.clear()
        cam = self.camera
        if not self.walls or abs(math.log(cam.scale / self.walls_scale)) > 0.1:
            self._build_walls()
        # world layer in metres: screen = scale * world + (half window - center * scale)
        half = Vec3(self.width / 2, self.height / 2, 0)
        centre = Vec3(-float(cam.center[0]), -float(cam.center[1]), 0)
        self.view = (
            Mat4.from_translation(half)
            @ Mat4.from_rotation(cam.angle, Vec3(0, 0, 1))
            @ Mat4.from_scale(Vec3(cam.scale, cam.scale, 1))
            @ Mat4.from_translation(centre)
        )
        if self.draw_tool.active:
            self.draw_tool.draw()
            self.view = Mat4()
            self.label.text = "drawing   " + self.draw_tool.status()
            self.label.draw()
            self.menu.update()
            self.ui_batch.draw()
            return
        self.static.draw()
        self.view = Mat4()
        self.focus = min(self.focus, self.scene.n - 1)
        self._match_shapes()
        self._place_cars()
        self.dynamic.draw()
        sc, i = self.scene, self.focus
        if self.playback is not None:
            who = self.playback.caption(i)
        elif self.training is not None:
            who = f"training car {i + 1}/{sc.n}"
        else:
            who = "you" if self.human and i == 0 else f"car {i + 1}/{sc.n}"
        self.label.text = (
            f"{who}   {sc.vx[i]:.1f} m/s   laps {sc.laps[i]:.2f}   track {sc.track.spec.id}   "
            + ("" if self.training or self.playback else self.last_end)
            + ("   [paused]" if self.paused else "")
        )
        self.label.draw()
        if self.training is not None:
            self.hud_label.text = self.hud_text()
        self.menu.update()
        self.ui_batch.draw()

    def _place_cars(self) -> None:
        sc, i = self.scene, self.focus
        # LiDAR of the focused car
        origin, ends = sc.beams(i)
        o, e = self.to_screen(origin), self.to_screen(ends)
        for line, hit, (ex, ey) in zip(self.beams, self.hits, e, strict=True):
            line.x, line.y, line.x2, line.y2 = o[0], o[1], ex, ey
            hit.position = (ex, ey)
        # cars, scaled so the image's opaque box matches the car's length and width
        _, _, bw, bh = self.box
        p = self.env.params
        screen = self.to_screen(np.column_stack([sc.x, sc.y]))
        for k, sprite in enumerate(self.cars):
            sprite.update(
                x=screen[k, 0],
                y=screen[k, 1],
                # the image faces up and sprites turn clockwise
                rotation=90 - math.degrees(sc.yaw[k] + self.camera.angle),
                scale_x=p.width * self.camera.scale / bw,
                scale_y=p.length * self.camera.scale / bh,
            )
            sprite.opacity = 255 if k == i else 140

    # --- input ---

    # every event goes through the router: menu, then camera, then shortcuts (ui/input.py)

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        self.router.dispatch("on_key_press", symbol, modifiers)

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_press", x, y, button, modifiers)

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        self.router.dispatch("on_mouse_motion", x, y, dx, dy)
        self._update_cursor()

    def on_mouse_leave(self, x: int, y: int) -> None:
        self.router.dispatch("on_mouse_leave", x, y)
        self._update_cursor()

    def _update_cursor(self) -> None:
        over_control = self.menu.hovered is not None
        if over_control != self.hand_cursor:
            self.hand_cursor = over_control
            cursor = self.CURSOR_HAND if over_control else self.CURSOR_DEFAULT
            self.set_mouse_cursor(self.get_system_mouse_cursor(cursor))

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, mods: int) -> None:
        self.router.dispatch("on_mouse_drag", x, y, dx, dy, buttons, mods)

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        self.router.dispatch("on_mouse_release", x, y, button, modifiers)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> None:
        self.router.dispatch("on_mouse_scroll", x, y, scroll_x, scroll_y)

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self.camera.resize(width, height)
        if hasattr(self, "menu"):
            self._layout_ui(rebuild=True)  # the key hint shows or hides with the width

    def on_close(self) -> None:
        if self.training is not None:
            self.training.stop(wait=STOP_WAIT)  # let it save, so the run can be resumed
            self.training.kill()
        super().on_close()

    def frame(self) -> Image.Image:
        """The current window contents."""
        self.switch_to()
        self.on_draw()
        data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        raw = data.get_data("RGBA", data.width * 4)
        return Image.frombytes("RGBA", (data.width, data.height), raw).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )


class CameraControls:
    """Input layer: wheel zooms at the cursor, a drag on the world pans."""

    def __init__(self, viewer: Viewer) -> None:
        self.viewer = viewer

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> bool:
        return True  # take the press so the drag that follows comes here

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, *_: int) -> None:
        self.viewer.camera.pan(dx, dy)

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> bool:
        self.viewer.camera.zoom_at(1.15**scroll_y, x, y)
        return True


class Shortcuts:
    """Input layer: global keys, last in line."""

    def __init__(self, viewer: Viewer) -> None:
        self.viewer = viewer

    def on_key_press(self, symbol: int, modifiers: int) -> bool:
        v, key = self.viewer, pyglet.window.key
        actions = {
            key.P: lambda: v.set_paused(not v.paused),
            key.TAB: v.next_car,
            key.N: v.next_track,
            key.D: v.start_drawing,
            key.F: v.fit,
            key.C: lambda: v.follow(not v.camera.following),
            key.V: lambda: v.chase(not v.camera.chasing),
            key.ESCAPE: v.close,
        }
        if symbol not in actions:
            return False
        actions[symbol]()
        return True


def saved_track_files() -> list[Path]:
    return sorted(tracks_dir().glob("*.track.json"))


def saved_tracks() -> list[Track]:
    """Tracks in the tracks folder (drawn ones among them). Unreadable files are skipped."""
    found = []
    for path in saved_track_files():
        try:
            found.append(Track(TrackSpec.load(path)))
        except (OSError, ValueError, SettingsError) as e:
            print(f"skipping {path.name}: {e}")
    return found


def watch(
    policy: Path | None,
    cars: int = 8,
    seed: int = 0,
    screenshot: Path | None = None,
    after: float = 5.0,
    follow: bool = False,
    human: bool = False,
    train_settings: TrainSettings | None = None,
    run_settings: TrainSettings | None = None,
    replay: tuple[RunInfo, int] | None = None,
) -> None:
    """Open the viewer. With `screenshot`, record for `after` seconds and close: a .gif gets
    the whole clip at 10 frames per second, any other file just the last frame.

    `run_settings` (the policy's run) gives the car, physics and reward weights it learned
    with; `replay` opens on that run's evaluation drive at the given transitions."""
    env_settings = EnvSettings(cars=cars)
    car = Car.builtin()
    if run_settings is not None:
        env_settings = run_settings.env.replace(cars=cars)
        car = Car.builtin(run_settings.car)
    tracks = TrackPool(4, seed=seed + 10_000).tracks  # the evaluation tracks
    tracks += saved_tracks()
    env = BatchedEnv(car, tracks[0], env_settings, seed=seed)
    agent = None
    if policy is not None:
        from sdc.agents.policy import load_player

        sac = run_settings.sac if run_settings is not None else None
        agent = load_player(policy, env.obs_size, env.context_size, sac)
    viewer = Viewer(env, agent, tracks, human, train_settings)
    if replay is not None:
        viewer.watch_recording(*replay)
    viewer.follow(follow)
    viewer.chase(human)
    if screenshot is not None:
        frames: list[Image.Image] = []
        gif = screenshot.suffix.lower() == ".gif"

        def capture(dt: float) -> None:
            image = viewer.frame().convert("RGB")
            frames.append(image.resize((image.width // 2, image.height // 2)) if gif else image)

        def finish(dt: float) -> None:
            capture(0)
            if gif:
                frames[0].save(
                    screenshot, save_all=True, append_images=frames[1:], duration=100, loop=0
                )
            else:
                frames[-1].save(screenshot)
            viewer.close()
            pyglet.app.exit()

        if gif:
            pyglet.clock.schedule_interval(capture, 0.1)
        pyglet.clock.schedule_once(finish, after)
    pyglet.app.run()
