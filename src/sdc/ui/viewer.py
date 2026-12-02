"""Viewer: watch a policy drive. Track, cars, the focused car's LiDAR and a status line.

Mouse: wheel zooms at the cursor, drag pans. Keys: F fit the track, C follow the focused car,
Tab next car, N next track, P pause, Esc quit. In drive mode you drive car 1 with the arrows
and Space (handbrake); a policy, if given, drives the others.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyglet
from PIL import Image
from pyglet import shapes
from pyglet.math import Mat4, Vec3

from sdc.agents.ddqn import DDQN
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv, End, EnvSettings
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackPool
from sdc.ui.camera import Camera
from sdc.ui.drive import Keys, keyboard_controls

BACKGROUND = (32, 34, 38, 255)
ROAD = (70, 72, 78)
WALL = (230, 230, 230, 255)
BEAM = (80, 220, 255)
WALL_PX = 2.0  # wall thickness on screen, whatever the zoom
FOLLOW_ZOOM = 4.0  # zoom used when following starts from further out


def car_texture(car: Car) -> tuple[pyglet.image.AbstractImage, tuple[float, float, float, float]]:
    """The car image, plus the opaque area's box (x, y, w, h) in image pixels, y up."""
    img = Image.open(car.image_path).convert("RGBA")
    if car.profile.image_forward == "right":
        img = img.rotate(90, expand=True)
    alpha = np.asarray(img)[:, :, 3] > car.profile.footprint_alpha * 255
    rows, cols = np.nonzero(alpha)
    h = img.height
    box = (cols.min(), h - 1 - rows.max(), cols.max() - cols.min() + 1, rows.max() - rows.min() + 1)
    raw = pyglet.image.ImageData(img.width, img.height, "RGBA", img.tobytes(), -img.width * 4)
    return raw, tuple(float(v) for v in box)  # type: ignore[return-value]


class Viewer(pyglet.window.Window):
    def __init__(
        self, env: BatchedEnv, agent: DDQN | None, tracks: list[Track], human: bool = False
    ) -> None:
        super().__init__(1280, 860, "sdc drive" if human else "sdc viewer", resizable=True)
        self.env, self.agent, self.tracks, self.human = env, agent, tracks, human
        self.keys = pyglet.window.key.KeyStateHandler()
        self.push_handlers(self.keys)
        self.last_end = ""
        self.track_index = 0
        self.focus = 0
        self.paused = False
        self.obs = env.reset(track=tracks[0])
        self.texture, self.box = car_texture(env.car)
        bx, by, bw, bh = self.box
        self.texture.anchor_x, self.texture.anchor_y = int(bx + bw / 2), int(by + bh / 2)
        self.static = pyglet.graphics.Batch()
        self.static_shapes: list[object] = []
        self.dynamic = pyglet.graphics.Batch()
        self.beams = [
            shapes.Line(0, 0, 0, 0, thickness=1, color=(*BEAM, 110), batch=self.dynamic)
            for _ in env.lidar.angles
        ]
        self.hits = [shapes.Circle(0, 0, 2.5, color=BEAM, batch=self.dynamic) for _ in self.beams]
        self.cars = [pyglet.sprite.Sprite(self.texture, batch=self.dynamic) for _ in range(env.n)]
        pyglet.gl.glClearColor(*(c / 255 for c in BACKGROUND))
        self.label = pyglet.text.Label("", x=12, y=12, color=(220, 220, 220, 255), font_size=12)
        self.laps = np.zeros(env.n)
        self.camera = Camera(self.width, self.height)
        self._build_track()
        self.fit()
        pyglet.clock.schedule_interval(self.tick, env.agent_dt)
        pyglet.clock.schedule_interval(self.animate, 1 / 60)

    # --- camera ---

    def fit(self) -> None:
        track = self.env.track
        walls = np.vstack([track.left_wall, track.right_wall])
        self.camera.fit(walls.min(axis=0), walls.max(axis=0))

    def follow(self, on: bool) -> None:
        self.camera.following = on
        if on and self.camera.zoom < FOLLOW_ZOOM:
            self.camera.zoom_at(FOLLOW_ZOOM / self.camera.zoom, self.width / 2, self.height / 2)

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        return self.camera.to_screen(points)

    def animate(self, dt: float) -> None:
        st = self.env.state
        self.camera.follow(np.array([st.x[self.focus], st.y[self.focus]]), dt)

    def _build_track(self) -> None:
        """The track in world coordinates (metres); the view matrix places it on screen."""
        track = self.env.track
        self.static = pyglet.graphics.Batch()
        # road: the walkable grid as an image, so it matches what the physics sees exactly
        free = track.free
        rgba = np.zeros((*free.shape, 4), np.uint8)
        rgba[free] = (*ROAD, 255)
        road = pyglet.image.ImageData(free.shape[1], free.shape[0], "RGBA", rgba.tobytes())
        self.road = pyglet.sprite.Sprite(road, batch=self.static)
        self.road.position = (float(track.origin[0]), float(track.origin[1]), 0)
        self.road.scale = track.resolution
        self.walls: list[shapes.MultiLine] = []
        self.walls_scale = 0.0

    def _build_walls(self) -> None:
        # rebuilt when the zoom changes enough, so lines keep the same thickness on screen
        track, scale = self.env.track, self.camera.scale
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

    # --- loop ---

    def tick(self, dt: float) -> None:
        if self.paused:
            return
        env = self.env
        if self.agent is None:
            actions = np.zeros((env.n, 3))
        else:
            actions = DISCRETE_ACTIONS[self.agent.act(self.obs, env.context, deterministic=True)]
        if self.human:
            k, key = self.keys, pyglet.window.key
            pressed = Keys(k[key.LEFT], k[key.RIGHT], k[key.UP], k[key.DOWN], k[key.SPACE])
            actions[0] = keyboard_controls(pressed)
        out = env.step(actions)
        self.obs = out.obs
        done = out.terminated | out.truncated
        if done[self.focus]:
            self.last_end = f"last: {End(int(out.end[self.focus])).name.lower()} "
            self.last_end += f"after {out.episode_progress[self.focus] / env.track.length:.2f} laps"
        self.laps = np.where(done, 0.0, env.travelled / env.track.length)

    def on_draw(self) -> None:
        self.clear()
        cam = self.camera
        if not self.walls or abs(math.log(cam.scale / self.walls_scale)) > 0.1:
            self._build_walls()
        # world layer in metres: screen = scale * world + (half window - center * scale)
        shift = np.array([self.width, self.height]) / 2 - cam.center * cam.scale
        self.view = Mat4.from_translation(Vec3(float(shift[0]), float(shift[1]), 0)) @ (
            Mat4.from_scale(Vec3(cam.scale, cam.scale, 1))
        )
        self.static.draw()
        self.view = Mat4()
        self._place_cars()
        self.dynamic.draw()
        st = self.env.state
        who = "you" if self.human and self.focus == 0 else f"car {self.focus + 1}/{self.env.n}"
        self.label.text = (
            f"{who}   {st.vx[self.focus]:.1f} m/s   laps {self.laps[self.focus]:.2f}   "
            f"track {self.env.track.spec.id}   {self.last_end}"
            + ("   [paused]" if self.paused else "")
        )
        self.label.draw()

    def _place_cars(self) -> None:
        env, st, i = self.env, self.env.state, self.focus
        # LiDAR of the focused car
        c, s = math.cos(st.yaw[i]), math.sin(st.yaw[i])
        mx, my = env.lidar.mount
        origin = np.array([st.x[i] + c * mx - s * my, st.y[i] + s * mx + c * my])
        angles = st.yaw[i] + env.lidar.angles
        ends = origin + env.scan[i][:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        o, e = self.to_screen(origin), self.to_screen(ends)
        for line, hit, (ex, ey) in zip(self.beams, self.hits, e, strict=True):
            line.x, line.y, line.x2, line.y2 = o[0], o[1], ex, ey
            hit.position = (ex, ey)
        # cars, scaled so the image's opaque box matches the car's length and width
        _, _, bw, bh = self.box
        screen = self.to_screen(np.column_stack([st.x, st.y]))
        for k, sprite in enumerate(self.cars):
            sprite.update(
                x=screen[k, 0],
                y=screen[k, 1],
                rotation=90 - math.degrees(st.yaw[k]),  # the image faces up, sprites turn clockwise
                scale_x=env.params.width * self.camera.scale / bw,
                scale_y=env.params.length * self.camera.scale / bh,
            )
            sprite.opacity = 255 if k == i else 140

    # --- input ---

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        key = pyglet.window.key
        if symbol == key.P:
            self.paused = not self.paused
        elif symbol == key.TAB:
            self.focus = (self.focus + 1) % self.env.n
        elif symbol == key.N:
            self.track_index = (self.track_index + 1) % len(self.tracks)
            self.obs = self.env.reset(track=self.tracks[self.track_index])
            self._build_track()
            self.fit()
        elif symbol == key.F:
            self.fit()
        elif symbol == key.C:
            self.follow(not self.camera.following)
        elif symbol == key.ESCAPE:
            self.close()

    def on_mouse_scroll(self, x: int, y: int, scroll_x: float, scroll_y: float) -> None:
        self.camera.zoom_at(1.15**scroll_y, x, y)

    def on_mouse_drag(self, x: int, y: int, dx: int, dy: int, buttons: int, mods: int) -> None:
        self.camera.pan(dx, dy)

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self.camera.resize(width, height)

    def frame(self) -> Image.Image:
        """The current window contents."""
        self.switch_to()
        self.on_draw()
        data = pyglet.image.get_buffer_manager().get_color_buffer().get_image_data()
        raw = data.get_data("RGBA", data.width * 4)
        return Image.frombytes("RGBA", (data.width, data.height), raw).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )


def watch(
    policy: Path | None,
    cars: int = 8,
    seed: int = 0,
    screenshot: Path | None = None,
    after: float = 5.0,
    follow: bool = False,
    human: bool = False,
) -> None:
    """Open the viewer. With `screenshot`, record for `after` seconds and close: a .gif gets
    the whole clip at 10 frames per second, any other file just the last frame."""
    car = Car.builtin()
    tracks = TrackPool(4, seed=seed + 10_000).tracks  # the evaluation tracks
    env = BatchedEnv(car, tracks[0], EnvSettings(cars=cars), seed=seed)
    agent = None
    if policy is not None:
        agent = DDQN(env.obs_size, env.context_size, len(DISCRETE_ACTIONS))
        agent.load_policy(policy)
    viewer = Viewer(env, agent, tracks, human)
    viewer.follow(follow or human)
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
