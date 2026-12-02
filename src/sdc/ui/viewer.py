"""Minimal viewer: watch a policy drive. Track, cars, the focused car's LiDAR and a status line.

Keys: space pause, N next track, Tab next car, Esc quit. Menus and the camera come later.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyglet
from PIL import Image
from pyglet import shapes

from sdc.agents.ddqn import DDQN
from sdc.sim.car import Car
from sdc.sim.env import DISCRETE_ACTIONS, BatchedEnv, EnvSettings
from sdc.sim.track import Track
from sdc.sim.track_gen import TrackPool

BACKGROUND = (32, 34, 38, 255)
ROAD = (70, 72, 78)
WALL = (230, 230, 230, 255)
BEAM = (80, 220, 255)
MARGIN = 0.05  # of the window, around the track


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
    def __init__(self, env: BatchedEnv, agent: DDQN | None, tracks: list[Track]) -> None:
        super().__init__(1280, 860, "sdc viewer", resizable=True)
        self.env, self.agent, self.tracks = env, agent, tracks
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
        self._layout()
        pyglet.clock.schedule_interval(self.tick, env.agent_dt)

    # --- world to screen ---

    def _layout(self) -> None:
        track = self.env.track
        walls = np.vstack([track.left_wall, track.right_wall])
        lo, hi = walls.min(axis=0), walls.max(axis=0)
        w, h = self.get_framebuffer_size()
        self.px_per_m = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1])) * (1 - 2 * MARGIN)
        self.offset = np.array([w, h]) / 2 - (lo + hi) / 2 * self.px_per_m
        self._build_static()

    def to_screen(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points) * self.px_per_m + self.offset

    def _build_static(self) -> None:
        track = self.env.track
        self.static = pyglet.graphics.Batch()
        keep: list[object] = []
        # road: the walkable grid as an image, so it matches what the physics sees exactly
        free = track.free
        rgba = np.zeros((*free.shape, 4), np.uint8)
        rgba[free] = (*ROAD, 255)
        road = pyglet.image.ImageData(free.shape[1], free.shape[0], "RGBA", rgba.tobytes())
        sprite = pyglet.sprite.Sprite(road, batch=self.static)
        sprite.position = (*self.to_screen(track.origin), 0)
        sprite.scale = track.resolution * self.px_per_m
        keep.append(sprite)
        for wall in (track.left_wall, track.right_wall):
            pts = self.to_screen(wall)
            if track.closed:
                pts = np.vstack([pts, pts[:1]])
            keep.append(shapes.MultiLine(*pts.tolist(), thickness=2, color=WALL, batch=self.static))
        self.static_shapes = keep

    # --- loop ---

    def tick(self, dt: float) -> None:
        if self.paused:
            return
        env = self.env
        if self.agent is None:
            actions = np.zeros((env.n, 3))
        else:
            actions = DISCRETE_ACTIONS[self.agent.act(self.obs, env.context, deterministic=True)]
        out = env.step(actions)
        self.obs = out.obs
        done = out.terminated | out.truncated
        self.laps = np.where(done, 0.0, env.travelled / env.track.length)

    def on_draw(self) -> None:
        self.clear()
        self.static.draw()
        self._place_cars()
        self.dynamic.draw()
        st = self.env.state
        self.label.text = (
            f"car {self.focus + 1}/{self.env.n}   {st.vx[self.focus]:.1f} m/s   "
            f"laps {self.laps[self.focus]:.2f}   track {self.env.track.spec.id}"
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
                scale_x=env.params.width * self.px_per_m / bw,
                scale_y=env.params.length * self.px_per_m / bh,
            )
            sprite.opacity = 255 if k == i else 140

    # --- input ---

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        key = pyglet.window.key
        if symbol == key.SPACE:
            self.paused = not self.paused
        elif symbol == key.TAB:
            self.focus = (self.focus + 1) % self.env.n
        elif symbol == key.N:
            self.track_index = (self.track_index + 1) % len(self.tracks)
            self.obs = self.env.reset(track=self.tracks[self.track_index])
            self._layout()
        elif symbol == key.ESCAPE:
            self.close()

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self._layout()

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
    viewer = Viewer(env, agent, tracks)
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
