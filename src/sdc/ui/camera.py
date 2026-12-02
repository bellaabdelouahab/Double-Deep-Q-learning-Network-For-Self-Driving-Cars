"""World <-> screen transform with zoom, pan and follow. No pyglet here, so it's easy to test.

Screen coordinates are framebuffer pixels with y up (pyglet's convention). The world never
depends on the screen: the camera only decides which part is visible and how big.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from sdc.geometry import Array

CHASE_AHEAD = 0.3  # in chase view the car sits this fraction of the height below the middle
CHASE_TURN = 0.35  # seconds for the view to turn most of the way with the car
MIN_ZOOM, MAX_ZOOM = 0.1, 20.0  # relative to the zoom that fits the whole track
FOLLOW_TIME = 0.25  # seconds for the view to catch up most of the way with a followed car


class Camera:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.center = np.zeros(2)  # world point in the middle of the screen
        self.scale = 1.0  # pixels per metre
        self.fit_scale = 1.0
        self.following = False
        self.chasing = False  # behind the car, turning with it
        self.angle = 0.0  # radians the world is turned on screen, counterclockwise

    def _turn(self, v: Array, angle: float) -> Array:
        c, s = math.cos(angle), math.sin(angle)
        return v @ np.array([[c, s], [-s, c]])  # rows are points

    def resize(self, width: int, height: int) -> None:
        """Keep the same world point in the middle; the visible area grows or shrinks."""
        self.width, self.height = width, height

    def fit(self, lo: Array, hi: Array, margin: float = 0.05) -> None:
        """Show the box lo..hi (world), with `margin` of the screen left around it."""
        size = np.maximum(np.asarray(hi) - lo, 1e-6)
        self.fit_scale = min(self.width / size[0], self.height / size[1]) * (1 - 2 * margin)
        self.scale = self.fit_scale
        self.center = (np.asarray(lo, dtype=float) + hi) / 2
        self.following = self.chasing = False
        self.angle = 0.0

    @property
    def zoom(self) -> float:
        """Scale relative to fitting the whole track."""
        return self.scale / self.fit_scale

    def to_screen(self, points: npt.ArrayLike) -> Array:
        half = np.array([self.width, self.height]) / 2
        rel = np.asarray(points, dtype=float) - self.center
        return self._turn(rel, self.angle) * self.scale + half

    def to_world(self, points: npt.ArrayLike) -> Array:
        half = np.array([self.width, self.height]) / 2
        rel = (np.asarray(points, dtype=float) - half) / self.scale
        return self._turn(rel, -self.angle) + self.center

    def pan(self, dx: float, dy: float) -> None:
        """Move the view with a drag of (dx, dy) screen pixels: the world follows the mouse."""
        self.center = self.center - self._turn(np.array([dx, dy]), -self.angle) / self.scale
        self.following = self.chasing = False

    def zoom_at(self, factor: float, x: float, y: float) -> None:
        """Zoom by `factor`, keeping the world point under screen (x, y) where it is."""
        anchor = self.to_world([x, y])
        lo, hi = MIN_ZOOM * self.fit_scale, MAX_ZOOM * self.fit_scale
        self.scale = min(max(self.scale * factor, lo), hi)
        if not (self.following or self.chasing):
            screen = np.array([x, y]) - np.array([self.width, self.height]) / 2
            self.center = anchor - self._turn(screen, -self.angle) / self.scale

    def follow(self, target: npt.ArrayLike, dt: float) -> None:
        """Glide towards `target` (world); call every frame while following."""
        if not self.following:
            return
        keep = math.exp(-dt / FOLLOW_TIME * 3)  # ~95% of the way after FOLLOW_TIME
        target = np.asarray(target, dtype=float)
        self.center = target + (self.center - target) * keep

    def chase(self, target: npt.ArrayLike, yaw: float, dt: float) -> None:
        """Sit behind a car heading `yaw`, turned so it drives up the screen."""
        if not self.chasing:
            return
        want = math.pi / 2 - yaw
        diff = (want - self.angle + math.pi) % (2 * math.pi) - math.pi
        self.angle += diff * (1 - math.exp(-dt / CHASE_TURN * 3))
        up = self._turn(np.array([0.0, 1.0]), -self.angle)  # screen up, in the world
        ahead = up * CHASE_AHEAD * self.height / self.scale
        self.center = np.asarray(target, dtype=float) + ahead

    def visible(self) -> tuple[Array, Array]:
        """World box currently on screen, (lo, hi)."""
        return self.to_world([0, 0]), self.to_world([self.width, self.height])
