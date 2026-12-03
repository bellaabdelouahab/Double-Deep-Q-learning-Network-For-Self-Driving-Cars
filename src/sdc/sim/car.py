"""Car profiles: size, physics numbers, image and collision outline.

A profile lives in a folder next to its image (car.json + car.png). Values left as null are
derived from the size, so resizing a car keeps it sensible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from PIL import Image
from skimage import measure

from sdc import geometry as geo
from sdc.geometry import Array
from sdc.settings import Settings, SettingsError

MASS_PER_AREA = 21.0  # kg per m² of footprint, about right for a large (1:5) RC car
MAX_FOOTPRINT_VERTICES = 24

BUILTIN_CARS = Path(str(files("sdc") / "assets" / "cars"))


@dataclass(frozen=True)
class Tyre(Settings):
    mu: float = 1.0  # friction coefficient
    b: float = 7.0  # Pacejka stiffness factor
    c: float = 1.6  # Pacejka shape factor
    # metres rolled before a change of slip builds its full sideways force (relaxation length)
    relaxation: float = 0.05
    # how much a tyre's friction drops per unit of extra load over its static share; it
    # makes load shifted to one side cost grip overall, as on real tyres
    load_sensitivity: float = 0.15


@dataclass(frozen=True)
class CarProfile(Settings):
    SCHEMA: ClassVar[int] = 1

    id: str
    image: str = "car.png"
    image_forward: Literal["up", "right"] = "up"  # which way the car points in the image
    length: float = 0.9
    width: float = 0.5
    wheelbase: float | None = None  # null = 60% of length
    cg_to_front: float | None = None  # centre of gravity to front axle; null = 48% of wheelbase
    mass: float | None = None  # null = from footprint area
    yaw_inertia: float | None = None  # null = uniform box
    max_steer_deg: float = 24.0
    max_steer_rate_deg_s: float = 400.0
    max_speed: float = 8.0
    max_reverse_speed: float = 1.5
    max_accel: float = 6.0
    max_brake: float = 9.0
    cg_height: float | None = None  # null = 12% of length; sets how much weight shifts
    drag: float = 0.02  # air drag, 1/m: deceleration = drag x speed²
    motor_lag: float = 0.06  # s, how fast the motor follows the throttle
    handbrake: float = 1.5  # full handbrake, as a multiple of the rear tyres' grip
    drive_front: float = 0.0  # share of the drive on the front wheels: 0 rear, 0.5 4WD
    brake_front: float | None = None  # fixed share of braking at the front; None = by load
    tyre: Tyre = field(default_factory=Tyre)
    footprint: list[tuple[float, float]] | None = None  # metres, car frame; null = from image
    footprint_alpha: float = 0.5  # pixels more opaque than this count as car

    def validate(self) -> None:
        for name in ("length", "width", "max_speed", "max_accel", "max_brake"):
            if getattr(self, name) <= 0:
                raise SettingsError(f"car '{self.id}': {name} must be positive")
        if self.wheelbase is not None and not 0 < self.wheelbase <= self.length:
            raise SettingsError(f"car '{self.id}': wheelbase must be in (0, length]")
        if not 0 < self.max_steer_deg < 60:
            raise SettingsError(f"car '{self.id}': max_steer_deg must be in (0, 60)")
        if not 0 <= self.drive_front <= 1:
            raise SettingsError(f"car '{self.id}': drive_front must be in [0, 1]")
        if self.brake_front is not None and not 0 <= self.brake_front <= 1:
            raise SettingsError(f"car '{self.id}': brake_front must be in [0, 1]")
        if self.drag < 0 or self.motor_lag < 0 or self.handbrake <= 0:
            raise SettingsError(f"car '{self.id}': drag, motor_lag >= 0 and handbrake > 0")
        if self.cg_height is not None and self.cg_height <= 0:
            raise SettingsError(f"car '{self.id}': cg_height must be positive")
        if not 0 < self.footprint_alpha < 1:
            raise SettingsError(f"car '{self.id}': footprint_alpha must be in (0, 1)")
        if self.footprint is not None and len(self.footprint) < 3:
            raise SettingsError(f"car '{self.id}': footprint needs at least 3 points")

    def params(self) -> CarParams:
        wheelbase = self.wheelbase if self.wheelbase is not None else 0.6 * self.length
        lf = self.cg_to_front if self.cg_to_front is not None else 0.48 * wheelbase
        mass = self.mass if self.mass is not None else MASS_PER_AREA * self.length * self.width
        inertia = (
            self.yaw_inertia
            if self.yaw_inertia is not None
            else mass * (self.length**2 + self.width**2) / 12
        )
        return CarParams(
            length=self.length,
            width=self.width,
            wheelbase=wheelbase,
            lf=lf,
            lr=wheelbase - lf,
            mass=mass,
            yaw_inertia=inertia,
            max_steer=math.radians(self.max_steer_deg),
            max_steer_rate=math.radians(self.max_steer_rate_deg_s),
            max_speed=self.max_speed,
            max_reverse_speed=self.max_reverse_speed,
            max_accel=self.max_accel,
            max_brake=self.max_brake,
            mu=self.tyre.mu,
            tyre_b=self.tyre.b,
            tyre_c=self.tyre.c,
            cg_height=self.cg_height if self.cg_height is not None else 0.12 * self.length,
            drag=self.drag,
            motor_lag=self.motor_lag,
            handbrake=self.handbrake,
            relaxation=self.tyre.relaxation,
            load_sensitivity=self.tyre.load_sensitivity,
            drive_front=self.drive_front,
            brake_front=self.brake_front,
        )


@dataclass(frozen=True)
class CarParams:
    """Plain numbers the physics needs, with everything derived and in SI units."""

    length: float
    width: float
    wheelbase: float
    lf: float  # centre of gravity to front axle
    lr: float  # centre of gravity to rear axle
    mass: float
    yaw_inertia: float
    max_steer: float  # rad
    max_steer_rate: float  # rad/s
    max_speed: float
    max_reverse_speed: float
    max_accel: float
    max_brake: float
    mu: float
    tyre_b: float
    tyre_c: float
    cg_height: float = 0.1
    drag: float = 0.0
    motor_lag: float = 0.0
    handbrake: float = 1.5
    relaxation: float = 0.0
    load_sensitivity: float = 0.0
    drive_front: float = 0.0
    brake_front: float | None = None


@dataclass
class Car:
    """A loaded profile with its image path and collision outline."""

    profile: CarProfile
    folder: Path
    footprint: Array  # (K, 2) polygon in the car frame, counter-clockwise, metres

    @classmethod
    def load(cls, folder: str | Path) -> Car:
        folder = Path(folder)
        profile = CarProfile.load(folder / "car.json")
        if profile.footprint is not None:
            outline = geo.as_points(profile.footprint)
            if geo.polygon_area(outline) < 0:
                outline = outline[::-1].copy()
        else:
            outline = footprint_from_image(
                folder / profile.image,
                profile.length,
                profile.width,
                profile.footprint_alpha,
                profile.image_forward,
            )
        return cls(profile, folder, outline)

    @classmethod
    def builtin(cls, name: str = "red") -> Car:
        return cls.load(BUILTIN_CARS / name)

    @property
    def image_path(self) -> Path:
        return self.folder / self.profile.image

    def params(self) -> CarParams:
        return self.profile.params()


def footprint_from_image(
    path: str | Path,
    length: float,
    width: float,
    alpha: float = 0.5,
    forward: Literal["up", "right"] = "up",
    max_vertices: int = MAX_FOOTPRINT_VERTICES,
) -> Array:
    """Trace the outline of the opaque part of a car image, in metres in the car frame.

    The opaque area is stretched to `length` x `width`, centred on the origin, with the car
    facing +x. Concave parts (mirrors, wings) are kept; it's not a convex hull.
    """
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    mask = rgba[..., 3] > alpha * 255
    if forward == "right":
        mask = np.rot90(mask)  # make the car point up like the default
    if mask.sum() < 3:
        raise ValueError(f"{path}: no opaque pixels to trace")

    padded = np.pad(mask, 1).astype(float)  # pad so outlines touching the edge still close
    contours = measure.find_contours(padded, 0.5)
    outline = max(contours, key=len)  # (row, col), the outer edge

    tol = 0.5
    simple = measure.approximate_polygon(outline, tol)
    while len(simple) - 1 > max_vertices:
        tol *= 1.5
        simple = measure.approximate_polygon(outline, tol)
    simple = simple[:-1]  # approximate_polygon repeats the first point at the end

    rows, cols = np.nonzero(mask)
    top, bottom = int(np.min(rows)), int(np.max(rows)) + 1
    left, right = int(np.min(cols)), int(np.max(cols)) + 1
    r = simple[:, 0] - 1  # undo the padding
    c = simple[:, 1] - 1
    x = ((top + bottom) / 2 - r) / (bottom - top) * length  # image up = car forward
    y = ((left + right) / 2 - c) / (right - left) * width  # image left = car left
    poly = np.column_stack([x, y])
    if geo.polygon_area(poly) < 0:
        poly = poly[::-1].copy()
    return poly
