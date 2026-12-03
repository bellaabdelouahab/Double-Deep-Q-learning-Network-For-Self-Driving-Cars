"""A contact sheet of a scenario library: one thumbnail per scenario, titled by its family.

Road dark on a light ground, low-grip patches tinted by how slippery they are, and the start
as an arrow (a pale second one when a car may start either way round)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sdc import geometry as geo
from sdc.sim.env import start_poses
from sdc.sim.track import Track

from . import Scenario, library

THUMB = 220
TITLE = 18
GROUND = (236, 233, 226)
ROAD = (52, 54, 60)
PATCH = (214, 140, 54)
ARROW = (60, 200, 90)
OTHER_WAY = (170, 225, 180)


def thumbnail(sc: Scenario, size: int = THUMB) -> Image.Image:
    track = Track(sc.track)
    left = geo.offset(track.centerline, track.width / 2, True)
    right = geo.offset(track.centerline, -track.width / 2, True)
    walls = np.vstack([left, right])
    lo, hi = walls.min(axis=0), walls.max(axis=0)
    margin = 6
    scale = (size - 2 * margin) / float(max(hi - lo))
    centre = margin + (size - 2 * margin - (hi - lo) * scale) / 2

    def px(points: np.ndarray) -> list[tuple[float, float]]:
        p = (np.asarray(points).reshape(-1, 2) - lo) * scale + centre
        return [(float(x), float(size - y)) for x, y in p]  # y up

    img = Image.new("RGB", (size, size + TITLE), GROUND)
    draw = ImageDraw.Draw(img, "RGBA")
    outer, inner = (left, right) if abs(geo.polygon_area(left)) > abs(
        geo.polygon_area(right)) else (right, left)  # fmt: skip
    draw.polygon(px(outer), fill=ROAD)
    draw.polygon(px(inner), fill=GROUND)
    for px_, py_, r, grip in sc.patches:
        (cx, cy), rr = px(np.array([px_, py_]))[0], r * scale
        alpha = int(60 + 160 * (1 - grip))
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(*PATCH, alpha))
    st = sc.start
    s = np.array([np.mean(st.s) * track.length])
    ways = [(st.direction or 1, ARROW)] + ([(-1, OTHER_WAY)] if st.direction == 0 else [])
    for way, colour in reversed(ways):
        x, y, yaw = start_poses(
            track, s, np.array([float(way)]), np.array([np.mean(st.heading)]),
            np.array([np.mean(st.lateral)]), 0.0,
        )  # fmt: skip
        arrow(draw, px(np.array([x[0], y[0]]))[0], float(yaw[0]), colour)
    draw.rectangle((0, size, size, size + TITLE), fill=(255, 255, 255))
    draw.text((4, size + 3), sc.family[:34], fill=(20, 20, 20))
    return img


def arrow(
    draw: ImageDraw.ImageDraw, at: tuple[float, float], yaw: float, colour: tuple[int, ...]
) -> None:
    x, y = at
    dx, dy = math.cos(yaw), -math.sin(yaw)  # image y points down
    tip = (x + 14 * dx, y + 14 * dy)
    tail = (x - 8 * dx, y - 8 * dy)
    draw.line([tail, tip], fill=colour, width=3)
    side = (-dy, dx)
    draw.polygon(
        [
            (tip[0] + 4 * dx, tip[1] + 4 * dy),
            (tip[0] - 5 * dx + 5 * side[0], tip[1] - 5 * dy + 5 * side[1]),
            (tip[0] - 5 * dx - 5 * side[0], tip[1] - 5 * dy - 5 * side[1]),
        ],
        fill=colour,
    )


def gallery(folder: Path, out: Path, per_family: int = 2, columns: int = 6) -> int:
    """Render up to `per_family` scenarios of every family in the library at `folder` to
    `out`; returns how many."""
    by_family: dict[str, list[Scenario]] = {}
    for path in library.files(folder):
        sc = library.load(path)
        by_family.setdefault(sc.family, []).append(sc)
    thumbs = [thumbnail(sc) for name in sorted(by_family) for sc in by_family[name][:per_family]]
    columns = min(columns, len(thumbs))
    rows = math.ceil(len(thumbs) / columns)
    gap = 4
    w, h = thumbs[0].size
    sheet = Image.new("RGB", (columns * (w + gap) + gap, rows * (h + gap) + gap), (255, 255, 255))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, (gap + (i % columns) * (w + gap), gap + (i // columns) * (h + gap)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return len(thumbs)
