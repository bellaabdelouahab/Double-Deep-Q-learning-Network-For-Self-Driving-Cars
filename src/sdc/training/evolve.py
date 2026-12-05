"""An endless curriculum: scenarios the policy has mastered make way for harder children of
the ones it is still learning (after ACCEL, Parker-Holder et al. 2022).

Learnability (training/explore.py) keeps a success rate per training track. Every
`ExploreSettings.evolve_every` transitions, the most-mastered scenarios (success above
`evolve_mastered`) are replaced, up to `evolve_share` of them, by mutations of frontier
scenarios (success near one half): slicker patches, a new patch, a faster start. A child's
children are harder again, so there is no last level. The held-out scenarios never change.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np

from sdc.sim.scenarios import Scenario
from sdc.sim.track import Track

MIN_GRIP = 0.08
MAX_START_SPEED = 7.0


def mutate(track: Track, rng: np.random.Generator, tag: str) -> Track:
    """A harder child of a scenario track: same road, one or two of slicker patches, a new
    patch, a faster start. `tag` makes its id (and so its random patches) its own."""
    sc = track.scenario
    assert sc is not None
    patches = [tuple(p) for p in sc.patches]
    start = sc.start
    kinds = rng.choice(3, size=int(rng.integers(1, 3)), replace=False)
    for kind in kinds:
        if kind == 0 and patches:  # slicker
            f = rng.uniform(0.75, 0.9)
            patches = [(x, y, r, max(g * f, MIN_GRIP)) for x, y, r, g in patches]
        elif kind in (0, 1):  # a new patch somewhere on the road
            pose = track.pose_at(float(rng.uniform(0, track.length)))
            off = float(rng.uniform(-0.3, 0.3))
            x = pose.x - math.sin(pose.yaw) * off
            y = pose.y + math.cos(pose.yaw) * off
            patches.append((x, y, float(rng.uniform(1.0, 2.5)), float(rng.uniform(0.15, 0.6))))
        else:  # arriving faster
            add = float(rng.uniform(0.5, 1.0))
            lo, hi = start.speed
            start = replace(
                start, speed=(min(lo + add, MAX_START_SPEED), min(hi + add, MAX_START_SPEED))
            )
    spec = replace(track.spec, id=f"{track.spec.id}+{tag}")
    child: Scenario = replace(sc, track=spec, patches=patches, start=start)
    out = copy.copy(track)  # the same road: its map is shared, not rebuilt
    out.spec = spec
    out.scenario = child
    return out


def evolve(
    tracks: list[Track],
    scenario: np.ndarray,
    p: np.ndarray,
    mastered: float,
    share: float,
    rng: np.random.Generator,
    tag: str,
) -> list[int]:
    """Replace mastered scenario tracks in `tracks` by children of frontier ones, in place.
    Returns the indices replaced."""
    idx = np.flatnonzero(scenario)
    if not len(idx):
        return []
    done = idx[p[idx] > mastered]
    done = done[np.argsort(-p[done])][: max(1, int(share * len(idx)))]
    if not len(done):
        return []
    frontier = idx[(p[idx] > 0.15) & (p[idx] < 0.85)]
    if not len(frontier):
        frontier = idx
    score = p[frontier] * (1 - p[frontier]) + 0.01
    parents = rng.choice(frontier, size=len(done), p=score / score.sum())
    for k, (j, parent) in enumerate(zip(done, parents, strict=True)):
        tracks[j] = mutate(tracks[parent], rng, f"{tag}.{k}")
    return [int(j) for j in done]
