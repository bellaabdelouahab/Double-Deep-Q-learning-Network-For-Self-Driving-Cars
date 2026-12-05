"""A curriculum over where episodes start (JAX trainer only), both off by default.

Learnability: each training scenario keeps a running success rate p, an exponential moving
average over the episodes that end on it, and every `reweight_every` updates the scenarios
are drawn in proportion to p(1 - p) + `floor` ("No Regrets", Rutherford et al. 2024,
arXiv 2408.15099): mostly the ones the policy solves sometimes, not always or never.
Generated and drawn tracks keep their share.

An episode succeeds when it runs out of time (no crash, spin or stall) or covers at least
`success_laps` of a lap before it ends.

Archived starts (after Go-Explore): the states cars drive through are counted in cells
(track, stretch of the lap, heading against the way the car is meant to go, going forwards or
backwards, sliding or not), and a bounded archive keeps one exact car state for each of the
rarest cells. `archive_share` of the episodes start from one of them instead of the
track's own start, drawn more often the rarer its cell and the more learnable its episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from sdc.settings import Settings, SettingsError


@dataclass(frozen=True)
class ExploreSettings(Settings):
    SCHEMA: ClassVar[int] = 1

    # what counts as a success, for both parts
    success_laps: float = 0.5  # of a lap covered, or the episode timed out
    # moving-average step per finished episode; a run sees few episodes of each scenario
    success_rate: float = 0.2
    floor: float = 0.02  # added to p(1 - p), so nothing is never drawn
    # scenarios drawn by learnability, the weights recomputed every so many updates
    learnability: bool = False
    reweight_every: int = 1000
    # episodes started from archived states; 0: off
    archive_share: float = 0.0
    archive_size: int = 4096  # states kept
    s_bins: int = 16  # stretches of a lap
    heading_bins: int = 8  # one of them facing backwards
    slip_deg: float = 15.0  # body slip from which a car counts as sliding
    inserts_per_step: int = 32  # new states archived per env step at most
    # the endless curriculum (training/evolve.py), with learnability: every so many
    # transitions, mastered scenarios make way for harder children of frontier ones; 0: off
    evolve_every: int = 0
    evolve_mastered: float = 0.85  # success above which a scenario counts as mastered
    evolve_share: float = 0.15  # of the scenarios replaced at most each time

    def validate(self) -> None:
        if self.success_laps <= 0 or not 0 < self.success_rate <= 1 or self.floor <= 0:
            raise SettingsError("explore: success_laps, success_rate and floor must be positive")
        if self.reweight_every < 1:
            raise SettingsError("explore: reweight_every must be positive")
        if not 0 <= self.archive_share <= 1:
            raise SettingsError("explore: archive_share must be in [0, 1]")
        if min(self.archive_size, self.s_bins, self.heading_bins, self.inserts_per_step) < 1:
            raise SettingsError("explore: archive sizes and bins must be positive")
        if self.evolve_every < 0 or not 0 < self.evolve_share <= 1:
            raise SettingsError("explore: evolve_every >= 0 and 0 < evolve_share <= 1")
        if self.evolve_every and not self.learnability:
            raise SettingsError("explore: evolving needs learnability, to know what is mastered")
        if self.evolve_every and self.archive:
            raise SettingsError("explore: evolving replaces tracks the archive's states are on")

    @property
    def archive(self) -> bool:
        return self.archive_share > 0

    @property
    def active(self) -> bool:
        return self.learnability or self.archive


def learnability_weights(
    base: np.ndarray, scenario: np.ndarray, p: np.ndarray, floor: float
) -> np.ndarray:
    """Track weights: the scenarios' share of `base`, split in proportion to p(1 - p) + floor;
    the other tracks keep theirs."""
    w = np.array(base, np.float64)
    if scenario.any():
        score = p[scenario] * (1 - p[scenario]) + floor
        w[scenario] = w[scenario].sum() * score / score.sum()
    return w
