"""Obstacle helpers."""

import numpy as np


def test_danger_only_where_a_person_could_get_in_the_way() -> None:
    """RSS-style: in the stopping path (widened by how far they walk meanwhile), not merely near."""
    from sdc.sim.obstacles import danger_term

    car = dict(length=0.9, width=0.5, brake=6.0)
    x = y = yaw = np.zeros(1)

    def d(px, py, vx, walk=(0.0, 0.0)):
        return danger_term(
            np.array([[px, py, 0.1]]), np.array([walk]), x, y, yaw, np.array([vx]), **car
        )[0]

    assert d(1.0, 0.0, 3.0) == 1  # right ahead, within the stopping distance
    assert d(1.0, 0.0, 0.0) == 0  # standing still, a metre short of them
    assert d(-1.0, 0.0, 3.0) == 0  # behind
    assert d(1.0, 1.0, 3.0) == 0  # beside the path, standing
    assert d(1.0, 1.0, 3.0, walk=(0.0, -1.2)) == 1  # beside it, but walking in
    assert d(4.0, 0.0, 1.0) == 0  # far ahead of a slow car
