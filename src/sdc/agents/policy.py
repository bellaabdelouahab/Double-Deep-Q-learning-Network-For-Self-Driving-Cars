"""Loading a saved policy just to drive with it."""

from __future__ import annotations

from pathlib import Path

import keras

from sdc.agents.ddqn import DDQN, DDQNSettings
from sdc.agents.sac import CONTROLS, SAC, SACSettings


def load_player(
    path: Path, obs_size: int, context_size: int, sac: SACSettings | None = None
) -> DDQN | SAC:
    """A DDQN or SAC agent with the policy at `path`, told apart by the network's outputs.
    `sac` is the run's SAC settings, for how its actions map to controls."""
    model = keras.models.load_model(path, safe_mode=True)
    outputs = int(model.output_shape[-1])
    hidden = tuple(int(layer.units) for layer in model.layers[1:-1] if hasattr(layer, "units"))
    agent: DDQN | SAC
    if outputs == 2 * CONTROLS:  # a SAC actor: a mean and a log std per control
        playing_sac = (sac or SACSettings()).replace(batch_size=1, replay_size=1, hidden=hidden)
        agent = SAC(obs_size, context_size, playing_sac)
    else:
        playing = DDQNSettings(batch_size=1, replay_size=1, hidden=hidden)
        agent = DDQN(obs_size, context_size, outputs, playing)
    agent.load_policy(path)
    return agent
