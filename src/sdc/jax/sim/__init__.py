"""`sdc.sim` in JAX: the same modules (track, physics, collision, lidar, env) on whole arrays.

It covers what the trainers use: closed tracks, the "sim" observation, grip or drift,
low-grip patches and obstacles (people walking across too). Delays, randomisation and the
hardware observation stay with the NumPy env for now (`JaxEnv` refuses them).
"""

from .env import JaxEnv, Step
from .physics import Cars

__all__ = ["Cars", "JaxEnv", "Step"]
