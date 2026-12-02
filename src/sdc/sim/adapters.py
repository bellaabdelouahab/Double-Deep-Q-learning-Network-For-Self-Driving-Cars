"""Standard interfaces around BatchedEnv: Gymnasium (one car) and a Stable-Baselines3 VecEnv.

Both feed the agent the observation and the context joined into one vector.
"""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np

from sdc.geometry import Array
from sdc.sim.env import DISCRETE_ACTIONS, OBS_LIMIT, BatchedEnv, End


def observation_space(env: BatchedEnv) -> gym.spaces.Box:
    size = env.obs_size + env.context_size
    return gym.spaces.Box(-OBS_LIMIT, OBS_LIMIT, shape=(size,), dtype=np.float32)


def action_space(kind: Literal["continuous", "discrete"]) -> gym.Space[Any]:
    if kind == "discrete":
        return gym.spaces.Discrete(len(DISCRETE_ACTIONS))
    return gym.spaces.Box(
        low=np.array([-1.0, -1.0, 0.0], dtype=np.float32),
        high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )


def to_controls(actions: Any, kind: Literal["continuous", "discrete"], n: int) -> Array:
    if kind == "discrete":
        return DISCRETE_ACTIONS[np.asarray(actions, dtype=np.int64).reshape(n)]
    return np.asarray(actions, dtype=np.float64).reshape(n, 3)


class GymEnv(gym.Env[np.ndarray, Any]):
    """One car, the standard Gymnasium way. Build the BatchedEnv with `cars=1`."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(
        self, env: BatchedEnv, actions: Literal["continuous", "discrete"] = "continuous"
    ) -> None:
        if env.n != 1:
            raise ValueError("GymEnv drives a single car, build the BatchedEnv with cars=1")
        self.env = env
        self.kind = actions
        self.observation_space = observation_space(env)
        self.action_space = action_space(actions)

    def _join(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs[0], self.env.context[0]]).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return self._join(self.env.reset(seed=seed)), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        out = self.env.step(to_controls(action, self.kind, 1))
        done = bool(out.terminated[0] or out.truncated[0])
        obs = out.final_obs if done else out.obs
        info = {"terms": out.terms[0], "end": End(int(out.end[0])).name.lower()}
        return (
            self._join(obs),
            float(out.reward[0]),
            bool(out.terminated[0]),
            bool(out.truncated[0]),
            info,
        )


def make_sb3_vec_env(
    env: BatchedEnv, actions: Literal["continuous", "discrete"] = "continuous"
) -> Any:
    """Wrap the env as a Stable-Baselines3 VecEnv (SB3 is only needed for reference runs)."""
    from stable_baselines3.common.vec_env import VecEnv

    class BatchedVecEnv(VecEnv):  # type: ignore[misc]
        render_mode = None

        def __init__(self) -> None:
            super().__init__(env.n, observation_space(env), action_space(actions))
            self._actions: Any = None

        def _join(self, obs: np.ndarray) -> np.ndarray:
            return np.hstack([obs, env.context]).astype(np.float32)

        def reset(self) -> np.ndarray:
            return self._join(env.reset(seed=self._seeds[0] if self._seeds[0] else None))

        def step_async(self, a: Any) -> None:
            self._actions = to_controls(a, actions, env.n)

        def step_wait(self) -> tuple[np.ndarray, Array, np.ndarray, list[dict[str, Any]]]:
            out = env.step(self._actions)
            done = out.terminated | out.truncated
            final = self._join(out.final_obs)
            infos: list[dict[str, Any]] = []
            for i in range(env.n):
                info: dict[str, Any] = {"end": End(int(out.end[i])).name.lower()}
                if done[i]:
                    info["terminal_observation"] = final[i]
                    info["TimeLimit.truncated"] = bool(out.truncated[i])
                infos.append(info)
            return self._join(out.obs), out.reward.astype(np.float32), done, infos

        def close(self) -> None:
            pass

        def get_attr(self, name: str, indices: Any = None) -> list[Any]:
            return [getattr(env, name)] * len(self._indices(indices))

        def set_attr(self, name: str, value: Any, indices: Any = None) -> None:
            setattr(env, name, value)

        def env_method(self, name: str, *args: Any, indices: Any = None, **kw: Any) -> list[Any]:
            return [getattr(env, name)(*args, **kw)]

        def env_is_wrapped(self, wrapper: Any, indices: Any = None) -> list[bool]:
            return [False] * len(self._indices(indices))

        def _indices(self, indices: Any) -> list[int]:
            if indices is None:
                return list(range(env.n))
            return [indices] if isinstance(indices, int) else list(indices)

    return BatchedVecEnv()
