"""The Q-learning loop of ``lab08_core.run_q_learning``, split so that it can stop and resume.

``run_q_learning`` does three things: it sets up (seeds, empty table, reset shop), it runs a
number of days, and it scores the result. Here the set-up is ``new_session`` and the days are
``run_days``. Everything the next day depends on lives in ``TrainState``, so

    run_days(new_session(...), A + B)

and

    s = new_session(...); run_days(s, A); <save s, load it in a new process>; run_days(s, B)

perform exactly the same floating-point operations in the same order and give the same table,
bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Fixed for the whole life of a checkpoint."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject values outside the ranges of the assignment."""
        if isinstance(self.fee, bool) or not isinstance(self.fee, int) or self.fee < 0:
            raise ValueError(f"fee must be an integer >= 0, got {self.fee!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or not self.half_life > 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    @property
    def params(self) -> ShopParams:
        """The shop these settings train on."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainState:
    """Everything the next training day depends on.

    Attributes:
        settings: The fixed settings of the run.
        q: The action-value table, shape (11, 11), -inf on orders that do not fit.
        visits: How many times each (state, action) pair has been updated (sets the step size).
        env: The shop, with its own demand generator, stock and day within the episode.
        agent_rng: The agent's exploration generator.
        state: The stock the agent sees this morning.
        days_trained: Days trained over all sessions.
    """

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator
    state: int
    days_trained: int

    @property
    def mask(self) -> np.ndarray:
        """Legal orders, (states, actions)."""
        return legal_mask(self.settings.params)


def new_session(settings: Settings) -> TrainState:
    """The state ``run_q_learning`` has just before its loop, for the same settings."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    state, _ = env.reset(seed=env_seed)
    return TrainState(settings, q, visits, env, agent_rng, int(state), 0)


def run_days(ts: TrainState, n_days: int) -> None:
    """Train for ``n_days`` more days, in place. The body is the loop of ``run_q_learning``."""
    if n_days < 0:
        raise ValueError("n_days must not be negative")
    s = ts.settings
    mask = ts.mask
    q, visits, env, rng = ts.q, ts.visits, ts.env, ts.agent_rng
    state = ts.state
    for _ in range(n_days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    ts.state = int(state)
    ts.days_trained += n_days