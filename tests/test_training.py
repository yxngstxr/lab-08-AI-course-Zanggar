"""The part that remembers: training equals run_q_learning, and resuming changes nothing."""

import numpy as np
import pytest

import lab08_core
from shoplearn import GAMMA, checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, new_session, run_days


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table lab08_core.run_q_learning ends with (it is captured from inside the update)."""
    box = {}

    def spying_update(q, *rest):
        box["q"] = q
        q_update(q, *rest)

    lab08_core.run_q_learning(settings.params, GAMMA, days, settings.seed, epsilon_greedy,
                              spying_update, settings.alpha, settings.half_life,
                              settings.epsilon)
    return box["q"]


def trained(settings: Settings, days: int) -> np.ndarray:
    ts = new_session(settings)
    run_days(ts, days)
    return ts.q


SETTINGS = [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=3),
    Settings(fee=400, seed=11, alpha=0.3, half_life=float("inf"), epsilon=0.1),
    Settings(fee=50, seed=7, alpha=1.0, half_life=5.0, epsilon=1.0),
    Settings(fee=100, seed=1, epsilon=0.0),
]


@pytest.mark.parametrize("settings", SETTINGS, ids=str)
def test_fresh_training_equals_run_q_learning(settings):
    assert np.array_equal(trained(settings, 1234), reference_q(settings, 1234))


# Splits on, just before and just after the 100-day episode boundary, and inside an episode.
SPLITS = [(1, 1), (1, 299), (99, 1), (99, 101), (100, 100), (100, 1), (101, 199), (150, 250),
          (250, 150), (299, 1)]


@pytest.mark.parametrize("first,second", SPLITS)
def test_resume_through_a_file_is_bit_identical(tmp_path, first, second):
    settings = Settings(fee=200, seed=5)
    ts = new_session(settings)
    run_days(ts, first)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(ts, path)
    del ts  # nothing survives but the file

    resumed = checkpoint.load(path)
    run_days(resumed, second)
    straight = new_session(settings)
    run_days(straight, first + second)

    assert resumed.days_trained == first + second
    assert np.array_equal(resumed.q, straight.q)
    assert np.array_equal(resumed.visits, straight.visits)
    assert resumed.state == straight.state
    assert resumed.env.get_state() == straight.env.get_state()
    assert resumed.agent_rng.bit_generator.state == straight.agent_rng.bit_generator.state


def test_many_short_sessions_equal_one_long_one(tmp_path):
    settings = Settings(fee=300, seed=2, half_life=float("inf"))
    path = str(tmp_path / "run.ckpt")
    ts = new_session(settings)
    run_days(ts, 37)
    checkpoint.save(ts, path)
    for days in (63, 1, 99, 100, 200):
        ts = checkpoint.load(path)
        run_days(ts, days)
        checkpoint.save(ts, path)
    final = checkpoint.load(path)
    assert final.days_trained == 500
    assert np.array_equal(final.q, reference_q(settings, 500))


def test_resume_does_not_replay_old_days(monkeypatch, tmp_path):
    """Resuming B days must take B steps of the shop, not A + B."""
    settings = Settings(fee=100, seed=0)
    ts = new_session(settings)
    run_days(ts, 300)
    path = str(tmp_path / "run.ckpt")
    checkpoint.save(ts, path)

    steps = {"n": 0}
    real_step = lab08_core.InventoryEnv.step

    def counting_step(self, action):
        steps["n"] += 1
        return real_step(self, action)

    monkeypatch.setattr(lab08_core.InventoryEnv, "step", counting_step)
    resumed = checkpoint.load(path)
    run_days(resumed, 20)
    assert steps["n"] == 20


def test_same_settings_give_same_table_twice():
    settings = Settings(fee=150, seed=9)
    assert np.array_equal(trained(settings, 700), trained(settings, 700))


def test_different_seeds_give_different_tables():
    assert not np.array_equal(trained(Settings(fee=0, seed=0), 500),
                              trained(Settings(fee=0, seed=1), 500))


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 0, "seed": 0, "alpha": 0.0},
    {"fee": 0, "seed": 0, "alpha": 1.5}, {"fee": 0, "seed": 0, "half_life": 0.0},
    {"fee": 0, "seed": 0, "half_life": float("nan")}, {"fee": 0, "seed": 0, "epsilon": -0.1},
])
def test_settings_reject_values_outside_the_allowed_range(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)