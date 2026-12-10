"""Command line: ``python -m shoplearn {train, evaluate, compare}``.

Every expected failure (bad argument, bad checkpoint, settings that do not match) ends with a
one-line message on standard error, a non-zero exit code and no traceback, and never writes
``--out``. Argument errors exit with 2 (argparse's convention), other errors with 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence

import numpy as np

from lab08_core import compare_strategies, greedy_policy, run_value_iteration, score_policy
from shoplearn import GAMMA, checkpoint
from shoplearn.errors import SettingsMismatchError, ShoplearnError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings,
                                TrainState, new_session, run_days)


# ----------------------------------------------------------------------------- argument types

def _int_at_least(low: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"{value} is below the minimum {low}")
        return value
    return parse


def _float_where(ok: Callable[[float], bool], rule: str) -> Callable[[str], float]:
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if math.isnan(value) or not ok(value):
            raise argparse.ArgumentTypeError(f"{text} is not {rule}")
        return value
    return parse


ALPHA = _float_where(lambda x: 0.0 < x <= 1.0, "in (0, 1]")
HALF_LIFE = _float_where(lambda x: x > 0.0, "> 0 (inf is allowed)")
EPSILON = _float_where(lambda x: 0.0 <= x <= 1.0, "in [0, 1]")


# ----------------------------------------------------------------------------------- commands

def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that the assignment defines."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def _check_match(name: str, given: float | int | None, saved: float | int) -> None:
    if given is not None and given != saved:
        raise SettingsMismatchError(
            f"--{name} {given} does not match the checkpoint, which was trained with {saved}")


def cmd_train(args: argparse.Namespace) -> int:
    """Train for ``--days`` days, from scratch or from ``--resume``, and write ``--out``."""
    if args.resume is None:
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
        ts = new_session(settings)
    else:
        ts = checkpoint.load(args.resume)
        saved = ts.settings
        _check_match("fee", args.fee, saved.fee)
        _check_match("seed", args.seed, saved.seed)
        _check_match("alpha", args.alpha, saved.alpha)
        _check_match("half-life", args.half_life, saved.half_life)
        _check_match("epsilon", args.epsilon, saved.epsilon)
    run_days(ts, args.days)
    try:
        checkpoint.save(ts, args.out)
    except OSError as exc:
        raise ShoplearnError(f"cannot write {args.out}: {exc.strerror or exc}") from None
    print(f"trained {args.days} days ({ts.days_trained} in total), saved to {args.out}",
          file=sys.stderr)
    return 0


def evaluation(ts: TrainState) -> dict[str, object]:
    """The numbers ``evaluate`` prints, as a dict."""
    params = ts.settings.params
    policy = greedy_policy(ts.q, ts.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": ts.days_trained,
        "fee": ts.settings.fee,
        "seed": ts.settings.seed,
        "alpha": ts.settings.alpha,
        "half_life": "inf" if math.isinf(ts.settings.half_life) else ts.settings.half_life,
        "epsilon": ts.settings.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(ts.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Print one JSON object describing the checkpoint's greedy policy."""
    ts = checkpoint.load(args.file)
    print(json.dumps(evaluation(ts)))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """Run the three routes of Lab 07 and print one JSON object."""
    cmp = compare_strategies(
        Settings(fee=args.fee, seed=0).params, GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))
    return 0


# ------------------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    """The argument parser of the whole program."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lecture 11.1 shop, with checkpoints that resume exactly.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    train = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    train.add_argument("--fee", type=_int_at_least(0), required=True,
                       help="delivery fee (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=_int_at_least(1), required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=_int_at_least(0), required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    train.add_argument("--alpha", type=ALPHA, default=None,
                       help=f"first step size in (0, 1] (default {DEFAULT_ALPHA})")
    train.add_argument("--half-life", type=HALF_LIFE, default=None,
                       help=f"step-size half-life in visits, > 0, inf allowed "
                            f"(default {DEFAULT_HALF_LIFE:g})")
    train.add_argument("--epsilon", type=EPSILON, default=None,
                       help=f"exploration in [0, 1] (default {DEFAULT_EPSILON})")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    evaluate.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    evaluate.set_defaults(func=cmd_evaluate)

    compare = sub.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", type=_int_at_least(0), required=True,
                         help="delivery fee, integer >= 0")
    compare.add_argument("--days", type=_int_at_least(1), required=True,
                         help="days of experience for Q-learning, integer >= 1")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True,
                         help="number of seeds (0 .. K-1), K >= 2")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the exit code."""
    args = build_parser().parse_args(argv)  # exits with 2 and a message on bad arguments
    try:
        return args.func(args)
    except ShoplearnError as exc:
        print(f"python -m shoplearn {args.command}: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; nothing was written", file=sys.stderr)
        return 130