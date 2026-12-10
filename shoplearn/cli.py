"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Exit codes: 0 success, 1 a checkpoint or settings problem, 2 a bad command line (argparse).
Every failure prints one short line on standard error and no traceback, and ``--out`` is
written only after training has finished without error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence

from shoplearn import __version__
from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.evaluation import compare, evaluate
from shoplearn.training import Settings, new_training, train

PROG = "python -m shoplearn"


class UsageError(Exception):
    """Arguments that parse but do not fit together (e.g. a resume with other settings)."""


# --- argument types: each raises ArgumentTypeError, which argparse turns into "error: ..." ---

def _integer(text: str) -> int:
    try:
        return int(text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None


def _int_at_least(low: int):
    def parse(text: str) -> int:
        value = _integer(text)
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    parse.__name__ = f"integer >= {low}"
    return parse


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Train, resume, evaluate and compare a Q-learning shop manager.")
    parser.add_argument("--version", action="version", version=f"shoplearn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    t = sub.add_parser("train", help="train (or resume) and write a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days to train in this run, integer >= 1")
    t.add_argument("--seed", type=_int_at_least(0), required=True,
                   help="seed of the run, integer >= 0")
    t.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    t.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    t.add_argument("--alpha", type=_alpha, help="first step size in (0, 1] (default 0.5)")
    t.add_argument("--half-life", type=_half_life, dest="half_life",
                   help="step-size half-life in visits, > 0 or inf (default 50)")
    t.add_argument("--epsilon", type=_epsilon, help="exploration in [0, 1] (default 0.2)")

    e = sub.add_parser("evaluate", help="score a checkpoint; prints one JSON object")
    e.add_argument("file", metavar="FILE")

    c = sub.add_parser("compare", help="run the three Lab 07 routes; prints one JSON object")
    c.add_argument("--fee", type=_int_at_least(0), required=True)
    c.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days of experience for Q-learning")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, dest="n_seeds",
                   help="number of seeds (0 .. K-1), K >= 2")
    return parser


def _resolve_settings(args: argparse.Namespace):
    """Settings and starting state for ``train``: fresh, or loaded and checked against args."""
    if args.resume is None:
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=0.5 if args.alpha is None else args.alpha,
            half_life=50.0 if args.half_life is None else args.half_life,
            epsilon=0.2 if args.epsilon is None else args.epsilon)
        return new_training(settings)
    state = load(args.resume)
    saved = state.settings
    mismatches = [
        f"--{name.replace('_', '-')} {given} (checkpoint has {kept})"
        for name, given, kept in (
            ("fee", args.fee, saved.fee), ("seed", args.seed, saved.seed),
            ("alpha", args.alpha, saved.alpha), ("half_life", args.half_life, saved.half_life),
            ("epsilon", args.epsilon, saved.epsilon))
        if given is not None and given != kept
    ]
    if mismatches:
        raise UsageError("resume settings do not match the checkpoint: " + "; ".join(mismatches))
    return state


def _cmd_train(args: argparse.Namespace) -> int:
    state = train(_resolve_settings(args), args.days)
    try:
        save(state, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out}: {exc.strerror or exc}") from None
    print(f"trained {args.days} days (total {state.days_trained}); wrote {args.out}",
          file=sys.stderr)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(evaluate(load(args.file))))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    print(json.dumps(compare(args.fee, args.days, args.n_seeds)))
    return 0


COMMANDS = {"train": _cmd_train, "evaluate": _cmd_evaluate, "compare": _cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the exit code."""
    args = build_parser().parse_args(argv)  # exits with code 2 and a message on bad input
    try:
        return COMMANDS[args.command](args)
    except (CheckpointError, UsageError) as exc:
        print(f"{PROG} {args.command}: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{PROG} {args.command}: interrupted; nothing written", file=sys.stderr)
        return 130
    except Exception as exc:  # a bug: still no traceback for the user, unless asked for
        if os.environ.get("SHOPLEARN_DEBUG"):
            raise
        print(f"{PROG} {args.command}: internal error: {type(exc).__name__}: {exc} "
              "(set SHOPLEARN_DEBUG=1 for a traceback)", file=sys.stderr)
        return 3
