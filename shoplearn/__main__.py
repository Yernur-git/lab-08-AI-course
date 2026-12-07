"""Command-line entry point: python -m shoplearn."""

import argparse
import json
import math
import sys

from lab08_core import ShopParams, compare_strategies
from .checkpoint import load_checkpoint, save_checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, evaluate, new_state, train


def integer_at_least(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError('must be an integer') from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f'must be >= {minimum}')
        return value
    return parse


def alpha_value(text):
    value = float(text)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise argparse.ArgumentTypeError('must be in (0, 1]')
    return value


def epsilon_value(text):
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('must be in [0, 1]')
    return value


def half_life_value(text):
    value = float(text)
    if math.isnan(value) or value <= 0:
        raise argparse.ArgumentTypeError('must be > 0; inf is allowed')
    return value


def parser():
    root = argparse.ArgumentParser(prog='shoplearn', description='Train and compare shop policies.')
    commands = root.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train', help='learn more days and save a checkpoint')
    training.add_argument('--fee', type=integer_at_least(0), required=True)
    training.add_argument('--days', type=integer_at_least(1), required=True)
    training.add_argument('--seed', type=integer_at_least(0), required=True)
    training.add_argument('--out', required=True)
    training.add_argument('--resume')
    # None distinguishes an omitted setting from an explicit override on resume.
    training.add_argument('--alpha', type=alpha_value)
    training.add_argument('--half-life', type=half_life_value)
    training.add_argument('--epsilon', type=epsilon_value)
    evaluation = commands.add_parser('evaluate', help='print exact scores as JSON')
    evaluation.add_argument('file')
    comparison = commands.add_parser('compare', help='compare all three routes as JSON')
    comparison.add_argument('--fee', type=integer_at_least(0), required=True)
    comparison.add_argument('--days', type=integer_at_least(1), required=True)
    comparison.add_argument('--n-seeds', type=integer_at_least(2), required=True)
    return root


def run(args):
    if args.command == 'train':
        if args.resume:
            state = load_checkpoint(args.resume)
            for name in ('fee', 'seed', 'alpha', 'half_life', 'epsilon'):
                requested = getattr(args, name)
                if requested is not None and requested != getattr(state, name):
                    raise ValueError(f"--{name.replace('_', '-')} does not match checkpoint")
        else:
            state = new_state(args.fee, args.seed,
                              .5 if args.alpha is None else args.alpha,
                              50.0 if args.half_life is None else args.half_life,
                              .2 if args.epsilon is None else args.epsilon)
        train(state, args.days)
        save_checkpoint(state, args.out)
        return {'days_trained': state.days_trained, 'checkpoint': args.out}
    if args.command == 'evaluate':
        return evaluate(load_checkpoint(args.file))
    comparison = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    return {'fee': args.fee, 'days': args.days, 'n_seeds': args.n_seeds,
            'optimum': comparison.optimum, 'routes': comparison.rows()}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError, RecursionError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
