"""Watch a solver play one game, turn by turn (good for the demo).

    python solve.py crane                       entropy solver, English, uniform prior
    python solve.py ecole --lang fr             French
    python solve.py crane --solver heuristic    the greedy baseline
    python solve.py crane --prior freq          frequency prior (freq or logfreq)
    python solve.py                             a random answer

For each turn it prints the guess, the colours, how many answers are still
possible, and (entropy solver) the expected information of the guess and the
most likely answers.
"""

import argparse
import random

import numpy as np

from experiments import load_data, make_solver
from wordle.entropy import EntropySolver
from wordle.feedback import pattern_to_str
from wordle.game import WordleGame
from wordle.words import normalize


def show_candidates(solver, top=5):
    """The most probable remaining answers, e.g. 'grate 40% | crate 30% | ...'."""
    idx = np.flatnonzero(solver.alive)
    best = idx[np.argsort(-solver.probs[idx])][:top]
    return " | ".join(f"{solver.answers[j]} {100 * solver.probs[j]:.0f}%" for j in best)


def main():
    parser = argparse.ArgumentParser(description="Watch a solver play one game.")
    parser.add_argument("answer", nargs="?", help="the hidden word (random if left out)")
    parser.add_argument("--lang", choices=["en", "fr"], default="en")
    parser.add_argument("--solver", choices=["entropy", "heuristic"], default="entropy")
    parser.add_argument("--prior", choices=["uniform", "freq", "logfreq"], default="uniform")
    args = parser.parse_args()

    data = load_data(args.lang)
    answer = normalize(args.answer) if args.answer else random.choice(data["answers"])
    if answer not in data["answers"]:
        parser.error(f"{answer!r} is not in the {args.lang} answer list")

    every = list(range(len(data["answers"])))
    solver = make_solver(args.solver, data, every, args.prior)
    game = WordleGame(answer, data["allowed"])
    is_entropy = isinstance(solver, EntropySolver)
    setup = f"{args.solver} solver, {args.lang}"
    if is_entropy:
        setup += f", {args.prior} prior"
    print(f"Answer: {answer.upper()}  |  {setup}\n")

    while not game.is_over():
        remaining = (int(solver.alive.sum()) if is_entropy else len(solver.candidates))
        guess = solver.next_guess()
        line = f"Turn {len(game.history) + 1}: {remaining:>5} possible  ->  {guess.upper()}"
        if is_entropy and remaining > 2:
            bits = solver.expected_information()[solver.guess_index[guess]]
            line += f"  (expected info {bits:.2f} bits)"
        pattern = game.guess(guess)
        solver.update(guess, pattern)
        print(f"{line}  {pattern_to_str(pattern)}")
        if is_entropy and not game.is_won():
            print(f"          most likely now: {show_candidates(solver)}")

    result = f"solved in {len(game.history)}" if game.is_won() else "FAILED"
    print(f"\n{answer.upper()}: {result}")


if __name__ == "__main__":
    main()
