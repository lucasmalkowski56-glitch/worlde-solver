"""Run every experiment from the report and save the results in results/.

Experiments
    main        every solver on the full English and French lists
                (heuristic; entropy with a uniform, frequency or log-frequency prior)
    tiebreak    entropy solver without the "prefer a possible answer" tie-break
    equal_size  the larger language on random subsets the size of the smaller one,
                so the language comparison is not just a comparison of list sizes

Output
    results/summary.csv  one row per configuration (averages, failures, distribution...)
    results/games.csv    one row per game (how many guesses each answer took)
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np

from wordle.entropy import EntropySolver, load_pattern_matrix
from wordle.evaluate import evaluate
from wordle.heuristic import HeuristicSolver
from wordle.words import load_language, load_prior

# --------------- constants -------------------
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR = Path(__file__).resolve().parent / "data"
#----------------- folder paths ---------------
LANGUAGES = ["en", "fr"]
PRIORS = ["uniform", "freq", "logfreq"]
N_SUBSETS = 5
MAX_GUESSES = 6
FAIL_SCORE = MAX_GUESSES + 1  # a failed game counts as 7 guesses in the "with failures" average


def make_prior(kind, freq):
    """Prior weights for the entropy solver.

    uniform: every answer equally likely (None).
    freq:    raw word frequency, so common words dominate.
    logfreq: Zipf scale, log10(frequency per billion words), floored at 1, a
             gentler version where common words are favoured but rare ones still count.
    """
    if kind == "uniform":
        return None
    freq = np.asarray(freq, dtype=float)
    if kind == "freq":
        return freq
    if kind == "logfreq":
        return np.maximum(np.log10(freq * 1e9), 1.0)
    raise ValueError(f"unknown prior: {kind}")


def load_data(lang):
    """Word lists, raw frequencies and the pattern table for one language."""
    answers, allowed = load_language(lang)
    freq = np.array(load_prior(lang, answers))
    patterns = load_pattern_matrix(allowed, answers, DATA_DIR / lang / "patterns.npy")
    return {"answers": answers, "allowed": allowed, "freq": freq, "patterns": patterns}


def make_solver(name, data, idx, prior="uniform", prefer_answers=True):
    """Build a solver that only knows the answers at positions idx."""
    # the answer words at those positions
    answers = [data["answers"][i] for i in idx]
    # run the heiristic solver if specified
    if name == "heuristic":
        return HeuristicSolver(answers, data["allowed"])
    return EntropySolver(answers, data["allowed"],
                         prior=make_prior(prior, data["freq"][idx]),
                         patterns=data["patterns"][:, idx],
                         prefer_answers=prefer_answers)


def summarize(res, answers, freq):
    """The numbers for one configuration (one row of summary.csv)."""
    # get the guesses per game
    guess_list = []
    for w in answers: 
        score = res.guesses_per_word[w]
        if not score:
            score = FAIL_SCORE
        guess_list.append(score)
    guesses = np.array(guess_list, dtype=float)
    # Scale the frequencies so theu sum to 1
    weights = freq / freq.sum()
    # get the amount games per amount of guesses
    dist = res.distribution(MAX_GUESSES)
    row = {
        "n_answers": len(answers),
        "solved_pct": round(100 * len(res.solved) / len(answers), 2),
        "failures": len(res.failures),
        "avg_solved": round(res.average_guesses, 4), # failures left out
        "avg_with_fail7": round(guesses.mean(), 4), # failures count as 7
        # expected guesses if answers were drawn by word frequency, like real puzzles
        "avg_freq_weighted": round(float(weights @ guesses), 4),
        "ms_per_guess": round(res.seconds_per_guess * 1000, 3),
    }
    row.update({f"in_{k}": dist[k] for k in range(1, MAX_GUESSES + 1)})
    return row


def run(config, data, idx, summary_rows, game_rows):
    """Evaluate one configuration and record its results."""
    #build the solver 
    answers = [data["answers"][i] for i in idx]
    solver = make_solver(config["solver"], data, idx, config["prior"], config["prefer_answers"])

    #play every and time the run
    start = time.perf_counter()
    res = evaluate(solver, answers, data["allowed"], MAX_GUESSES)
    seconds = time.perf_counter() - start

    # reset the solver to get its first guess
    solver.reset()
    opening = solver.next_guess()
    # one row = the configurations settings + its opening word + its numbers
    row = {**config, "opening": opening, **summarize(res, answers, data["freq"][idx])}
    summary_rows.append(row)
    #one row per game
    for w in answers:
        game_rows.append({**config, "answer": w, "guesses": res.guesses_per_word[w] or "",
                          "solved": res.guesses_per_word[w] is not None})

    print(f"  {config['experiment']:<10} {config['lang']} {config['solver']:<9} "
          f"{config['prior']:<8} subset={config['subset']:<3} avg={row['avg_solved']:.3f} "
          f"fails={row['failures']:<3} open={opening} ({seconds:.0f}s)")


def config(experiment, lang, solver, prior="uniform", prefer_answers=True, subset="all"):
    #put the settings into a dictionary 
    return {"experiment": experiment, "lang": lang, "solver": solver, "prior": prior,
            "prefer_answers": prefer_answers, "subset": subset}


def write_csv(path, rows):
    """ Save a list of dictionaries """
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    # read commond-line options
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="only 100 answers per configuration")
    args = parser.parse_args()

    print("Loading data (the first run builds the pattern tables, about 1 minute)...")
    #load both laguages
    data = {lang: load_data(lang) for lang in LANGUAGES}
    limit = 100 if args.quick else None
    summary_rows, game_rows = [], []

    # helper to. get all answer positions in a language
    def every(lang):
        return list(range(len(data[lang]["answers"])))[:limit]

    # experiment 1: per language, try heuristic one, then entropy solver with each prior
    print("Main experiment: all solvers on the full lists")
    for lang in LANGUAGES:
        run(config("main", lang, "heuristic", "none"), data[lang], every(lang), summary_rows, game_rows)
        for prior in PRIORS:
            run(config("main", lang, "entropy", prior), data[lang], every(lang),
                summary_rows, game_rows)

    #experiment 2: try the entropy solver with no tie-break rule
    print("Tie-break removed")
    for lang in LANGUAGES:
        run(config("tiebreak", lang, "entropy", prefer_answers=False), data[lang], every(lang),
            summary_rows, game_rows)

    # experiment 3: equal size
    print("Equal-size subsets")
    #get the size of the smallest list
    size = min(len(data[lang]["answers"]) for lang in LANGUAGES)
    if args.quick:
        size = min(size, limit)
    for lang in LANGUAGES:
        n = len(data[lang]["answers"])
        if n <= size:
            continue  # the smaller language already has this size in the main experiment
        # use fixed seeds for reproducibility
        for seed in range(N_SUBSETS):
            # pick random english answer position
            idx = sorted(random.Random(seed).sample(range(n), size))
            #run both solvers
            for solver in ("heuristic", "entropy"):
                run(config("equal_size", lang, solver, "none" if solver == "heuristic" else "uniform", subset=seed), data[lang], idx,
                    summary_rows, game_rows)
    # save results
    write_csv(RESULTS_DIR / "summary.csv", summary_rows)
    write_csv(RESULTS_DIR / "games.csv", game_rows)
    print(f"Saved {len(summary_rows)} configurations to {RESULTS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
