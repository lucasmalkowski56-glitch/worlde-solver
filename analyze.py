"""Turn results/*.csv into the report's figures and tables"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
# turn code into labels
LANG_NAME = {"en": "English", "fr": "French"}
SOLVER_NAME = {"heuristic": "Heuristic baseline", "entropy": "Entropy (Bayesian)"}

COLORS = {"heuristic": "#f47230", "entropy": "#257de0", "en": "#257de0", "fr": "#f47230"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


# ---------- loading ----------

def read_csv(name):
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **match):
    """Rows whose columns equal every keyword given, e.g. pick(rows, lang="en")."""
    return [r for r in rows if all(r[k] == str(v) for k, v in match.items())]


def num(row, key):
    return float(row[key])


# ---------- figures ----------

def style(ax):
    ax.spines[["top", "right"]].set_visible(False) #remove borders
    ax.spines[["left", "bottom"]].set_color(MUTED) # grey axes 
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8) #edit the horizontal grid lines
    ax.set_axisbelow(True)


def fig_distribution(summary):
    """Share of games solved in 1..6 guesses (and failed), per language and solver."""
    # one figure with 2 panels side by side
    buckets = ["1", "2", "3", "4", "5", "6", "Fail"] 
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)

    #one panel per image
    for ax, lang in zip(axes, ["en", "fr"]):
        #one set of bars per solver
        for k, solver in enumerate(["heuristic", "entropy"]):
            # get result
            prior = "none" if solver == "heuristic" else "uniform"
            row = pick(summary, experiment="main", lang=lang, solver=solver, prior=prior)[0]
            # turn counts for all the guesses into percentages
            n = num(row, "n_answers")
            counts = [num(row, f"in_{i}") for i in range(1, 7)] + [num(row, "failures")]
            share = [100 * c / n for c in counts]

            x = [i + (k - 0.5) * 0.38 for i in range(len(buckets))]
            ax.bar(x, share, width=0.36, color=COLORS[solver], label=SOLVER_NAME[solver],
                   edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(buckets)), buckets)
        ax.set_title(f"{LANG_NAME[lang]} ({int(n)} answers)", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Guesses needed", fontsize=9, color=MUTED)
        style(ax)
    axes[0].set_ylabel("% of games", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "guess_distribution.png", dpi=200)
    plt.close(fig)


def language_comparison(summary):
    """Mean (and min-max over subsets) average guesses per language at equal list size."""
    langs = {r["lang"] for r in pick(summary, experiment="equal_size")}
    out = {}
    for lang in ["en", "fr"]:
        for solver in ["heuristic", "entropy"]:
            prior = "none" if solver == "heuristic" else "uniform"
            if lang in langs:   # this language was subsampled
                vals = [num(r, "avg_with_fail7")
                        for r in pick(summary, experiment="equal_size", lang=lang, solver=solver)]
            else:               # the smaller language, used whole
                vals = [num(pick(summary, experiment="main", lang=lang, solver=solver,
                                 prior=prior)[0], "avg_with_fail7")]
            out[(lang, solver)] = vals
    return out


def fig_language(comparison, size):
    """Average guesses per solver, English vs French, at the same number of answers."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    
    for k, lang in enumerate(["en", "fr"]):
        for i, solver in enumerate(["heuristic", "entropy"]):
            vals = comparison[(lang, solver)]
            # get the average over the subsets 
            mid = statistics.mean(vals)
            x = i + (k - 0.5) * 0.25
            if len(vals) > 1:
                ax.errorbar(x, mid, yerr=[[mid - min(vals)], [max(vals) - mid]], fmt="none",
                            ecolor=COLORS[lang], elinewidth=1.5, capsize=4)
            ax.plot(x, mid, "o", ms=8, color=COLORS[lang], markeredgecolor="white",
                    label=LANG_NAME[lang] if i == 0 else None)
            ax.annotate(f"{mid:.2f}", (x, mid), xytext=(9, -3), textcoords="offset points",
                        fontsize=8, color=TEXT)
    ax.set_xticks([0, 1], [SOLVER_NAME["heuristic"], SOLVER_NAME["entropy"]])
    ax.set_xlim(-0.5, 1.6)
    ax.set_ylabel("Average guesses (fail = 7)", fontsize=9, color=MUTED)
    ax.set_title(f"Equal list size ({size} answers); whiskers = range over 5 random subsets",
                 fontsize=9, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "language_comparison.png", dpi=200)
    plt.close(fig)


# ---------- tables ----------

def md_table(headers, rows):
    """Build a Markdown table"""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def table_main(summary):
    """Loops over the 8 main rows and gives one table with every solver, prior and language"""
    rows = []
    for r in pick(summary, experiment="main"):
        rows.append([LANG_NAME[r["lang"]], SOLVER_NAME[r["solver"]], r["prior"], r["opening"].upper(),
                     r["n_answers"], f"{num(r, 'solved_pct'):.1f}%", f"{num(r, 'avg_solved'):.3f}",
                     f"{num(r, 'avg_with_fail7'):.3f}", f"{num(r, 'avg_freq_weighted'):.3f}",
                     f"{num(r, 'ms_per_guess'):.1f}"])
    return md_table(["Language", "Solver", "Prior", "Opening", "Answers", "Solved",
                     "Avg (solved)", "Avg (fail=7)", "Avg (freq-weighted)", "ms/guess"], rows)


def table_tiebreak(summary):
    """Shows the results with tie-break and without the tie-break"""
    rows = []
    for lang in ["en", "fr"]:
        on = pick(summary, experiment="main", lang=lang, solver="entropy", prior="uniform")[0]
        off = pick(summary, experiment="tiebreak", lang=lang)[0]
        rows.append([LANG_NAME[lang], f"{num(on, 'avg_with_fail7'):.3f}", f"{num(off, 'avg_with_fail7'):.3f}",
                     f"{num(off, 'avg_with_fail7') - num(on, 'avg_with_fail7'):+.3f}"])
    return md_table(["Language", "With tie-break", "Without", "Difference"], rows)


def table_language(comparison):
    """
    Show, per solver, the engilsh mean with its min-max range, the french value, 
    and the french minus the english
    """
    rows = []
    for solver in ["heuristic", "entropy"]:
        en, fr = comparison[("en", solver)], comparison[("fr", solver)]
        rows.append([SOLVER_NAME[solver], f"{statistics.mean(en):.3f} ({min(en):.3f}-{max(en):.3f})",
                     f"{statistics.mean(fr):.3f}", f"{statistics.mean(fr) - statistics.mean(en):+.3f}"])
    return md_table(["Solver", "English (mean, range)", "French", "French - English"], rows)


def table_hardest(games, lang, solver, prior, worst_levels=2, examples=12):
    """The hardest answers: how many games failed or needed 5-6 guesses, with examples."""
    # group words by hows many guesses they took
    rows = pick(games, experiment="main", lang=lang, solver=solver, prior=prior)
    by_cost = defaultdict(list)
    for r in rows:
        by_cost[r["guesses"] or "failed"].append(r["answer"].upper())
    levels = [lvl for lvl in ["failed", "6", "5"] if by_cost[lvl]][:worst_levels]
    table = [[lvl, len(by_cost[lvl]), ", ".join(sorted(by_cost[lvl])[:examples])
              + (", ..." if len(by_cost[lvl]) > examples else "")] for lvl in levels]
    return md_table(["Guesses", "Words", "Examples"], table)


def main():
    #load both files
    summary, games = read_csv("summary.csv"), read_csv("games.csv")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    #draw both files
    fig_distribution(summary)
    comparison = language_comparison(summary)
    size = pick(summary, experiment="equal_size")[0]["n_answers"]
    fig_language(comparison, size)

    parts = ["# Results tables (generated by analyze.py)",
             "## Main results", table_main(summary),
             f"## English vs French at equal size ({size} answers)", table_language(comparison),
             "## Tie-break ablation (average guesses, fail = 7)", table_tiebreak(summary)]
    for lang in ["en", "fr"]:
        parts += [f"## Hardest words: {LANG_NAME[lang]}, heuristic",
                  table_hardest(games, lang, "heuristic", "none"),
                  f"## Hardest words: {LANG_NAME[lang]}, entropy (uniform prior)",
                  table_hardest(games, lang, "entropy", "uniform")]
    (RESULTS_DIR / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {FIG_DIR}/ and {RESULTS_DIR / 'tables.md'}")


if __name__ == "__main__":
    main()
