# Wordle solver: English vs French

COMP 3106 (Intro to AI) project. We build Wordle-solving agents and compare how
well they play in **English and French**.

- **Heuristic baseline** (heuristic search): a greedy agent that guesses the
  possible answer whose letters are most common among the remaining answers.
- **Bayesian information-gain solver** (Bayes + entropy): keeps a probability
  distribution over the possible answers, updates it with Bayes' rule after every
  guess, and picks the guess with the highest expected information (entropy of
  its feedback).
- Both share a **rule-based filter** and a common Wordle environment.

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

| Command | What it does |
| `python -m pytest -v` | Run all the tests |
| `python play.py` / `python play.py fr` | Play Wordle yourself in English / French |
| `python solve.py crane` | Watch the entropy solver play one game, turn by turn |
| `python solve.py ecole --lang fr --prior freq` | Same, in French with a frequency prior |
| `python solve.py catch --solver heuristic` | Watch the heuristic baseline |
| `python experiments.py` | Run every experiment, save `results/*.csv` (about 10 min) |
| `python experiments.py --quick` | Same on 100 answers, to check everything works (about 30 s) |
| `python analyze.py` | Make the report figures and tables from the results |
| `python compare.py` | Quick heuristic-vs-entropy comparison in English |

The first run that needs a solver builds a pattern table for each language
(`data/<lang>/patterns.npy`, about 1 minute for English). It is cached and
ignored by Git.

## Experiments

`experiments.py` plays one game for every answer in the list and records how
many guesses each took.

| Experiment | Question |
| `main` | Heuristic vs entropy solver, and uniform vs frequency vs log-frequency prior, on the full English and French lists |
| `tiebreak` | Does preferring guesses that could be the answer (on ties) help? |
| `equal_size` | Is French harder than English once both lists have the same number of answers? (5 random English subsets the size of the French list) |

Metrics: % solved within 6 guesses, average guesses (solved games only, and with
a failure counted as 7), a frequency-weighted average (as if answers were drawn
by word frequency, like real puzzles), the full 1-6 distribution, and time per
guess. `analyze.py` writes `results/figures/*.png` and `results/tables.md`.

## Project structure

```
wordle/
  feedback.py    colour feedback for a guess (two-pass, handles repeated letters)
  game.py        WordleGame: one game, 6 guesses, validates words
  words.py       loading word lists and priors, accent removal
  filter.py      rule-based filter: feedback -> constraints -> remaining candidates
  heuristic.py   greedy letter-frequency baseline
  entropy.py     Bayesian information-gain solver
  evaluate.py    plays a solver against every answer and collects metrics
scripts/
  build_data.py  builds the French lists and the priors (only needed to rebuild data/)
tests/           pytest tests for every module
data/
  en/            English answers, allowed guesses, word frequencies
  fr/            French answers, allowed guesses, word frequencies
results/         experiment output (CSV, figures, tables)
```

## Data sources

- **English word lists:** the New York Times Wordle lists (2,309 answers,
  10,638 extra allowed guesses), from Laurent Lessard's
  [wordlesolver](https://github.com/LaurentLessard/wordlesolver) repository,
  reformatted to one word per line.
- **French word lists:** built from Lexique 3.83 (New et al., 2004) with
  `scripts/build_data.py`: 5-letter forms with accents removed; answers exclude
  plurals, rare words (Zipf < 3) and proper nouns. Lexique is distributed under
  CC BY-SA 4.0.
- **Word frequencies (priors):** [wordfreq](https://github.com/rspeer/wordfreq)
  by Robyn Speer (doi:10.5281/zenodo.7199437), which includes SUBTLEX data by
  Brysbaert et al.

## Authors

Lucas Malkowski and Mendel Azucena.
