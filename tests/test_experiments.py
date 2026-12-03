"""Tests for the experiment helpers (priors and metrics)."""
import numpy as np
import pytest

from experiments import FAIL_SCORE, make_prior, summarize
from wordle.evaluate import Results


def test_uniform_prior_is_none():
    assert make_prior("uniform", [0.1, 0.2]) is None


def test_freq_prior_is_unchanged():
    assert list(make_prior("freq", [1e-6, 2e-6])) == [1e-6, 2e-6]


def test_logfreq_prior_is_zipf_with_floor():
    # 1e-6 = 1000 per billion -> Zipf 3; a tiny frequency is floored at 1
    prior = make_prior("logfreq", [1e-6, 1e-12])
    assert prior[0] == pytest.approx(3.0)
    assert prior[1] == 1.0


def test_unknown_prior_rejected():
    with pytest.raises(ValueError):
        make_prior("nope", [1.0])


def test_summarize_counts_failures_as_seven():
    # (the summary rounds to 4 decimals, hence abs=1e-3)
    res = Results(guesses_per_word={"aaaaa": 2, "bbbbb": 4, "ccccc": None})
    row = summarize(res, ["aaaaa", "bbbbb", "ccccc"], np.array([1.0, 1.0, 2.0]))
    assert row["failures"] == 1
    assert row["avg_solved"] == pytest.approx(3.0)                 # (2 + 4) / 2
    assert row["avg_with_fail7"] == pytest.approx((2 + 4 + FAIL_SCORE) / 3, abs=1e-3)
    assert row["avg_freq_weighted"] == pytest.approx(0.25 * 2 + 0.25 * 4 + 0.5 * FAIL_SCORE, abs=1e-3)
    assert row["in_2"] == 1 and row["in_4"] == 1
