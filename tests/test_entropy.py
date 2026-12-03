import numpy as np
import pytest

from wordle.entropy import EntropySolver, build_pattern_matrix
from wordle.feedback import feedback

WORDS = ["crane", "slate", "those", "geese", "plumb", "crate", "grate"]


def test_pattern_matrix_matches_feedback():
    m = build_pattern_matrix(WORDS, WORDS)
    s = EntropySolver(WORDS, patterns=m)
    for i, g in enumerate(WORDS):
        for j, a in enumerate(WORDS):
            s.reset()
            s.update(g, feedback(g, a))
            assert s.alive[j]   # the true answer always survives


def test_entropy_of_perfect_split_is_log2_n():
    # 4 answers that each give a different pattern for "abcde" -> 2 bits
    answers = ["axxxx", "xbxxx", "xxcxx", "xxxdx"]
    s = EntropySolver(answers, allowed=["abcde"] + answers)
    assert s.expected_information()[0] == pytest.approx(2.0)


def test_useless_guess_has_zero_entropy():
    answers = ["aaaaa", "bbbbb", "ccccc"]
    s = EntropySolver(answers, allowed=["zzzzz"] + answers)
    assert s.expected_information()[0] == pytest.approx(0.0)


def test_update_is_bayes_rule():
    s = EntropySolver(WORDS, prior=[1, 1, 1, 1, 1, 1, 6])   # "grate" 6x as likely
    s.update("crane", feedback("crane", "grate"))
    alive = [w for w, a in zip(WORDS, s.alive) if a]
    assert "grate" in alive
    assert s.probs.sum() == pytest.approx(1.0)
    assert s.probs[WORDS.index("grate")] == s.probs.max()


def test_solves_every_word_in_small_list():
    from wordle.evaluate import evaluate
    res = evaluate(EntropySolver(WORDS), WORDS, WORDS)
    assert not res.failures

def test_tie_break_prefers_a_possible_answer():
    answers = ["aaaaa", "bbbbb", "ccccc"]
    allowed = ["zzzzz", "bbbbb", "aaaaa", "ccccc"]
    tied = np.array([1.0, 1.0, 0.0, 0.0])        # zzzzz and bbbbb tie for best

    s = EntropySolver(answers, allowed)
    assert s._pick(tied) == "bbbbb"              # bbbbb could win, zzzzz can't

    s.alive[answers.index("bbbbb")] = False      # once bbbbb is ruled out...
    assert s._pick(tied) == "zzzzz"              # ...it is just the first tied word

    plain = EntropySolver(answers, allowed, prefer_answers=False)
    assert plain._pick(tied) == "zzzzz"          # no tie-break: first tied word
