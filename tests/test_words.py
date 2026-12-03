"""This file is used to check if the words get properly loaded and cleaned"""
from wordle.words import load_english, load_words, normalize


def test_normalize_lowercases_and_strips():
    assert normalize("  CRANE\n") == "crane"


def test_normalize_removes_accents():
    assert normalize("Été") == "ete"
    assert normalize("garçon") == "garcon"

#tmp_path is a pytest feature taht gives each test a temporary folder. 
#this is used so the tests don't depen on the real data
def test_load_words_filters_and_removes_duplicates(tmp_path):
    f = tmp_path / "words.txt"
    f.write_text("Crane\nslate\nhi\ncrane\nab-cd\nplanet\n", encoding="utf-8")
    assert load_words(f) == ["crane", "slate"]


def test_english_lists_loaded():
    answers, allowed = load_english()
    assert len(answers) == 2309
    assert set(answers) <= set(allowed)  # every answer is an allowed guess

def test_normalize_spells_out_ligatures():
    assert normalize("cœur") == "coeur"
    assert normalize("Œufs") == "oeufs"


def test_load_words_returns_plain_ascii(tmp_path):
    f = tmp_path / "words.txt"
    f.write_text("crane\nnaïve\nsœur\nmaïs\n", encoding="utf-8")
    # accents are stripped, sœur becomes soeur (5 letters), maïs -> mais is only 4 letters
    assert load_words(f) == ["crane", "naive", "soeur"]


def test_french_lists_loaded():
    from wordle.words import load_french
    answers, allowed = load_french()
    assert len(answers) > 1000
    assert set(answers) <= set(allowed)
    assert all(len(w) == 5 and w.isascii() and w.islower() for w in allowed)
    assert len(set(allowed)) == len(allowed)          # no duplicates
    assert not {"cases", "dames", "louis"} & set(answers)   # plurals / names filtered


def test_priors_line_up_with_answers():
    from wordle.words import load_french, load_prior
    for lang, load in (("en", load_english), ("fr", load_french)):
        answers, _ = load()
        prior = load_prior(lang, answers)
        assert len(prior) == len(answers)
        assert min(prior) > 0                          # no answer has probability zero
    fr_answers, _ = load_french()
    p = dict(zip(fr_answers, load_prior("fr", fr_answers)))
    assert p["comme"] > p["algue"]                     # common word beats a rare one
