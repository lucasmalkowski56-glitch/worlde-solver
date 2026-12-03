"""Loading and cleaning word list"""

import unicodedata #this is for removing accents 
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

def normalize(word: str): 
    """Lowercase, trim whitespace and remove accents: 'Été' -> 'ete'."""
    # NFD (Normal Form Decomposed) turns character with accents into their base character 
    # ligatures have no accent to strip, so spell them out: cœur -> coeur
    word = word.strip().lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFD", word)
    chars = [] 
    for c in decomposed: 
        # checks if each character is not a Mark (M), nonspacing (n)
        # checks if each character doesn't have an accent then adds to chars
        if unicodedata.category(c) != "Mn":
            chars.append(c)

    result = "".join(chars)
    return result

def load_words(path, length: int = 5): 
    """Reads one word per line and keeps the ones with no accents and 
    that fit the length requirement
    """

    words = []
    seen = set() # use a set because it doesn't allow duplicates 
    with open(path, encoding="utf-8") as f:
        for line in f:
            #clean the words 
            word = normalize(line)
            if len(word) == length and word.isalpha() and word.isascii() and word not in seen:
                seen.add(word)
                words.append(word)
    return words

def load_language(lang: str):
    """Return (answers, allowed_guesses) for a language folder in data/.
    Every answer is also an allowed guess."""
    answers = load_words(DATA_DIR / lang / "answers.txt")
    answer_set = set(answers)
    extra = []
    for w in load_words(DATA_DIR / lang / "allowed.txt"):
        if w not in answer_set:
            extra.append(w)
    return answers, answers + extra


def load_english():
    return load_language("en")


def load_french():
    return load_language("fr")


def load_prior(lang: str, answers, floor: float = 1e-9):
    """Word frequencies (from wordfreq) for the answers, in the same order,
    ready to pass to EntropySolver(prior=...). Words with no frequency get a
    tiny floor so no answer is ever given probability zero."""
    freq = {}
    with open(DATA_DIR / lang / "prior.txt", encoding="utf-8") as f:
        for line in f:
            word, value = line.split()
            freq[word] = float(value)
    return [max(freq.get(w, 0.0), floor) for w in answers]
